"""The ingest-agnostic sink: feed decoded batches into an `Accumulator`, report throughput and
completeness, and publish throttled live snapshots.

Both ingests drive it — the Holoscan graph (`ParallaxOp` wraps one per stream) and the pure-Python
ingest (`python_ingest.PythonIngest`) — so the hot-path bookkeeping and the live stream-out behave
identically whichever one delivered the frames. No Holoscan or GPU dependency.
"""

from __future__ import annotations

import threading
import time

from live4d.algorithms.base import Accumulator

# Held while a batch is folded in and published, and by a live control (`apps/control.py`) while
# it changes the reconstruction, so a change never lands in the middle of a batch. One pipeline
# per process, so one lock.
ACC_LOCK = threading.RLock()


def publish_snapshot(publisher, acc: Accumulator, *, final: bool = False) -> None:
    """Publish the accumulator's live channels (its `snapshot()` hook) or, without one, `result()`."""
    if hasattr(acc, "snapshot"):
        stack, names, meta = acc.snapshot()
        publisher.publish(stack, final=final, channels=names, meta=meta)
    else:
        publisher.publish(acc.result(), final=final)


#: a follower's (direct ptychography's, autotune's) device time per batch, at least and at most
DIRECT_PTYCHO_MIN_S, DIRECT_PTYCHO_MAX_S = 0.0005, 0.05
#: the followers of an accumulator the sink steps, in order: the live fit, then direct ptychography
FOLLOWERS = ("autotune", "direct_ptycho")
#: direct ptychography's budget is saved up over batches into steps of at least this long: a step's
#: own cost (gathering the positions, launching the deposit) is then a small part of it, and the
#: branch still stalls for far less than it takes to fill the receiver's publication window
DIRECT_PTYCHO_STEP_S = 0.008
#: a step that runs past its budget is paid back from the follower's next budgets, up to this much:
#: its units (a solve, a chunk) can be longer than a budget, and a one-off (a first call's kernels)
#: is not paid back for seconds
FOLLOWER_DEBT_MAX_S = 0.1
#: the branch's load (its batches' time over their intervals, per LOAD_WINDOW_S) above which direct
#: ptychography's share halves, and below which it grows back (`BatchSink.direct_ptycho_scale`)
LOAD_HIGH, LOAD_LOW, LOAD_WINDOW_S = 0.8, 0.6, 0.5


class BatchSink:
    """Fold batches into `acc`; print throughput every `print_every` batches; optionally publish a
    snapshot every `live_every` seconds, or every `live_every_rows` scan rows when that is > 0.
    An accumulator followed by direct ptychography (`acc.direct_ptycho`) gets a step after each
    batch: `direct_ptycho_share` of the interval between batches, within [DIRECT_PTYCHO_MIN_S,
    DIRECT_PTYCHO_MAX_S], so that direct ptychography's part of the branch follows the frame rate.
    The live branch gives the source's interval (`interval_s`, from the batches' publish times) and
    how long the batch waited (`queued_s`): a batch that waited longer than the interval means the
    branch is behind, and direct ptychography then waits. Without them (offline) the interval is the
    time since the previous batch arrived here.

    Direct ptychography also yields to the rest of the branch. It skips the batch that publishes a
    snapshot, and its share is scaled by `direct_ptycho_scale`, which halves while the branch's
    batches take more than LOAD_HIGH of their intervals (live only) and grows back below LOAD_LOW. A
    stall of the branch fills the receiver's publication window and then the source's buffers within
    tens of ms, so the branch must keep up batch by batch, not only on average. The shares are saved
    up into steps of DIRECT_PTYCHO_STEP_S, so that at a high frame rate direct ptychography steps
    every few batches, efficiently. A step longer than its budget is paid back from the next ones
    (up to FOLLOWER_DEBT_MAX_S), so that each follower keeps to its share on average.

    The live fit of the geometry (`acc.autotune`, `live4d.parallax.autotune`) follows the same
    rules with its own `autotune_share` and credit, and the same load scale. At most one of the
    two steps per batch, the fit first, so the branch stalls for one step at a time."""

    def __init__(self, acc: Accumulator, *, print_every: int = 50, live_publisher=None,
                 live_every: float = 0.2, live_every_rows: int = 0,
                 direct_ptycho_share: float = 0.4, autotune_share: float = 0.25):
        self.print_every = print_every
        self.live_publisher = live_publisher
        self.direct_ptycho_share = float(direct_ptycho_share)
        self.shares = {"autotune": float(autotune_share), "direct_ptycho": self.direct_ptycho_share}
        self.direct_ptycho_scale = 1.0   # the followers' shares scaled down while the branch is busy
        self._credit = dict.fromkeys(FOLLOWERS, 0.0)   # s, saved up towards DIRECT_PTYCHO_STEP_S
        self._busy = self._span = 0.0   # this load window's batch time and intervals, s
        self._fed = None           # when the previous batch arrived here (offline: the interval)
        self._live_every_rows = int(live_every_rows)
        self.replace_accumulator(acc)
        self.telemetry = getattr(live_publisher, "telemetry", None)
        if self.telemetry is not None:
            self.telemetry.begin(self._n_positions)
        self._throttle = None
        if live_publisher is not None and self._rows_frames <= 0:
            from live4d.parallax.streaming.live_stream import Throttle   # lazy: no zmq otherwise
            self._throttle = Throttle(live_every)
        self._start = None
        self._last = None          # when the last batch was folded in
        self._first_frames = 0     # frames of the first batch (they arrived before _start)
        self._batches = 0
        self._frames = 0
        self._last_pub_frames = 0
        # Which scan positions have received a frame (on the ids' device; one tiny scatter per
        # batch). The end-of-scan report counts missing positions and duplicate frames from it.
        self._seen = None

    def replace_accumulator(self, acc: Accumulator) -> None:
        """Fold the following batches into `acc` (a live control switching modes)."""
        self.acc = acc
        self._n_positions = acc.scan_shape[0] * acc.scan_shape[1]
        self._wrap_ids = bool(getattr(acc, "wrap_ids", False))   # repeated scans: ids wrap
        self._rows_frames = self._live_every_rows * int(acc.scan_shape[1])

    def publish_now(self) -> None:
        """Publish a snapshot now, e.g. after a live change, without waiting for frames."""
        if self.live_publisher is not None:
            with ACC_LOCK:
                publish_snapshot(self.live_publisher, self.acc)

    @property
    def frames(self) -> int:
        return self._frames

    def feed(self, frames, ids, *, interval_s: float | None = None,
             queued_s: float | None = None) -> None:
        """Fold one batch: `frames` (B, H, W), `ids` (B,) raster scan indices (host or device);
        `interval_s`, `queued_s`: the source's batch interval and this batch's wait, when known."""
        entered = time.perf_counter()
        if self._start is None:
            self._start = entered

        # Real ids from the stream (not assumed-sequential). Guard against a scan-shape
        # mismatch before they hit a GPU indexed op (device asserts are opaque). int() of a
        # device max is a scalar sync — far cheaper than shipping the whole array to host.
        #
        # Live operators execute all tensor work on the runtime CUDA stream.
        n = int(frames.shape[0])
        max_id = int(ids.max()) if n else -1
        if max_id >= self._n_positions and not self._wrap_ids:
            raise ValueError(
                f"image_id {max_id} >= scan positions {self._n_positions} — --scan doesn't match "
                f"the acquisition, or the scan repeats (use --accumulate latest, all, reset or swap)."
            )
        arrived, gap = time.perf_counter(), interval_s
        if gap is None and self._fed is not None:
            gap = arrived - self._fed
        self._fed = arrived
        with ACC_LOCK:
            self.acc.process(frames, ids)
        self._mark_seen(ids)

        if self._batches == 0:
            self._first_frames = n
        self._batches += 1
        self._frames += n
        publishing = self._snapshot_due()
        stepped = False
        for name in FOLLOWERS:
            follower = getattr(self.acc, name, None)
            if follower is None:
                continue
            follower.share_scale = self.direct_ptycho_scale
            credit = self._credit[name] + self._budget(self.shares[name], gap, queued_s,
                                                       publishing)
            self._credit[name] = min(credit, DIRECT_PTYCHO_MAX_S)
            if not stepped and self._credit[name] >= DIRECT_PTYCHO_STEP_S:
                with ACC_LOCK:
                    began = time.perf_counter()
                    follower.step(self._credit[name])
                    spent = time.perf_counter() - began
                self._credit[name] = max(min(0.0, self._credit[name] - spent),
                                         -FOLLOWER_DEBT_MAX_S)
                stepped = True
        self._last = time.perf_counter()
        if self.telemetry is not None:
            self.telemetry.record(n, entered, self._last)
        if self._batches % self.print_every == 0:
            elapsed = max(time.perf_counter() - self._start, 1e-9)
            print(f"[sink] parallax branch batches={self._batches} frames={self._frames} "
                  f"fps={self._frames / elapsed:,.1f}", flush=True)

        # Live preview: a snapshot of the reconstruction-so-far (D2H sync gated by the throttle).
        if publishing:
            self._last_pub_frames = self._frames
            with ACC_LOCK:
                publish_snapshot(self.live_publisher, self.acc)
        self._pace_load(time.perf_counter() - entered, interval_s)

    def _snapshot_due(self) -> bool:
        """Whether this batch publishes a snapshot (every `live_every` s, or `live_every_rows`)."""
        if self.live_publisher is None:
            return False
        if self._rows_frames > 0:
            return self._frames - self._last_pub_frames >= self._rows_frames
        return self._throttle.ready()

    def _budget(self, share: float, gap, queued_s, publishing: bool) -> float:
        """A follower's device time for this batch, s: `share` of the interval times
        `direct_ptycho_scale`, within [DIRECT_PTYCHO_MIN_S, DIRECT_PTYCHO_MAX_S]; none while the
        branch is behind (the batch waited longer than the interval), when this batch also publishes
        a snapshot, or at a zero scale or share."""
        behind = queued_s is not None and gap is not None and queued_s > gap
        if behind or publishing or self.direct_ptycho_scale <= 0 or share <= 0:
            return 0.0
        budget = self.direct_ptycho_scale * share * (DIRECT_PTYCHO_MAX_S if gap is None else gap)
        return min(max(budget, DIRECT_PTYCHO_MIN_S), DIRECT_PTYCHO_MAX_S)

    def _direct_ptycho_budget(self, gap, queued_s, publishing: bool) -> float:
        """Direct ptychography's device time for this batch (`_budget` at `direct_ptycho_share`)."""
        return self._budget(self.direct_ptycho_share, gap, queued_s, publishing)

    def _pace_load(self, busy_s: float, interval_s: float | None) -> None:
        """Track the branch's load, its batches' time over their source intervals (live only),
        and scale the followers' shares: halved (then zero below 1/16) above LOAD_HIGH, grown back by a
        quarter below LOAD_LOW, once per LOAD_WINDOW_S of intervals."""
        if interval_s is None or interval_s <= 0:
            return
        self._busy += busy_s
        self._span += interval_s
        if self._span < LOAD_WINDOW_S:
            return
        load = self._busy / self._span
        if load > LOAD_HIGH:
            scale = self.direct_ptycho_scale
            self.direct_ptycho_scale = scale / 2 if scale > 1 / 16 else 0.0
        elif load < LOAD_LOW and self.direct_ptycho_scale < 1:
            self.direct_ptycho_scale = min(1.0, max(self.direct_ptycho_scale, 1 / 16) * 1.25)
        self._busy = self._span = 0.0

    def _mark_seen(self, ids) -> None:
        import torch
        ids = torch.as_tensor(ids)
        if self._seen is None:
            self._seen = torch.zeros(self._n_positions, dtype=torch.bool, device=ids.device)
        if self._wrap_ids:
            ids = ids % self._n_positions
        self._seen[ids.to(device=self._seen.device, dtype=torch.long)] = True

    def completeness(self) -> tuple[bool, str]:
        """(complete, one-line report): did every scan position receive exactly one frame?

        With repeated scans (`wrap_ids`) a position is expected more than once; the report then
        gives the positions visited and the number of passes instead.
        """
        covered = int(self._seen.sum()) if self._seen is not None else 0
        if self.telemetry is not None:
            self.telemetry.finish(covered, self._wrap_ids)
        missing = self._n_positions - covered
        if self._wrap_ids:
            passes = self._frames / self._n_positions
            status = "COMPLETE" if missing == 0 else "WARNING: INCOMPLETE SCAN"
            return missing == 0, (f"[sink] {status}: {covered} of {self._n_positions} scan "
                                  f"positions received ({passes:.2f} passes)")
        duplicates = self._frames - covered
        if missing == 0 and duplicates == 0:
            return True, f"[sink] COMPLETE: all {self._n_positions} scan positions received"
        parts = [f"{missing} missing"] if missing else []
        if duplicates:
            parts.append(f"{duplicates} frames for positions that already had one")
        return False, (f"[sink] WARNING: INCOMPLETE SCAN: {covered} of {self._n_positions} scan "
                       f"positions received ({', '.join(parts)}).")

    def summary(self) -> str:
        """Frames, batches, and the rate from the first to the last batch: the time spent waiting
        for the series' end afterwards does not count, nor do the first batch's frames (they
        arrived before the clock started)."""
        if self._start is None:
            return "[sink] no batches received"
        elapsed = max(self._last - self._start, 1e-9)
        rate = (f"{(self._frames - self._first_frames) / elapsed / 1e3:,.1f} kHz"
                if self._batches > 1 else "n/a (one batch)")
        return (f"[sink] TOTAL parallax branch frames={self._frames} batches={self._batches} "
                f"elapsed={elapsed:.2f}s rate={rate}")
