"""Live aberration fitting ("autotune"): the parallax geometry measured from the frames a
`latest` store holds, an automated version of the viewer's sliders.

The YAML's values are targets: the operator tunes the microscope to them, watching the live
image. Autotune measures what the microscope is doing meanwhile. Every `every_s` seconds it fits
C10, C12/φ12 and the rotation to the shifts between the virtual bright-field images of groups of
bright-field pixels (the calibration's method, `live4d.algorithms.parallax.calibration`), on the
positions held: the whole field, or the `rows` most recently written rows to follow changes fast.
The shifts come from the raw frames, so each fit is absolute: it does not depend on the geometry
the reconstruction uses, and no feedback runs through it.

- **measure:** each fit (± its bootstrap error, rms, validity and age) goes into the snapshot
  metadata; the viewer shows it beside the sliders.
- **follow:** a valid fit (the median of the last three) of the parameters chosen (`params`)
  that moved past a threshold from the geometry in use is applied through the same path as the
  viewer's requests (`apply`): the reconstruction re-renders and the sliders move. A slider moved
  by hand drops back to measure.

With `higher_orders` (`set_higher_orders`, the setting and the viewer's switch) each fit of a
whole region (the field, or `rows` rows) goes on to fit all the aberrations to the direct
ptychography transfer of the same frames (`algorithms.direct_ptycho.aberrations`), a solve a
unit, from the last valid one. Its C21, C23 and C30 (the median of its last three valid fits)
show beside their sliders and are followed, by direct ptychography alone; where the shifts are
not valid (as on most crystals and 2D materials) a valid transfer fit gives C10 (its best
quadratic fit, as the shifts would), C12 and the rotation instead. Without it, a fit is the
shifts' alone, about 30 ms of work on a GPU, and it starts on the rows held so far.

**Reports** (`report`, service mode's `corrector_reports`): at a scan's end the runtime asks for a
fit of that scan's whole field, whatever the mode and `higher_orders`. Its frames are read at once,
so that the next scan cannot mix in; its fits (the shifts', then the transfer's) go on before the
live fit's, between scans and during the next, or to the end (`finish_reports`) at the last. A
report feeds neither the median nor follow.

Like direct ptychography's tracker (`live4d.parallax.direct_ptycho`), it has no thread: its owner
(`BatchSink.feed`, `ParallaxRuntime.idle`) calls `step(budget_s)` inside the parallax callbacks, on
the runtime stream, and a fit advances by units of work of a few ms (a chunk of positions summed
into the group images; one shift iteration; the fit) within that budget.

It measures whatever dominates the low spatial frequencies (a support film rather than particles
on it), needs a defocus of several depths of field, and fails on periodic crystals near focus:
an invalid fit is shown but never applied.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from live4d.algorithms.direct_ptycho.aberrations import (
    ScanFrequencies,
    Spectra,
    _edge_phase,
    fitting,
)
from live4d.algorithms.parallax.calibration import (
    _wrap_deg,
    aberration_summary,
    bootstrap_sigma,
    bright_field_plan,
    c12_ab,
    fit_geometry,
    fit_reasons,
    group_sums,
    measure_shifts_steps,
    quadratic_projection,
    transfer_plan,
)
from live4d.parallax.settings import AUTOTUNE_PARAMS

MODES = ("off", "measure", "follow")
PARAMS = AUTOTUNE_PARAMS
#: the parameters of the transfer fit, and its values in the sliders' terms (Å, C30 in µm)
HIGHER = ("c21", "c23", "c30")
HIGHER_TERMS = ("c21a", "c21b", "c23a", "c23b", "c30")
#: how far a higher order must move to be followed, rad at the aperture's edge (or 2σ)
HIGHER_FOLLOW_RAD = 0.2
#: positions summed into the group images per unit of work
CHUNK = 8192
#: at most this many positions per fit (larger regions are binned)
MAX_POSITIONS = 256 * 256
#: the shift fit needs at least this many rows (and six times the largest shift)
MIN_ROWS = 24
#: valid fits whose median is reported and followed
HISTORY = 3
#: a fit this many times the follow thresholds from that median starts the history again
JUMP = 4.0
#: counts a group should collect over the region for a clean correlation peak (the calibration's)
GROUP_COUNTS = 1e6
#: below this rms relative contrast the vBF images hold nothing to correlate (zeros, a blank field)
MIN_CONTRAST = 1e-4
#: below this shift at the disk edge (scan px) a fit cannot tell the geometry (too near focus)
MIN_EDGE_SHIFT_PX = 0.5
#: invalid transfer fits from the last valid one before the next starts from scratch
TRANSFER_MISSES = 3
#: what a fit yields once it has read the store: what follows uses its own sums
READ = "read"
#: reports waiting for their fits, at most (each holds its scan's group images)
REPORTS_PENDING = 2


def _energy(wavelength: float) -> float:
    """The beam energy (eV) of an electron `wavelength` (Å): `_electron_wavelength` inverted,
    p² = 2meE + (eE/c)²."""
    m, e, c, h = 9.109383e-31, 1.602177e-19, 299792458.0, 6.62607e-34
    p2, a = (h / (wavelength * 1e-10)) ** 2, (e / c) ** 2
    return (math.sqrt((2 * m * e) ** 2 + 4 * a * p2) - 2 * m * e) / (2 * a)


def _raw_float(raw: torch.Tensor, kind: str) -> torch.Tensor:
    """Stored bright-field values → float32, undoing the engine's unsigned bit-views."""
    g = raw.float()
    if kind == "u16":
        g = torch.where(g < 0, g + 65536.0, g)
    elif kind == "u32":
        g = torch.where(g < 0, g + 4294967296.0, g)
    return g


class AutotuneTracker:
    """Fit the geometry of a `latest` `ParallaxAccumulator` from the frames it holds. Attaches
    itself (`acc.autotune`); its owner calls `step`. `apply(changes)` takes the viewer's parameter
    changes ({"c10": Å, "rotation": °, "c12a": Å, "c12b": Å}, and "c21a", "c21b", "c23a",
    "c23b" in Å and "c30" in µm) in follow mode."""

    def __init__(self, acc, *, mode: str = "measure", params=PARAMS, every_s: float = 2.0,
                 rows: int = 0, apply=None, rotation_offset_deg: float = 0.0,
                 group_target: int = 256, bootstrap: int = 100, max_positions: int = MAX_POSITIONS,
                 higher_orders: bool = False):
        if acc.accumulate != "latest":
            raise ValueError("autotune fits the frames of accumulate: latest")
        unknown = set(params) - set(PARAMS)
        if unknown or not params:
            raise ValueError(f"autotune parameters: some of {', '.join(PARAMS)}")
        self.acc = acc
        self.mode = "measure"
        self.set_mode(mode)
        self.params = tuple(params)
        self.every_s = float(every_s)
        self.rows = int(rows)
        self.apply = apply
        # the slider's rotation minus the geometry's (a --detector-layout's turn)
        self.rotation_offset_deg = float(rotation_offset_deg)
        self.bootstrap = int(bootstrap)
        self.max_positions = int(max_positions)
        self.share_scale = 1.0
        self.n = int(acc.n_positions)
        self.scan_shape = tuple(int(v) for v in acc.scan_shape)
        self.device = acc.device
        # the FFTs run where complex FFTs do (not on MPS)
        self.fit_device = torch.device("cpu") if acc.device.type == "mps" else acc.device
        self.group_target = int(group_target)
        self._set_plan(bright_field_plan(acc.geometry, target=self.group_target))
        # the transfer fit (C21, C23, C30 too), with `higher_orders` (and for reports)
        self.higher_orders = False
        self._tiles = None
        self._report_tiles = None
        self._reports: list[dict] = []         # reports read, their fits waiting
        self._forget_transfer()
        self._held = np.zeros(self.n, dtype=bool)
        self._max_id = -1
        self._job = None
        self._job_started = -math.inf          # monotonic time the current/last fit started
        self._job_busy = 0.0                   # its time in steps so far, s
        self.history: list[dict] = []          # the last valid fits
        self.last: dict | None = None          # the last fit, valid or not
        self.result: dict | None = None        # what is reported and followed
        self.fits = self.applied = 0
        self.state = "waiting"
        self.note = ""
        self._closed = False
        self.set_higher_orders(higher_orders)
        acc.autotune = self

    # ── the owner's: marks, mode, steps ──

    def mark(self, ids: np.ndarray) -> None:
        """The absolute image ids of a batch the store took (host, before the wrap)."""
        if ids.size == 0:
            return
        self._held[ids % self.n] = True
        self._max_id = max(self._max_id, int(ids.max()))

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"autotune mode: one of {', '.join(MODES)}")
        self.mode = mode
        if mode == "off":
            self._job = None

    def set_higher_orders(self, on: bool) -> None:
        """Whether fits of whole regions go on to the transfer fit (C21, C23 and C30). Its tiles
        are read in the same pass as the shift fit's groups. A change drops the fit under way,
        which used the other plan; the next starts as one would have."""
        on = bool(on)
        if on == self.higher_orders:
            return
        self.higher_orders = on
        self._tiles = transfer_plan(self.acc.geometry) if on else None
        self._tile_group = (torch.as_tensor(self._tiles.column_group, device=self.device)
                            if on else None)
        if not on:
            self._forget_transfer()
        if self._job is not None:
            self._job = None
            self._job_started = -math.inf

    def _forget_transfer(self) -> None:
        """Drop the transfer fit's state: the frequencies it fits (for a region's shape and step),
        its last valid fit and the history of its results, which the viewer no longer shows."""
        self._tile_group = None
        self._frequencies: tuple | None = None
        self._transfer: tuple | None = None    # (start values, model) of the last valid fit
        self._transfer_misses = 0              # invalid fits from it since
        self.higher_history: list[dict] = []   # the last valid transfer fits, the sliders' terms
        self.higher_result: dict | None = None  # their median, reported and followed
        for fit in (getattr(self, "last", None), getattr(self, "result", None)):
            if fit is not None:
                fit.pop("higher", None)

    def close(self) -> None:
        self._closed = True
        self._job = None
        reports, self._reports = self._reports, []
        for rep in reports:               # none is lost unsaid (the runtime fits them first)
            rep["on_done"](rep["tag"], None, "not fitted: the live fit closed first")

    def step(self, budget_s: float) -> bool:
        """Advance a report's fit, else the current fit (or start one, `every_s` after the last
        started) by about `budget_s` of work; True when a fit finished."""
        if self._closed or budget_s <= 0:
            return False
        if self._reports:
            return self._step_report(budget_s)
        if self.mode == "off":
            return False
        now = time.monotonic()
        if self._job is None:
            if now - self._job_started < self.every_s:
                return False
            region = self._region()
            if region is None:
                self.state = "waiting" if self.result is None else self.state
                return False
            self._job, self._job_started, self._job_busy = self._fit_steps(region), now, 0.0
        t0 = time.perf_counter()
        finished = False
        try:
            while time.perf_counter() - t0 < budget_s:
                next(self._job)
        except StopIteration as done:
            self._job = None
            self._finish(done.value)
            finished = True
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self._job = None
            self.state, self.note = "error", f"fit failed: {exc}"
        self._job_busy += time.perf_counter() - t0
        return finished

    # ── reports ──

    def report(self, tag: str, on_done) -> None:
        """A report of the whole field held now (a scan just ended, every position received):
        its frames are read here, at once; its fits, the shifts' and the transfer's, go on in
        `step`, before the live fit's, or in `finish_reports`. `on_done(tag, fit, note)` gets the
        fit (`_fit_steps`'s result with `busy_s` and `latency_s`), or None and why there is
        none: a fit that failed, or `REPORTS_PENDING` reports still waiting."""
        if self._closed:
            on_done(tag, None, "not fitted: the live fit is closed")
            return
        if len(self._reports) >= REPORTS_PENDING:
            on_done(tag, None, f"not fitted: {len(self._reports)} reports were still waiting "
                               f"for their fits (the scans came faster than the fits)")
            return
        ny, nx = self.scan_shape
        b = max(1, math.ceil(math.sqrt(self.n / self.max_positions)))
        job, began = self._fit_steps((0, ny, b), report=True), time.perf_counter()
        try:
            while next(job) is not READ:
                pass
        except StopIteration as done:
            on_done(tag, {**done.value, "busy_s": time.perf_counter() - began, "latency_s": 0.0},
                    "")
            return
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            on_done(tag, None, f"fit failed: {exc}")
            return
        self._reports.append({"tag": tag, "job": job, "on_done": on_done,
                              "busy": time.perf_counter() - began, "began": time.monotonic()})

    @property
    def reports_pending(self) -> int:
        return len(self._reports)

    def _step_report(self, budget_s: float) -> bool:
        """The first report's fit by about `budget_s` of work; True when it finished."""
        rep = self._reports[0]
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < budget_s:
                next(rep["job"])
        except StopIteration as done:
            self._reports.pop(0)
            fit = done.value
            fit.update(busy_s=rep["busy"] + time.perf_counter() - t0,
                       latency_s=time.monotonic() - rep["began"])
            rep["on_done"](rep["tag"], fit, "")
            return True
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self._reports.pop(0)
            rep["on_done"](rep["tag"], None, f"fit failed: {exc}")
            return True
        rep["busy"] += time.perf_counter() - t0
        return False

    def finish_reports(self) -> int:
        """Fit every report waiting, to the end (a finite run's last scan, closing); how many."""
        n = len(self._reports)
        while self._reports:
            self._step_report(math.inf)
        return n

    def _report_plan(self):
        """The transfer fit's tiles and their column groups: `higher_orders`'s, or the reports'
        own, made once."""
        if self._tiles is not None:
            return self._tiles, self._tile_group
        if self._report_tiles is None:
            plan = transfer_plan(self.acc.geometry)
            self._report_tiles = (plan, torch.as_tensor(plan.column_group, device=self.device))
        return self._report_tiles

    # ── a fit ──

    def _region(self) -> tuple[int, int, int] | None:
        """(first row, last row + 1, bin) of the positions to fit, all held; None while too few
        rows are (at least `MIN_ROWS` and six times the largest shift). The whole field (`rows`
        0) or the `rows` most recently written in one pass: [r1 − N, r1) ending at the scan
        cursor's row, or, while the cursor is above row N, the previous pass's last N rows (a
        block straddling the cursor would mix two passes, e.g. two defocus settings). On the
        first pass, the rows held so far."""
        ny, nx = self.scan_shape
        if self._max_id < 0:
            return None
        need, want = self._rows_needed()
        rows_held = self._held.reshape(ny, nx).all(axis=1)
        if rows_held.all():
            cursor = ((self._max_id % self.n) + 1) // nx       # rows of the current pass done
            r1 = cursor if cursor >= want else ny
        else:
            r1 = int(np.argmin(rows_held))                      # the first pass's rows held
            if r1 < need:
                return None
        r0 = max(0, r1 - want)
        b = max(1, math.ceil(math.sqrt((r1 - r0) * nx / self.max_positions)))
        return r0, r1, b

    def _rows_needed(self) -> tuple[int, int]:
        """(the fewest rows a fit takes, the rows of a whole region: the field or `rows`)."""
        ny = self.scan_shape[0]
        shifts = np.abs(np.asarray(self.acc.geometry.shifts))
        u = float(self.acc.geometry.upsampling_factor)
        need = max(MIN_ROWS, int(math.ceil(6 * shifts.max() / u)) if shifts.size else 0)
        return need, ny if self.rows <= 0 else min(max(self.rows, need), ny)

    def _set_plan(self, plan) -> None:
        self.plan = plan
        self._column_group = torch.as_tensor(plan.column_group, device=self.device)

    def _min_px(self, values: torch.Tensor, positions: int) -> int:
        """Pixels a group needs to collect `GROUP_COUNTS` over `positions` positions, from the
        mean counts of a chunk's bright-field `values`; for counted data only, and leaving at
        least 32 groups."""
        if self.acc._store.dtype.is_floating_point:      # simulated, uncounted frames
            return 1
        per_px = float(values.mean()) * positions
        cap = max(1, self.plan.usable_px // 32)
        return max(1, min(math.ceil(GROUP_COUNTS / max(per_px, 1.0)), cap))

    def _fit_steps(self, region, report: bool = False):
        """A generator of the units of one fit; returns its result. It yields `READ` once it has
        read the store. A `report`'s fit always goes on to the transfer fit."""
        r0, r1, b = region
        ny, nx = self.scan_shape
        acc = self.acc
        t_wall = time.perf_counter()
        first, total = r0 * nx, (r1 - r0) * nx
        # the transfer fit on a whole region only: on the first pass's rows held so far it would be
        # slow (a fit from scratch) and biased (a small field: its tapered edges)
        tiles_plan, tile_group = self._report_plan() if report else (self._tiles, self._tile_group)
        transfer = tiles_plan is not None and (report or r1 - r0 >= self._rows_needed()[1])
        lo = 0
        sums = tiles = None
        while lo < total:
            hi = min(lo + CHUNK, total)
            pos = torch.arange(first + lo, first + hi, device=self.device)
            values = _raw_float(acc._store[pos], acc._store_kind)
            if sums is None:
                # groups large enough for the dose (bigger groups at a lower dose), once; this
                # fit keeps its plan, which another may replace meanwhile
                need = self._min_px(values, total)
                if need > self.plan.size ** 2:
                    self._set_plan(bright_field_plan(acc.geometry, target=self.group_target,
                                                     min_px=need))
                plan, column_group = self.plan, self._column_group
                sums = torch.zeros((plan.n_groups, total), dtype=torch.float32,
                                   device=self.device)
            sums[:, lo:hi] = group_sums(values, column_group, plan.n_groups).T
            if transfer:
                if tiles is None:
                    tiles = torch.zeros((tiles_plan.n_groups, total), dtype=torch.float32,
                                        device=self.device)
                tiles[:, lo:hi] = group_sums(values, tile_group, tiles_plan.n_groups).T
            lo = hi
            self._sync()
            yield
        yield READ                                             # the store is not read after this
        ry, rx = (r1 - r0) // b, nx // b
        img = sums.view(plan.n_groups, r1 - r0, nx)[:, :ry * b, :rx * b]
        if b > 1:
            img = img.reshape(plan.n_groups, ry, b, rx, b).sum(dim=(2, 4))
        img = img.to(self.fit_device)
        mean = img.mean(dim=(1, 2), keepdim=True)
        img = img / mean.clamp_min(1e-12) - 1
        del sums
        contrast = float(img.std()) if float(mean.min()) > 0 else 0.0
        if not contrast >= MIN_CONTRAST:                     # NaN included
            return self._blank(region, t_wall, f"no contrast in the virtual bright-field images "
                                               f"(rms {contrast:.1e}): nothing to fit")
        yield
        geo = acc.geometry
        step = float(geo.scan_sampling[0]) * b
        steps = measure_shifts_steps(img, plan.kappa, lowpass=plan.lowpass * step, tol=0.01,
                                     max_iterations=30)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                d, iterations = done.value
                break
            yield
        shifts = -d * step                                           # engine shifts, Å
        rotation = math.degrees(geo.rotation_angle or 0.0)
        fit = fit_geometry(plan.kappa, shifts, rotation, geo.flip_cols)
        sigma = bootstrap_sigma(plan.kappa, shifts, fit, self.bootstrap)
        keep = fit["inliers"]
        rms = float(np.sqrt((fit["resid"][keep] ** 2).sum(1).mean()) / step)
        outliers = int((~keep).sum())
        reasons = fit_reasons(rms * b, sigma, outliers, plan.n_groups)
        # the largest shift at the disk edge in scan px: the norm of M (Å per rad) times α, / step
        alpha = float(geo.semiangle_cutoff) * 1e-3
        edge = float(np.linalg.norm(np.asarray(fit["M"]), 2)) * alpha / float(geo.scan_sampling[0])
        if not edge >= MIN_EDGE_SHIFT_PX:
            reasons.append(f"the shifts are too small to fit: {edge:.2f} scan px at the disk edge "
                           f"(defocus more)")
        a, bb = c12_ab(fit["c12"], fit["phi12_deg"])
        out = {"c10": fit["c10"], "c12": fit["c12"], "phi12_deg": fit["phi12_deg"],
                "c12a": a, "c12b": bb,
                "rotation": _wrap_deg(fit["rotation_deg"] + self.rotation_offset_deg),
                "sigma": {"c10": sigma.get("c10", 0.0), "c12a": sigma.get("c12a", 0.0),
                          "c12b": sigma.get("c12b", 0.0),
                          "rotation": sigma.get("rotation_deg", 0.0)},
                "rms_px": rms * b, "outliers": outliers, "groups": plan.n_groups,
                "valid": not reasons, "reasons": reasons, "rows": [r0, r1], "bin": b,
                "iterations": iterations, "time": time.monotonic(),
                "wall_s": time.perf_counter() - t_wall}
        if tiles is not None:
            tiles = tiles.view(-1, r1 - r0, nx)[:, :ry * b, :rx * b]
            if b > 1:
                tiles = tiles.reshape(len(tiles), ry, b, rx, b).sum(dim=(2, 4))
            out["higher"] = yield from self._transfer_steps(tiles, step, fit, not reasons, plan,
                                                            tiles_plan)
            out["wall_s"] = time.perf_counter() - t_wall
        return out

    def _transfer_steps(self, tiles: torch.Tensor, step: float, shifts: dict, valid: bool,
                        plan, tiles_plan):
        """All the aberrations (`fitting`) from the tiles' (K, Ny, Nx) counts over the region, a
        solve a unit: from the last valid fit, with C10, C12 and the rotation of the shifts when
        those are valid, else from scratch at the rotation and handedness of the shifts, or of the
        geometry in use where the shifts are not valid."""
        yield                                                  # after the shift fit's unit
        geo, t0 = self.acc.geometry, time.perf_counter()
        energy, semiangle = _energy(float(geo.wavelength)), float(geo.semiangle_cutoff)
        tiles = tiles.to(self.fit_device)
        key = (tuple(tiles.shape[1:]), step, energy, semiangle, id(tiles_plan))
        fresh = self._frequencies is None or self._frequencies[0] != key
        if fresh:
            self._frequencies = (key, ScanFrequencies(
                tiles.shape[1:], step, energy, semiangle, tiles_plan.kappa, tiles_plan.pixel,
                device=self.fit_device))
        frequencies = self._frequencies[1]     # held: a report's fit outlives a switch's reset
        if fresh:
            self._sync()
            yield
        spectra = Spectra(frequencies)
        flat = tiles.reshape(len(tiles), -1)                  # every position of the region
        for pos in torch.arange(flat.shape[1], device=flat.device).split(CHUNK):
            spectra.add(flat[:, pos].T, pos)
            self._sync()                                       # a unit's work is done in it
            yield
        del tiles, flat
        b = quadratic_projection(plan.kappa)                 # the shifts see C10 + b·C30
        if self._transfer is not None:
            start, model = self._transfer
            start = dict(start)
            if valid:
                a, bb = c12_ab(shifts["c12"], shifts["phi12_deg"])
                start.update(c10=shifts["c10"] - b * start["c30"], c12a=a, c12b=bb,
                             rotation_deg=shifts["rotation_deg"])
            start["c10"] -= start.pop("focus")                # the model's own C10
            steps = fitting(spectra, start, model=model)
        else:
            # from scratch: at the shifts' rotation, or, where they are not valid (on crystals
            # they mostly are not), at the geometry in use
            c10, turn = ((shifts["c10"], math.radians(shifts["rotation_deg"])) if valid else
                         (float(geo.aberration_coefs.get("C10", 0.0)),
                          float(geo.rotation_angle or 0.0)))
            steps = fitting(spectra, c10_range=max(1200.0, 2 * abs(c10)), rotations=[turn],
                            flips=(bool(geo.flip_cols),))
        solves = 0
        while True:
            try:
                next(steps)
            except StopIteration as done:
                found = done.value
                break
            solves += 1
            self._sync()
            yield
        out = aberration_summary(found, semiangle, energy)
        out.update(c10_quadratic=out["c10"] + b * out["c30"], projection=b, solves=solves,
                   wall_s=time.perf_counter() - t0)
        for d in (out["sigma"], out["error"]):                 # of C10 + b·C30, as the shifts'
            d["c10_quadratic"] = math.hypot(d["c10"], b * d["c30"])
        if out["valid"]:
            self._transfer = ({**found.values, "flip_cols": found.flip_cols,
                               "focus": found.focus}, found.model)
            self._transfer_misses = 0
        elif self._transfer is not None:
            self._transfer_misses += 1
            if self._transfer_misses >= TRANSFER_MISSES:     # lost it: from scratch again
                self._transfer = None
        return out

    def _blank(self, region, t_wall: float, reason: str) -> dict:
        """An invalid fit that measured nothing."""
        zero = {"c10": 0.0, "c12a": 0.0, "c12b": 0.0, "rotation": 0.0}
        return {"c10": 0.0, "c12": 0.0, "phi12_deg": 0.0, "c12a": 0.0, "c12b": 0.0,
                "rotation": 0.0, "sigma": zero, "rms_px": float("nan"), "outliers": 0,
                "groups": self.plan.n_groups, "valid": False, "reasons": [reason],
                "rows": [region[0], region[1]], "bin": region[2], "iterations": 0,
                "time": time.monotonic(), "wall_s": time.perf_counter() - t_wall}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def _finish(self, fit: dict) -> None:
        fit["busy_s"] = self._job_busy
        self.fits += 1
        was_valid = self.last["geometry_valid"] if self.last is not None else None
        self.last = fit
        higher = fit.get("higher")
        fresh = higher is not None and higher["valid"]
        if fresh:
            self._take_higher(higher)
        if not fit["valid"] and fresh:
            fit = self._from_transfer(fit, higher)     # the shifts are not valid: the transfer's
        self.last["geometry_valid"] = fit["valid"]
        if not fit["valid"]:
            reasons = fit["reasons"] + ([f"transfer fit: {r}" for r in higher["reasons"]]
                                        if higher is not None else [])
            self.state, self.note = "invalid", "; ".join(reasons)
            if was_valid is not False:
                print(f"[autotune] fit not valid: {self.note}", flush=True)
            return
        if was_valid is not True:
            print(f"[autotune] {self.describe(fit)}", flush=True)
        if self.history and self._jumped(fit):
            self.history = []                          # the microscope changed: start again
        self.history = (self.history + [fit])[-HISTORY:]
        keys = ("c10", "c12a", "c12b", "rotation")
        result = {k: float(np.median([f[k] for f in self.history])) for k in keys}
        result["c12"] = math.hypot(result["c12a"], result["c12b"])
        result["phi12_deg"] = math.degrees(math.atan2(result["c12b"], result["c12a"])) / 2
        result.update({k: fit[k] for k in ("sigma", "rms_px", "rows", "bin", "time",
                                           "iterations", "groups", "outliers")})
        result["source"] = fit.get("source", "shifts")
        if higher is not None:
            result["higher"] = higher
        result["n"] = len(self.history)
        self.result = result
        self.state, self.note = "live", ""
        if self.mode == "follow":
            self._follow(result, higher=fresh)

    def _from_transfer(self, fit: dict, higher: dict) -> dict:
        """The geometry of a valid transfer fit, in the shift fit's terms: C10 its best quadratic
        fit over the shift fit's groups (C10 + b·C30, what the shifts would measure)."""
        sigma = higher["sigma"]
        return {**fit, "c10": higher["c10_quadratic"], "c12": higher["c12"],
                "phi12_deg": higher["phi12_deg"], "c12a": higher["c12a"], "c12b": higher["c12b"],
                "rotation": _wrap_deg(higher["rotation_deg"] + self.rotation_offset_deg),
                "sigma": {"c10": sigma["c10_quadratic"], "c12a": sigma["c12a"],
                          "c12b": sigma["c12b"], "rotation": sigma["rotation_deg"]},
                "valid": True, "reasons": [], "source": "transfer"}

    @staticmethod
    def _terms(higher: dict, key: str | None = None) -> dict:
        """A transfer fit's C21, C23 (Å) and C30 (µm) in the sliders' terms, or of its `sigma` or
        `error` (`key`)."""
        d = higher if key is None else higher[key]
        return {t: float(d[t]) / (1e4 if t == "c30" else 1.0) for t in HIGHER_TERMS}

    def _take_higher(self, higher: dict) -> None:
        """A valid transfer fit into the history whose median is reported and followed."""
        terms = {**self._terms(higher), "sigma": self._terms(higher, "sigma"),
                 "error": self._terms(higher, "error")}
        if self.higher_history and self._higher_jumped(terms):
            self.higher_history = []                    # the microscope changed: start again
        self.higher_history = (self.higher_history + [terms])[-HISTORY:]
        result = {t: float(np.median([f[t] for f in self.higher_history])) for t in HIGHER_TERMS}
        result.update(sigma=terms["sigma"], error=terms["error"], n=len(self.higher_history),
                      explained=higher["explained"])
        self.higher_result = result

    def _higher_jumped(self, terms: dict) -> bool:
        t = self.higher_thresholds(terms["sigma"])
        med = {k: float(np.median([f[k] for f in self.higher_history])) for k in HIGHER_TERMS}
        return any(self._higher_moved(terms, med, name) > JUMP * t[name] for name in HIGHER)

    @staticmethod
    def _higher_moved(a: dict, b: dict, name: str) -> float:
        if name == "c30":
            return abs(a["c30"] - b["c30"])
        return math.hypot(a[f"{name}a"] - b[f"{name}a"], a[f"{name}b"] - b[f"{name}b"])

    def higher_thresholds(self, sigma: dict) -> dict:
        """How far C21 and C23 (Å) and C30 (µm) must move to be followed: `HIGHER_FOLLOW_RAD` at
        the aperture's edge, or 2σ."""
        geo = self.acc.geometry
        edge = _edge_phase(float(geo.semiangle_cutoff), _energy(float(geo.wavelength)))
        return {"c21": max(HIGHER_FOLLOW_RAD / edge["c21a"],
                           2 * math.hypot(sigma["c21a"], sigma["c21b"])),
                "c23": max(HIGHER_FOLLOW_RAD / edge["c23a"],
                           2 * math.hypot(sigma["c23a"], sigma["c23b"])),
                "c30": max(HIGHER_FOLLOW_RAD / edge["c30"] / 1e4, 2 * sigma["c30"])}

    def _jumped(self, fit: dict) -> bool:
        """Whether `fit` lies more than `JUMP` times the follow thresholds from the median of the
        history: the microscope changed (a step of about a depth of field in C10), rather than
        a fit of another part of the field (a tilted specimen's local defocus) or noise."""
        t = self.thresholds(fit["sigma"])
        med = {k: float(np.median([f[k] for f in self.history]))
               for k in ("c10", "rotation", "c12a", "c12b")}
        return (abs(fit["c10"] - med["c10"]) > JUMP * t["c10"]
                or abs(_wrap_deg(fit["rotation"] - med["rotation"])) > JUMP * t["rotation"]
                or math.hypot(fit["c12a"] - med["c12a"], fit["c12b"] - med["c12b"])
                > JUMP * t["c12"])

    def thresholds(self, sigma: dict) -> dict:
        """How far a fit must move from the geometry in use to be followed: C10 by a quarter
        depth of field or 2σ, the rotation by 0.1° or 2σ, C12 by 2 Å or 2σ."""
        geo = self.acc.geometry
        dof = float(geo.wavelength) / (float(geo.semiangle_cutoff) * 1e-3) ** 2
        return {"c10": max(dof / 4, 2 * sigma.get("c10", 0.0)),
                "rotation": max(0.1, 2 * sigma.get("rotation", 0.0)),
                "c12": max(2.0, 2 * math.hypot(sigma.get("c12a", 0.0), sigma.get("c12b", 0.0)))}

    def current(self) -> dict:
        """The geometry in use, in the sliders' terms."""
        geo = self.acc.geometry
        ab = geo.aberration_coefs
        a, b = c12_ab(float(ab.get("C12", 0.0)), math.degrees(float(ab.get("phi12", 0.0))))
        out = {"c10": float(ab.get("C10", 0.0)), "c12a": a, "c12b": b,
               "rotation": _wrap_deg(math.degrees(geo.rotation_angle or 0.0)
                                     + self.rotation_offset_deg)}
        for name, n in (("21", 1), ("23", 3)):
            c, phi = float(ab.get(f"C{name}", 0.0)), float(ab.get(f"phi{name}", 0.0))
            out[f"c{name}a"], out[f"c{name}b"] = c * math.cos(n * phi), c * math.sin(n * phi)
        out["c30"] = float(ab.get("C30", 0.0)) / 1e4
        return out

    def changes(self, result: dict, higher: bool = False) -> dict:
        """The slider changes that follow `result`: the parameters chosen that moved past their
        thresholds; with `higher` (a valid transfer fit this time), C21, C23 and C30 too."""
        cur, t = self.current(), self.thresholds(result["sigma"])
        out = {}
        if "c10" in self.params and abs(result["c10"] - cur["c10"]) > t["c10"]:
            out["c10"] = round(result["c10"], 1)
        if "rotation" in self.params and \
                abs(_wrap_deg(result["rotation"] - cur["rotation"])) > t["rotation"]:
            out["rotation"] = round(result["rotation"], 3)
        if "c12" in self.params and math.hypot(result["c12a"] - cur["c12a"],
                                               result["c12b"] - cur["c12b"]) > t["c12"]:
            out["c12a"], out["c12b"] = round(result["c12a"], 1), round(result["c12b"], 1)
        h = self.higher_result
        if higher and h is not None:
            t = self.higher_thresholds(h["sigma"])
            for name in HIGHER:
                if name in self.params and self._higher_moved(h, cur, name) > t[name]:
                    if name == "c30":
                        out["c30"] = round(h["c30"], 3)
                    else:
                        out[f"{name}a"], out[f"{name}b"] = (round(h[f"{name}a"], 1),
                                                            round(h[f"{name}b"], 1))
        return out

    def _follow(self, result: dict, higher: bool = False) -> None:
        changes = self.changes(result, higher)
        if not changes or self.apply is None:
            return
        try:
            self.apply(changes)
        except ValueError as exc:                       # e.g. the tuning queue is full
            self.note = f"not applied: {exc}"
            return
        self.applied += 1
        self.note = "applied " + ", ".join(f"{k} {v:g}" for k, v in changes.items())
        print(f"[autotune] {self.note} ({self.describe(result)})", flush=True)

    @staticmethod
    def describe(fit: dict) -> str:
        sig = fit["sigma"]
        return (f"C10 {fit['c10']:.1f} ± {sig['c10']:.1f} Å, rotation {fit['rotation']:.2f} ± "
                f"{sig['rotation']:.2f}°, C12 ({fit['c12a']:.1f}, {fit['c12b']:.1f}) ± "
                f"({sig['c12a']:.1f}, {sig['c12b']:.1f}) Å, rms {fit['rms_px']:.2f} px, rows "
                f"{fit['rows'][0]}-{fit['rows'][1]}"
                + (" (from the transfer fit)" if fit.get("source") == "transfer" else ""))

    def summary(self) -> str:
        """One line for the end of a series."""
        if self.result is None:
            state = self.note or self.state
            return f"[autotune] {self.fits} fits, none valid ({state})"
        return (f"[autotune] {self.fits} fits, {self.applied} applied ({self.mode}); "
                f"{self.describe(self.result)}")

    # ── what the viewer sees ──

    def meta(self) -> dict:
        meta = {"autotune_state": self.state if self.mode != "off" else "off",
                "autotune_follow_state": ("live" if self.mode == "follow" and self.applied
                                          else "ready" if self.mode == "follow" else "off")}
        last = self.last
        if last is not None:
            meta["autotune_age_s"] = round(time.monotonic() - last["time"], 2)
        info = {"mode": self.mode, "fits": self.fits, "applied": self.applied, "note": self.note,
                "params": list(self.params), "higher_orders": self.higher_orders}
        if self.result is not None:
            r = self.result
            info["fit"] = {k: {"value": round(r[k], 3), "sigma": round(r["sigma"][k], 3)}
                           for k in ("c10", "c12a", "c12b", "rotation")}
            info.update(rms_px=round(r["rms_px"], 3), rows=r["rows"], bin=r["bin"], n=r["n"],
                        source=r["source"])
        h, now = self.higher_result, (last or {}).get("higher")
        if h is not None:
            valid = bool(now and now["valid"])
            note = (f"transfer fit: median of the last {h['n']} valid fits, ± its stated error "
                    f"(the statistical one with the model's own); it explains "
                    f"{100 * h['explained']:.0f}% of the signal above shot noise")
            if not valid and now is not None:
                note += "; last fit not valid: " + "; ".join(now["reasons"])
            info.setdefault("fit", {}).update(
                {k: {"value": round(h[k], 3), "sigma": round(h["error"][k], 3), "valid": valid,
                     "note": note} for k in HIGHER_TERMS})
        if now is not None:
            info["higher"] = {"valid": now["valid"], "reasons": now["reasons"],
                              "solves": now["solves"], "wall_s": round(now["wall_s"], 3)}
        if last is not None:            # valid: the geometry, from the shifts or the transfer
            info.update(valid=last.get("geometry_valid", last["valid"]), reasons=last["reasons"],
                        fit_s=round(last["busy_s"], 4), wall_s=round(last["wall_s"], 3))
        meta["autotune"] = info
        return meta
