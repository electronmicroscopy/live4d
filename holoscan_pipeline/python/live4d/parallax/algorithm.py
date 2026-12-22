"""ParallaxAlgorithm — wire parallax / tcBF into the generic runner.

This is the whole "how to add a method" story in one file: declare the CLI flags that shape the
geometry, build the accumulator from them, and save the result. The runner (`live4d.parallax.offline`) and the
ingest graph never mention parallax — they see only the `Algorithm` / `Accumulator` contracts.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from live4d.algorithms.base import Accumulator, Algorithm
from live4d.algorithms.parallax.config import (
    add_readout_args,
    add_tuning_args,
    config_from_args,
    join_negative_floats,
    missing_acquisition_args,
    readout_from_args,
    resolve_sync,
)
from live4d.algorithms.parallax.engine import (
    ParallaxAccumulator,
    preprocess_geometry,
)
from live4d.parallax.settings import AUTOTUNE_PARAMS, rename_flags


class ParallaxAlgorithm(Algorithm):
    name = "parallax"

    def add_cli_args(self, parser: argparse.ArgumentParser) -> None:
        # Geometry presets first, then the shared physics/tuning knobs.
        g = parser.add_argument_group("parallax geometry and target aberrations")
        g.add_argument(
            "--detector", type=int, nargs=2, default=None, metavar=("HY", "HX"),
            help="Detector geometry (default: config, 192x192; --binned preset: 96x96). Changing "
                 "the detector changes the BF disk — set --angular-sampling to match the mode.")
        g.add_argument(
            "--binned", action="store_true",
            help="ARINA 2×2-binned preset: 96×96 detector (give --angular-sampling of the "
                 "binned mode).")
        add_tuning_args(g)        # --defocus/--rotation/--upsampling/physics/--scan/--center
        f = parser.add_argument_group("parallax frame processing (per frame, as frames arrive)")
        f.add_argument(
            "--subtract-frame-mean", action="store_true",
            help="Subtract each frame's mean over its bright-field pixels before it is added in "
                 "(as the reference implementation does). This removes the amplitude contrast "
                 "(mass-thickness, diffraction) over regions larger than about the probe, and the "
                 "frame-to-frame changes in beam intensity. Default: off, the mean is kept.")
        add_readout_args(parser)  # --no-phase-flip/--no-dc-correct/--normalize/filters
        o = parser.add_argument_group(
            "direct ptychography (OBF weighting, beside parallax; --accumulate latest)")
        o.add_argument(
            "--precompute-direct-ptycho-weights", action="store_true",
            help="Build direct ptychography's weights (its Gram: they depend on the probe, the "
                 "bright-field pixels, the rotation and the output grid, not on the data) from the "
                 "start and again after every retune, a step at a time beside the frames, so that "
                 "choosing it in the viewer's channel list needs only a sweep of the frames held. "
                 "The viewer's 'direct ptychography weights' checkbox.")
        o.add_argument(
            "--compute-direct-ptycho", action="store_true",
            help="Reconstruct direct ptychography from the start, as choosing it in the viewer's "
                 "channel list does: the live channel `direct_ptycho` and "
                 "parallax_direct_ptycho.npy, on the parallax output grid, for a run without a "
                 "viewer. It follows the frames the store holds within --direct-ptycho-share of "
                 "the branch's time; slower than the frames, it lags and shows each position's "
                 "newest frame.")
        o.add_argument(
            "--direct-ptycho-share", type=float, default=0.4, metavar="F",
            help="The share of the parallax branch's time direct ptychography may take, on its "
                 "stream: after each batch, this fraction of the time since the previous one "
                 "(0.5-50 ms), saved up into steps of 8 ms, and of the live tick's period once no "
                 "batch comes. Live, the share shrinks while the branch is busy. Direct "
                 "ptychography keeps up with the frames when its rate times this share exceeds the "
                 "frame rate.")

        a = parser.add_argument_group(
            "live aberration fitting (autotune, beside parallax; --accumulate latest)")
        a.add_argument(
            "--higher-orders", action="store_true",
            help="C21, C23 and C30 live: the viewer's sliders for them (shown anyway when one is "
                 "set), which direct ptychography alone corrects, and, with --autotune, the "
                 "transfer fit that measures them, about half a second of work every fit, spread "
                 "over the steps. Where the shifts are not valid (in focus, most crystals) the "
                 "transfer fit gives C10, C12 and the rotation too. Without it the sliders and "
                 "the fit are the quadratic ones. The viewer's 'higher orders' switch.")
        a.add_argument(
            "--autotune", choices=("off", "measure", "follow"), default="off",
            help="Fit C10, C12/phi12 and the rotation to the shifts between the virtual bright-"
                 "field images of the frames held (and, with --higher-orders, all of them to the "
                 "direct ptychography transfer), every --autotune-every seconds. measure: show "
                 "the fit (± its error) beside the viewer's sliders; follow: also apply a valid "
                 "fit that moved past a threshold, as moving the sliders would (moving one by "
                 "hand drops back to measure). The viewer's 'fit aberrations' and 'apply fit' "
                 "switches.")
        a.add_argument(
            "--autotune-params", nargs="+", choices=AUTOTUNE_PARAMS,
            default=list(AUTOTUNE_PARAMS), metavar="P",
            help="What follow mode applies, of what is fitted: c10, c12 (C12 with phi12), "
                 "rotation, c21, c23 and/or c30 (each with its angle; fitted with "
                 "--higher-orders). Default: all of them.")
        a.add_argument(
            "--autotune-share", type=float, default=0.25, metavar="F",
            help="The share of the parallax branch's time the fit may take, as "
                 "--direct-ptycho-share.")
        a.add_argument(
            "--autotune-every", type=float, default=2.0, metavar="S",
            help="Seconds between the starts of two fits.")
        a.add_argument(
            "--autotune-rows", type=int, default=0, metavar="N",
            help="Fit the N most recently written scan rows (0: the whole field); fewer rows "
                 "follow the microscope faster.")
        c = parser.add_argument_group(
            "corrector reports (measure and recommend; --accumulate latest)")
        c.add_argument(
            "--corrector-reports", action="store_true",
            help="At the end of each complete scan, fit its whole field (the shifts, then the "
                 "transfer: C1, A1, B2, A2 and C3, whatever --autotune) and write "
                 "aberrations_scanNNN.json and a line of aberrations.jsonl to --out-dir, with "
                 "what to change. Nothing is sent to the corrector.")
        c.add_argument(
            "--corrector-response", default="", metavar="PATH",
            help="The corrector's measured response (tools/corrector response), so that the "
                 "reports recommend knob changes; without it they give the aberration changes, "
                 "in the scan's frame.")

    def preprocess_argv(self, argv: list[str]) -> list[str]:
        # `--defocus -1.5e4` etc.: scientific-notation negatives read as flags otherwise.
        return join_negative_floats(rename_flags(argv))

    def check_args(self, args: argparse.Namespace) -> list[str]:
        problems = missing_acquisition_args(args)
        for flag in ("compute_direct_ptycho", "precompute_direct_ptycho_weights"):
            if getattr(args, flag, False) and getattr(args, "accumulate", "scan") != "latest":
                problems.append(f"--{flag.replace('_', '-')} needs --accumulate latest (direct "
                                f"ptychography follows the frames its store holds)")
        if getattr(args, "autotune", "off") != "off" and \
                getattr(args, "accumulate", "scan") != "latest":
            problems.append("--autotune needs --accumulate latest (it fits the frames its store "
                            "holds)")
        if getattr(args, "corrector_reports", False) and \
                getattr(args, "accumulate", "scan") != "latest":
            problems.append("--corrector-reports needs --accumulate latest (it fits the frames "
                            "its store holds)")
        if getattr(args, "corrector_response", "") and not getattr(args, "corrector_reports",
                                                                   False):
            problems.append("--corrector-response is used by --corrector-reports: give it too")
        return problems

    @staticmethod
    def _geometry(args: argparse.Namespace):
        cfg = config_from_args(args)   # incl. --detector / --binned / --detector-layout
        return cfg, preprocess_geometry(
            det_shape=cfg.detector_shape, scan_shape=cfg.scan_shape,
            scan_sampling=cfg.scan_sampling, energy=cfg.energy,
            semiangle_cutoff=cfg.semiangle_cutoff, angular_sampling=cfg.angular_sampling,
            aberration_coefs=cfg.aberration_coefs, rotation_angle=cfg.rotation_angle,
            upsampling_factor=cfg.upsampling_factor, probe_center=cfg.probe_center,
            flip_cols=cfg.flip_cols,
        )

    def build(self, args: argparse.Namespace) -> Accumulator:
        resolve_sync(args)
        cfg, geo = self._geometry(args)

        rot_deg = 0.0 if cfg.rotation_angle is None else float(np.rad2deg(cfg.rotation_angle))
        center_str = ("frame center" if cfg.probe_center is None
                      else f"({cfg.probe_center[0]:.4g}, {cfg.probe_center[1]:.4g})")
        print(f"[parallax] BF pixels = {geo.n_bf}, "
              f"C10 = {cfg.aberration_coefs.get('C10', 0.0):.4g} Å, rotation = {rot_deg:.4g}°, "
              f"max |shift| = {int(np.abs(geo.shifts).max())} px, upsampling = {geo.upsampling_factor:g} "
              f"({geo.upsampled_scan_gpts[0]}x{geo.upsampled_scan_gpts[1]}), "
              f"angular sampling = {cfg.angular_sampling[0]:.4g} mrad/px, disk center = {center_str}"
              f"{', columns flipped' if cfg.flip_cols else ''}, frame mean "
              f"{'subtracted' if getattr(args, 'subtract_frame_mean', False) else 'kept'}",
              flush=True)
        radius = cfg.semiangle_cutoff / cfg.angular_sampling[0]
        print(f"[parallax] BF disk radius = {radius:.3g} px (semiangle {cfg.semiangle_cutoff:g} mrad"
              f" / {cfg.angular_sampling[0]:g} mrad/px): compare with the disk on a frame",
              flush=True)
        if geo.n_clipped:
            print(f"[parallax] WARNING: {geo.n_clipped} of {geo.n_clipped + geo.n_bf} BF-disk "
                  f"pixels fall outside the {cfg.detector_shape[0]}x{cfg.detector_shape[1]} frame "
                  f"and are left out. Check --center, --semiangle and --angular-sampling.",
                  flush=True)

        mode = getattr(args, "accumulate", "scan")
        acc = ParallaxAccumulator(geo, device=getattr(args, "device", None),
                                  readout=readout_from_args(args),
                                  accumulate="all" if mode == "scan" else mode,
                                  wrap_ids=mode != "scan",
                                  subtract_frame_mean=getattr(args, "subtract_frame_mean", False),
                                  track_passes=bool(getattr(args, "save_passes", False)),
                                  pass_average=getattr(args, "pass_average", 1.0),
                                  render_bin=getattr(args, "render_bin", 1))
        if mode == "latest":
            itemsize = 4 if getattr(args, "dtype", "uint16") == "uint32" else 2
            print(f"[parallax] accumulate=latest: keeping the newest frame per scan position "
                  f"(~{acc.store_bytes(itemsize) / 1e6:,.0f} MB on {acc.device}; the Python "
                  f"ingest stores 32-bit)", flush=True)
            if getattr(args, "autotune", "off") != "off" or \
                    getattr(args, "corrector_reports", False):
                self._attach_autotune(acc, args)
            if getattr(args, "compute_direct_ptycho", False) or \
                    getattr(args, "precompute_direct_ptycho_weights", False):
                self._attach_direct_ptycho(acc, args, itemsize=itemsize)
        elif mode in ("reset", "swap"):
            avg = getattr(args, "pass_average", 1.0)
            print(f"[parallax] accumulate={mode}: a fresh image per pass, the last completed pass "
                  f"kept" + (f", blended with weight {avg:g}" if mode == "swap" and avg < 1 else "")
                  + f" (~{2 * acc.out.numel() * 4 / 1e6:,.0f} MB on {acc.device})", flush=True)
        return acc

    @staticmethod
    def _attach_direct_ptycho(acc, args, itemsize: int = 2):
        """Attach direct ptychography's tracker to a `latest` accumulator (`acc.direct_ptycho`); the
        sink steps it."""
        from live4d.parallax.direct_ptycho import DirectPtychoTracker     # torch-heavy, on demand
        on = bool(getattr(args, "compute_direct_ptycho", False))
        tracker = DirectPtychoTracker(
            acc, enabled=on, live_every=getattr(args, "live_every", 0.2),
            precompute=bool(getattr(args, "precompute_direct_ptycho_weights", False)))
        print("[parallax] direct ptychography: "
              + (f"reconstructed beside parallax from the frames the store holds (with its own copy "
                 f"of them, ~{acc.store_bytes(itemsize) / 1e6:,.0f} MB more)" if on
                 else "its weights are built beside parallax"), flush=True)
        return tracker

    #: the runtime's way of applying a fit like the viewer's requests (`ParallaxRuntime._apply_fit`)
    apply_fit = None

    def _attach_autotune(self, acc, args):
        """Attach the live fit to a `latest` accumulator (`acc.autotune`); the sink steps it."""
        from live4d.parallax.autotune import AutotuneTracker
        geo = acc.geometry
        offset = float(args.rotation) - math.degrees(geo.rotation_angle or 0.0)
        apply = self.apply_fit or (lambda changes: self.retune(
            acc, args, {**changes, "applied_by": "autotune"}))
        higher = bool(getattr(args, "higher_orders", False))
        tracker = AutotuneTracker(acc, mode=args.autotune, params=tuple(args.autotune_params),
                                  every_s=args.autotune_every, rows=args.autotune_rows,
                                  apply=apply, rotation_offset_deg=offset, higher_orders=higher)
        groups = (f"{tracker.plan.n_groups} groups of {tracker.plan.size}x{tracker.plan.size} "
                  f"bright-field px")
        reports = getattr(args, "corrector_reports", False)
        if args.autotune == "off":
            print(f"[parallax] autotune: off; corrector reports fit each complete scan's whole "
                  f"field ({groups}, then the transfer fit)", flush=True)
        else:
            print(f"[parallax] autotune: {args.autotune}, fitting {groups} every "
                  f"{args.autotune_every:g} s" + (f" over the last {args.autotune_rows} rows"
                                                   if args.autotune_rows else "")
                  + (", then the transfer fit (C21, C23 and C30 too)" if higher else "")
                  + ("; and each complete scan's whole field for its corrector report"
                     if reports else ""), flush=True)
        return tracker

    def _update_autotune(self, acc, args) -> None:
        """Bring the running accumulator's live fit in line with `args.autotune`."""
        if acc is None or getattr(acc, "accumulate", None) != "latest":
            return
        tracker = getattr(acc, "autotune", None)
        if tracker is None:
            if args.autotune != "off":
                self._attach_autotune(acc, args)
            return
        tracker.set_mode(args.autotune)
        tracker.set_higher_orders(bool(getattr(args, "higher_orders", False)))

    def _update_direct_ptycho(self, acc, args) -> None:
        """Bring the running accumulator's direct ptychography in line with `args` (the switch and
        the channel)."""
        if acc is None or getattr(acc, "accumulate", None) != "latest":
            return
        on = bool(getattr(args, "compute_direct_ptycho", False))
        weights = bool(getattr(args, "precompute_direct_ptycho_weights", False))
        tracker = getattr(acc, "direct_ptycho", None)
        if tracker is None:
            if on or weights:
                self._attach_direct_ptycho(acc, args)
            return
        tracker.set_precompute(weights)
        tracker.set_enabled(on)

    def live_switches(self, args: argparse.Namespace, acc: Accumulator | None) -> list[dict]:
        latest = args.accumulate == "latest"
        mode = getattr(args, "autotune", "off")
        return [{"name": "direct_ptycho_weights", "label": "direct ptychography weights",
                 "value": bool(getattr(args, "precompute_direct_ptycho_weights", False)),
                 "available": latest,
                 "title": "build direct ptychography's weights (its Gram) beside parallax, and "
                          "again after a retune, so that choosing it in the channel list needs "
                          "only a sweep of the frames held "
                          "(parallax.precompute_direct_ptycho_weights)"},
                {"name": "higher_orders", "label": "higher orders",
                 "value": bool(getattr(args, "higher_orders", False)), "available": latest,
                 "title": "C21, C23 and C30: their sliders, corrected by direct ptychography "
                          "alone (parallax stays quadratic), and, while the aberrations are "
                          "fitted, the transfer fit that measures them, about half a second of "
                          "work every fit (parallax.higher_orders)"},
                {"name": "autotune", "label": "fit aberrations", "value": mode != "off",
                 "available": latest,
                 "title": "fit C10, C12 and the rotation (and, with 'higher orders', C21, C23 and "
                          "C30) to the frames held every few seconds; the fit (± its error) "
                          "shows beside the sliders (parallax.autotune: measure)"},
                {"name": "autotune_follow", "label": "apply fit", "value": mode == "follow",
                 "available": latest,
                 "title": "also apply a valid fit that moved past its threshold, as moving the "
                          "sliders would; moving a slider by hand turns this off "
                          "(parallax.autotune: follow)"}]

    def live_channels(self, args: argparse.Namespace, acc: Accumulator | None) -> list[dict]:
        return [{"name": "direct_ptycho", "label": "direct ptychography",
                 "active": bool(getattr(args, "compute_direct_ptycho", False)),
                 "available": args.accumulate == "latest"}]

    # ── live tuning: C10, the rotation, and C12 as Cartesian components (like stigmators) ──

    #: the higher orders' Cartesian components (`_ab`): name, the multiple of the angle
    _COMPONENTS = (("12", 2), ("21", 1), ("23", 3))

    @staticmethod
    def _ab(args, name: str = "12", n: int = 2) -> tuple[float, float]:
        """C_name (cos nφ, sin nφ) of `args.c<name>` (Å) and `args.phi<name>` (degrees)."""
        c = float(getattr(args, f"c{name}", None) or 0.0)
        phi = math.radians(float(getattr(args, f"phi{name}", None) or 0.0))
        return c * math.cos(n * phi), c * math.sin(n * phi)

    @classmethod
    def _c12_ab(cls, args) -> tuple[float, float]:
        return cls._ab(args, "12", 2)

    def live_params(self, args: argparse.Namespace) -> list[dict]:
        c10 = float(args.defocus)
        a, b = self._c12_ab(args)
        c12_span = max(100.0, 3 * math.hypot(a, b))
        quadratic = [
            {"name": "c10", "label": "C10", "unit": "Å", "value": c10, "step": 1,
             "span": max(300.0, 0.5 * abs(c10))},
            {"name": "rotation", "label": "rotation", "unit": "°", "value": float(args.rotation),
             "step": 0.05, "span": 10.0},
            {"name": "c12a", "label": "C12 a", "unit": "Å", "value": round(a, 3), "step": 1,
             "span": c12_span},
            {"name": "c12b", "label": "C12 b", "unit": "Å", "value": round(b, 3), "step": 1,
             "span": c12_span},
        ]
        # the higher orders, shown where direct ptychography can run, with `higher_orders` or a
        # value set (nothing applied is hidden); listed always, so that a reset restores them
        higher = self._higher_params(args)
        shown = getattr(args, "accumulate", "scan") == "latest" and (
            bool(getattr(args, "higher_orders", False)) or any(p["value"] for p in higher))
        return quadratic + [{**p, "hidden": not shown} for p in higher]

    def _higher_params(self, args) -> list[dict]:
        """The sliders of C21 and C23 (as C12's, Cartesian components) and of C30 (µm): direct
        ptychography's alone. Each spans three radians at the aperture's edge, or three times its
        value."""
        from live4d.algorithms.direct_ptycho.aberrations import _edge_phase
        edge = _edge_phase(float(args.semiangle), float(args.energy))
        only = ("corrected by direct ptychography only: parallax stays quadratic, and C10 stays "
                "its best quadratic fit (parallax.{})")
        out = []
        for name, n, label in (("21", 1, "C21"), ("23", 3, "C23")):
            a, b = self._ab(args, name, n)
            span = max(3 / edge[f"c{name}a"], 3 * math.hypot(a, b))
            for part, value in (("a", a), ("b", b)):
                out.append({"name": f"c{name}{part}", "label": f"{label} {part}", "unit": "Å",
                            "value": round(value, 1), "step": 1, "span": round(span),
                            "title": f"{label} ({'cos' if part == 'a' else 'sin'} "
                                     f"{n if n > 1 else ''}φ{name}), "
                                     + only.format(f"c{name}, phi{name}")})
        c30 = float(getattr(args, "c30", None) or 0.0) / 1e4
        out.append({"name": "c30", "label": "C30", "unit": "µm", "value": round(c30, 3),
                    "step": 0.05, "span": round(max(3 / edge["c30"] / 1e4, 3 * abs(c30)), 1),
                    "title": "C30 (µm), " + only.format("c30, in Å")})
        return out

    def retune(self, acc: Accumulator, args: argparse.Namespace, values: dict) -> str:
        """C10 → --defocus, rotation → --rotation, (C12 a, C12 b) = C12 (cos 2φ12, sin 2φ12) →
        --c12 / --phi12, and likewise C21 (cos φ21, sin φ21), C23 (cos 3φ23, sin 3φ23) and C30
        (µm) → --c21 … --c30 (Å), direct ptychography's alone; then re-shift the running
        accumulator (`set_geometry`, after which direct
        ptychography's next steps rebuild its weights). "direct_ptycho" starts or stops the direct
        ptychography reconstruction (the channel), "direct_ptycho_weights" its weights'
        precomputation (the switch). "autotune" and "autotune_follow" switch the live fit between
        off, measure and follow; values marked `applied_by: autotune` are the fit's own, any other
        geometry change drops follow back to measure. "higher_orders" shows the higher orders'
        sliders and adds the transfer fit to autotune's."""
        unknown = set(values) - {"c10", "rotation", "c12a", "c12b", "c21a", "c21b", "c23a",
                                 "c23b", "c30", "direct_ptycho", "direct_ptycho_weights",
                                 "higher_orders", "autotune", "autotune_follow", "applied_by"}
        if unknown:
            raise ValueError(f"not tunable: {', '.join(sorted(unknown))}")
        values = dict(values)
        notes = []
        by_fit = values.pop("applied_by", None) == "autotune"
        direct_ptycho = values.pop("direct_ptycho", None)
        weights = values.pop("direct_ptycho_weights", None)
        fit, follow = values.pop("autotune", None), values.pop("autotune_follow", None)
        higher = values.pop("higher_orders", None)
        if (direct_ptycho or weights) and args.accumulate != "latest":
            raise ValueError("direct ptychography needs accumulate latest: it follows the frames "
                             "the store holds")
        if higher and args.accumulate != "latest":
            raise ValueError("the higher orders need accumulate latest: direct ptychography "
                             "alone corrects them")
        if (fit or follow) and args.accumulate != "latest":
            raise ValueError("autotune needs accumulate latest: it fits the frames the store holds")
        if direct_ptycho is not None:
            args.compute_direct_ptycho = bool(direct_ptycho)
        if weights is not None:
            args.precompute_direct_ptycho_weights = bool(weights)
        autotune = getattr(args, "autotune", "off")
        if fit is not None:
            autotune = ("follow" if autotune == "follow" else "measure") if fit else "off"
        if follow is not None:
            autotune = "follow" if follow else ("measure" if autotune != "off" else "off")
        if values and not by_fit and autotune == "follow" and follow is None:
            autotune = "measure"                       # a hand-set value: stop following
            notes.append("set by hand: autotune back to measure")
        changed = autotune != getattr(args, "autotune", "off")
        args.autotune = autotune
        if higher is not None and bool(higher) != bool(getattr(args, "higher_orders", False)):
            args.higher_orders = bool(higher)
            changed = True
            notes.append("higher orders: their sliders, and the transfer fit while the "
                         "aberrations are fitted" if higher else
                         "the quadratic fit only (C21, C23 and C30 keep the values set)")
        if values:
            notes.append(("fit applied: " if by_fit else "")
                         + self._retune_geometry(acc, args, values))
        if changed:
            self._update_autotune(acc, args)
        if direct_ptycho is not None or weights is not None:
            self._update_direct_ptycho(acc, args)
        return "; ".join(notes)

    def _retune_geometry(self, acc: Accumulator, args: argparse.Namespace, values: dict) -> str:
        if "c10" in values:
            args.defocus = float(values["c10"])
        if "rotation" in values:
            args.rotation = float(values["rotation"])
        for name, n in self._COMPONENTS:
            if f"c{name}a" in values or f"c{name}b" in values:
                a0, b0 = self._ab(args, name, n)
                a = float(values.get(f"c{name}a", a0))
                b = float(values.get(f"c{name}b", b0))
                setattr(args, f"c{name}", math.hypot(a, b))
                setattr(args, f"phi{name}", math.degrees(math.atan2(b, a)) / n)
        if "c30" in values:
            args.c30 = float(values["c30"]) * 1e4               # the slider's µm, in Å
        _, geo = self._geometry(args)
        return acc.set_geometry(geo) if acc is not None else "from the first frame"

    def tuned_flags(self, args: argparse.Namespace) -> list[str]:
        flags = [f"--defocus={float(args.defocus):.1f}", f"--rotation={float(args.rotation):.2f}"]
        for name in ("12", "21", "23"):
            if getattr(args, f"c{name}", None):
                flags += [f"--c{name}={float(getattr(args, f'c{name}')):.1f}",
                          f"--phi{name}={float(getattr(args, f'phi{name}', None) or 0.0):.1f}"]
        if getattr(args, "c30", None):
            flags.append(f"--c30={float(args.c30):.0f}")
        if getattr(args, "higher_orders", False):
            flags.append("--higher-orders")
        if getattr(args, "precompute_direct_ptycho_weights", False):
            flags.append("--precompute-direct-ptycho-weights")
        return flags

    # readout channel → saved file (the raw sum keeps its historical name)
    _FILES = {"raw": "parallax_recon.npy", "parallax": "parallax_corrected.npy",
              "phase_flipped": "parallax_phase_flipped.npy", "coverage": "parallax_coverage.npy",
              "direct_ptycho": "parallax_direct_ptycho.npy"}

    def save(self, acc: Accumulator, out_dir: Path, tag: str = "") -> None:
        """Save every readout channel; with a `tag` (continuous mode) also a numbered copy of each,
        so a session keeps all its scans while the plain names always hold the latest one.
        Direct ptychography's latest image is saved as it is (the runtime finishes it first at the
        end of a finite acquisition, `DirectPtychoTracker.finalize`)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        tracker = getattr(acc, "direct_ptycho", None)
        if tracker is not None and tracker.enabled:
            print(f"[direct_ptycho] saving its latest image ({tracker.state}, "
                  f"{100 * tracker.coverage:.0f}% of the frames held covered)", flush=True)
        images = acc.images() if hasattr(acc, "images") else {"raw": acc.result()}
        names = []
        for channel, image in images.items():
            name = self._FILES.get(channel, f"parallax_{channel}.npy")
            np.save(out_dir / name, image)
            names.append(name)
            if tag:
                tagged = name.replace(".npy", f"_{tag}.npy")
                np.save(out_dir / tagged, image)
                names.append(tagged)
        np.save(out_dir / "parallax_shifts.npy", acc.geometry.shifts)   # parallax-specific extra
        print(f"[parallax] saved {' + '.join(names)} + parallax_shifts.npy to {out_dir}",
              flush=True)

    def save_pass(self, acc: Accumulator, out_dir: Path, k: int, dtype: str = "float32",
                  executor=None) -> None:
        """The readout channels of completed pass `k` → `<out_dir>/passes/parallax_<channel>_
        passNNNN.npy` (`parallax_corrected_…`, `parallax_phase_flipped_…`): a movie of the
        session, one frame per pass. The arrays are copied to the host here; the files are
        written by `executor` when given, off the hot path."""
        images = {k_: v.astype(dtype) for k_, v in acc.images().items() if k_ != "raw"}
        folder = out_dir / "passes"

        def write():
            folder.mkdir(parents=True, exist_ok=True)
            for channel, image in images.items():
                name = self._FILES.get(channel, f"parallax_{channel}.npy")
                np.save(folder / name.replace(".npy", f"_pass{k:04d}.npy"), image)
            print(f"[parallax] pass {k} saved to {folder}", flush=True)

        if executor is None:
            write()
        else:
            executor.submit(write)
