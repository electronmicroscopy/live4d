"""Per-scan corrector reports (`corrector_reports`): measure and recommend, never write to the
corrector.

At the end of each complete scan, the runtime has autotune's tracker fit that scan's whole field
(`AutotuneTracker.report`). The fit is the shifts' and the transfer's, whatever autotune's mode
and `higher_orders`. Here each fit becomes `<out_dir>/aberrations_<scan>.json` and a line of
`<out_dir>/aberrations.jsonl`:
- the aberrations in the corrector's notation (C1, A1, B2, A2, C3) ± their stated errors;
- the verdict, the shift fit's quadratic values beside them, and the fit's cost;
- what to change (`live4d.algorithms.parallax.corrector.recommend`): knob changes with a
  measured response (`corrector_response`, made by `tools/corrector response`), else the
  aberration changes, in the scan's frame.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from live4d.algorithms.parallax.corrector import (
    Response,
    describe_recommendation,
    describe_report,
    recommend,
    report_from_fits,
)


def load_response(path) -> Response:
    """A response written by `tools/corrector response`."""
    path = Path(path)
    try:
        return Response.from_dict(json.loads(path.read_text()))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"corrector response {path}: {exc}") from exc


def _plain(value):
    """`value` with non-finite floats as None (strict JSON)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):                    # numpy scalars and arrays
        return _plain(value.tolist())
    return value


def write_json(path: Path, data: dict) -> None:
    """`data` to `path`, whole or not at all (a reader never sees half a file)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_plain(data), indent=2, ensure_ascii=False))
    os.replace(tmp, path)


class CorrectorReports:
    """Writes the reports into `out_dir`; `response`: a response file's path (None: aberration
    changes only)."""

    def __init__(self, out_dir, response=None):
        self.out_dir = Path(out_dir)
        self.response = load_response(response) if response else None
        self.written = 0
        self.last: dict | None = None

    def write(self, tag: str, fit: dict | None, note: str = "", *, semiangle: float,
              energy: float, scan_sampling: float, scan: tuple) -> dict:
        """The report of scan `tag` from autotune's `fit` (None: not fitted, `note` says why)."""
        extra = {"scan": tag, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "scan_shape": [int(v) for v in scan], "scan_sampling": float(scan_sampling)}
        if fit is None:
            report = report_from_fits(None, None, semiangle=semiangle, energy=energy, **extra)
            report["reasons"] = [note or "not fitted"]
        else:
            extra.update({k: fit[k] for k in ("busy_s", "latency_s", "wall_s", "bin", "groups",
                                              "iterations") if k in fit})
            report = report_from_fits(fit, fit.get("higher"), semiangle=semiangle, energy=energy,
                                      **extra)
        report["recommendation"] = recommend(report, self.response)
        if self.response is not None:
            report["response"] = {"knobs": list(self.response.knobs),
                                  "reports": self.response.reports}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.out_dir / f"aberrations_{tag}.json", report)
        with open(self.out_dir / "aberrations.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(_plain(report), ensure_ascii=False) + "\n")
        self.written += 1
        self.last = report
        cost = (f" (fitted in {fit['busy_s']:.2f} s of work, {fit['latency_s']:.1f} s after "
                f"its end)" if fit is not None and "latency_s" in fit else "")
        print(f"[corrector] {tag}: {describe_report(report)}{cost}", flush=True)
        print(f"[corrector] {tag}: {describe_recommendation(report['recommendation'])}",
              flush=True)
        return report
