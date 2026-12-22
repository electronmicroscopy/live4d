"""The corrector service's offline steps: measure a probe corrector's response from the per-scan
reports of service mode (`corrector_reports`), then recommend knob changes. Nothing here, or in
the pipeline, writes to the corrector: its operator applies the changes.

    steps      the knob steps to measure the response with (about RAD at the aperture's edge)
    response   fit the response from reports of scans with the knobs stepped (STEPS, a YAML)
    recommend  what to change after a report (with a response: knob changes)
    show       reports in the corrector's notation, one line each

STEPS lists each scan's report and its knobs' offsets from the baseline, in the corrector's
units (a knob left out is at the baseline):

    - {report: out/aberrations_scan001.json, knobs: {}}
    - {report: out/aberrations_scan002.json, knobs: {A1x: 2}}
    - {report: out/aberrations_scan003.json, knobs: {A1y: 2}}

Name each knob after its aberration (C1, A1x, B2y, A2x …), or the response decides which one it
is for. A report is aberrations_scanNNN.json, a line of aberrations.jsonl, or calibrate's
calibration.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from live4d.algorithms.parallax.corrector import (
    ABERRATIONS,
    SCALE,
    UNITS,
    Policy,
    describe_recommendation,
    describe_report,
    edge_phase,
    fit_response,
    recommend,
    report_from_calibration,
)


def read_reports(path: Path) -> list[dict]:
    """The reports in `path`: one JSON report, calibrate's calibration.json, or a JSONL log."""
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if "aberrations" not in data and "geometry" in data:       # calibrate's
        return [report_from_calibration(data)]
    return [data]


def read_report(path: Path) -> dict:
    reports = read_reports(path)
    if len(reports) != 1:
        raise SystemExit(f"{path} holds {len(reports)} reports: give one")
    return reports[0]


def read_steps(path: Path) -> list[tuple[dict, dict]]:
    """(report, knob offsets) per scan of a STEPS file; report paths relative to it."""
    import yaml

    data = yaml.safe_load(path.read_text())
    if isinstance(data, dict):
        data = data.get("scans")
    if not isinstance(data, list) or not data:
        raise SystemExit(f"{path}: a list of {{report: PATH, knobs: {{KNOB: OFFSET}}}}")
    out = []
    for entry in data:
        if not isinstance(entry, dict) or "report" not in entry:
            raise SystemExit(f"{path}: each scan needs a report: {entry!r}")
        knobs = entry.get("knobs") or {}
        if not isinstance(knobs, dict) or not all(isinstance(v, (int, float))
                                                  for v in knobs.values()):
            raise SystemExit(f"{path}: knobs are KNOB: OFFSET numbers: {entry!r}")
        report = Path(entry["report"])
        out.append((read_report(report if report.is_absolute() else path.parent / report),
                    {str(k): float(v) for k, v in knobs.items()}))
    return out


def _pairs(values, kind):
    """NAME=V (or NAME=X,Y) arguments → {NAME: number or [x, y]}."""
    out = {}
    for item in values or ():
        name, eq, value = item.partition("=")
        try:
            numbers = [float(v) for v in value.split(",")]
        except ValueError:
            numbers = []
        if not eq or not name or len(numbers) not in (1, 2):
            raise SystemExit(f"{kind}: NAME=VALUE (or NAME=X,Y), not {item!r}")
        out[name] = numbers[0] if len(numbers) == 1 else numbers
    return out


def policy_from(args, base: Policy | None = None) -> Policy:
    base = base or Policy()
    targets = _pairs(args.target, "--target") if args.target else base.targets
    free = tuple(args.free) if args.free is not None else tuple(
        f for f in base.free if f not in targets)
    try:
        return Policy(gain=base.gain if args.gain is None else args.gain,
                      tolerance_rad=(base.tolerance_rad if args.tolerance_rad is None
                                     else args.tolerance_rad),
                      max_step={**base.max_step, **_pairs(args.max_step, "--max-step")},
                      targets=targets, free=free)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _policy_args(p):
    p.add_argument("--gain", type=float, default=None,
                   help="The share of the change toward the targets recommended at once, in "
                        "(0, 1] (default 0.5, or the response's).")
    p.add_argument("--tolerance-rad", type=float, default=None, metavar="RAD",
                   help="An aberration within max(RAD, 2σ) of its target at the aperture's edge "
                        "is left alone (default 0.2, or the response's).")
    p.add_argument("--max-step", nargs="+", metavar="KNOB=V",
                   help="The largest change of a knob (its units); without a response, of an "
                        "aberration (nm, C3 µm). All changes are scaled down together.")
    p.add_argument("--target", nargs="+", metavar="NAME=V",
                   help="The aberrations to drive and their targets: C1 nm, C3 µm, A1, B2 and "
                        "A2 0 or X,Y nm (default A1=0 B2=0 A2=0). The others are held.")
    p.add_argument("--free", nargs="*", metavar="NAME",
                   help="Aberrations neither driven nor held (default C1: the scans are "
                        "defocused on purpose).")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m live4d.parallax.tools.corrector",
        description="Measure a probe corrector's response from service mode's corrector reports "
                    "and recommend knob changes. Nothing is sent to the corrector.")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("steps", help="Knob steps to measure the response with.")
    s.add_argument("--semiangle", type=float, required=True, help="mrad.")
    s.add_argument("--energy", type=float, required=True, help="eV.")
    s.add_argument("--rad", type=float, default=1.5,
                   help="The phase each step should move at the aperture's edge: large against "
                        "the fit's errors, small enough for the fit to follow.")
    r = sub.add_parser("response", help="Fit the response from reports of stepped scans.")
    r.add_argument("steps", type=Path, help="The STEPS YAML: each scan's report and knob offsets.")
    r.add_argument("--out", type=Path, required=True, help="The response JSON to write.")
    r.add_argument("--knobs", nargs="+", default=None,
                   help="The knobs to fit, in this order (default: all those stepped).")
    _policy_args(r)
    c = sub.add_parser("recommend", help="What to change after a report.")
    c.add_argument("report", type=Path, help="A report (or calibrate's calibration.json).")
    c.add_argument("--response", type=Path, default=None,
                   help="The response JSON (without it: aberration changes, in the scan's frame).")
    c.add_argument("--json", action="store_true", help="Print the recommendation as JSON.")
    _policy_args(c)
    w = sub.add_parser("show", help="Reports, one line each.")
    w.add_argument("reports", type=Path, nargs="+",
                   help="Reports, JSONL logs (aberrations.jsonl) or calibration.json files.")
    return p


def _steps(args) -> None:
    edge = edge_phase(args.semiangle, args.energy)
    print(f"Steps that move about {args.rad:g} rad at the edge of a {args.semiangle:g} mrad "
          f"aperture at {args.energy / 1e3:g} kV:")
    for name, keys in ABERRATIONS.items():
        step = args.rad / edge[keys[0]] * SCALE[keys[0]]
        axes = " (each axis on its own)" if len(keys) > 1 else ""
        print(f"  {name}: {step:.3g} {UNITS[name]}{axes}")
    print("Take a baseline scan, then one per knob stepped on its own, back to the baseline "
          "after each; both signs and a repeat make the errors honest.")


def _response(args) -> None:
    from live4d.parallax.corrector import write_json

    samples = read_steps(args.steps)
    try:
        resp = fit_response(samples, args.knobs, policy=policy_from(args))
    except ValueError as exc:
        raise SystemExit(f"response: {exc}") from exc
    data = resp.as_dict()
    write_json(args.out, data)
    print(f"Fitted {len(resp.knobs)} knobs from {resp.reports} valid reports "
          f"({len(samples) - resp.reports} not valid) into {args.out}")
    for knob, d in data["knob_effects"].items():
        e = d["effects"][d["moves"]]
        main = (f"{e['per_unit']:.3g} {UNITS[d['moves']]} of {d['moves']} per unit"
                + (f" at {e['angle_deg']:.1f}°" if "angle_deg" in e else ""))
        cross = ", ".join(f"{a} {v['per_unit']:.2g} {UNITS[a]} ({v['rad']:.2g} rad)"
                          for a, v in d["effects"].items() if a != d["moves"] and v["z"] >= 3)
        print(f"  {knob}: {main}" + ("" if d["measured"] else " (NOT measured above its errors)")
              + (f"; cross-talk {cross}" if cross else ""))


def _recommend(args) -> None:
    from live4d.parallax.corrector import load_response

    report = read_report(args.report)
    resp = None
    if args.response is not None:
        try:
            resp = load_response(args.response)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    policy = policy_from(args, resp.policy if resp is not None else None)
    rec = recommend(report, resp, policy)
    if args.json:
        print(json.dumps(rec, indent=2, default=str))
        return
    print(describe_report(report))
    print(describe_recommendation(rec))


def _show(args) -> None:
    for path in args.reports:
        for report in read_reports(path):
            tag = report.get("scan") or path.name
            print(f"{tag}: {describe_report(report)}")
            if "recommendation" in report:
                print(f"{' ' * len(tag)}  {describe_recommendation(report['recommendation'])}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    {"steps": _steps, "response": _response, "recommend": _recommend, "show": _show}[
        args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
