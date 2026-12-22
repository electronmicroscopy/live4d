"""The corrector service (`live4d.algorithms.parallax.corrector`, `live4d.parallax.corrector`):
the corrector's notation, the response fitted from scans with knobs stepped (against a simulated
corrector whose response the fit does not see: turned axes, scales and cross-talk), the
recommendations' gates and limits, a closed loop that converges (with a response measured with
noise, one mis-scaled and one that is not linear), and the per-scan reports of the runtime
(read at a scan's end, fitted later; incomplete scans reported, not fitted)."""

from __future__ import annotations

import cmath
import time
import json
import math

import numpy as np
import pytest

from live4d.algorithms.parallax.corrector import (
    ABERRATIONS,
    TERMS,
    Policy,
    Response,
    SimulatedCorrector,
    edge_phase,
    fit_response,
    make_report,
    recommend,
    report_from_calibration,
    report_from_fits,
)

SEMIANGLE, ENERGY = 30.0, 200e3
KNOBS = ("C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y")
#: stated errors of a fit, Å (0.1, 0.11, 0.06, 0.05 and 0.08 rad at the aperture's edge)
SIGMA = {"c10": 1.0, "c12a": 1.0, "c12b": 1.0, "c21a": 25.0, "c21b": 25.0, "c23a": 20.0,
         "c23b": 20.0, "c30": 1500.0}
#: the aberrations at the knobs' zero: A1 6 nm, B2 30 nm (C21 900 Å), A2 60 nm, C3 5 µm
OFFSET = {"c10": -600.0, "c12a": 45.0, "c12b": -40.0, "c21a": 700.0, "c21b": -560.0,
          "c23a": 400.0, "c23b": 450.0, "c30": 5e4}
#: a knob step of about 1-2 rad at the edge each (nm)
STEPS = {"C1": 2.0, "A1x": 2.0, "A1y": 2.0, "B2x": 20.0, "B2y": 20.0, "A2x": 50.0, "A2y": 50.0}


def _true_response() -> np.ndarray:
    """Å of each term per knob unit (nm): A1's axes turned 34° and scaled 0.92, B2's −50° and
    1.1, A2's 120° and 0.8; B2's knobs also move A1 (0.25 nm per nm, turned 10°) and C1 (0.5)."""
    r = np.zeros((len(TERMS), len(KNOBS)))
    i = {t: TERMS.index(t) for t in TERMS}

    def put(knob, name, z, scale):            # complex change z of aberration `name` per unit
        a, b = ABERRATIONS[name]
        r[i[a], KNOBS.index(knob)] += scale * z.real
        r[i[b], KNOBS.index(knob)] += scale * z.imag

    r[i["c10"], KNOBS.index("C1")] = 10.0
    g, h, k = (cmath.rect(0.92, math.radians(34)), cmath.rect(1.1, math.radians(-50)),
               cmath.rect(0.8, math.radians(120)))
    for knob, unit in (("x", 1), ("y", 1j)):
        put(f"A1{knob}", "A1", g * unit, 10.0)
        put(f"B2{knob}", "B2", h * unit, 30.0)
        put(f"B2{knob}", "A1", cmath.rect(0.25, math.radians(10)) * unit, 10.0)
        put(f"A2{knob}", "A2", k * unit, 10.0)
    r[i["c10"], KNOBS.index("B2x")] += 5.0
    return r


def _corrector(seed=0, **kw):
    return SimulatedCorrector(KNOBS, _true_response(), [OFFSET[t] for t in TERMS], sigma=SIGMA,
                              semiangle=SEMIANGLE, energy=ENERGY, seed=seed, **kw)


def _measure_response(sim, repeats=2, policy=None) -> Response:
    """The response from scans at the baseline and with each knob stepped on its own, both
    ways, `repeats` times each."""
    samples = []
    for _ in range(repeats):
        samples.append((sim.measure(), {}))
        for knob, step in STEPS.items():
            for sign in (1, -1):
                sim.change({knob: sign * step})
                samples.append((sim.measure(), {knob: sign * step}))
                sim.change({knob: -sign * step})
    return fit_response(samples, KNOBS, policy=policy)


def test_the_notation_and_the_edge_phase():
    """B2 = C21/3, A1 = C12, A2 = C23 in nm, C3 = C30 in µm, the angles those of the sliders;
    the phase at the edge is the fit's own (`_edge_phase`)."""
    from live4d.algorithms.direct_ptycho.aberrations import _edge_phase

    assert edge_phase(SEMIANGLE, ENERGY) == pytest.approx(_edge_phase(SEMIANGLE, ENERGY))
    c12, phi12, c21, phi21, c23, phi23 = 30.0, 20.0, 900.0, -40.0, 450.0, 25.0
    terms = {"c10": -500.0, "c30": 2e4,
             "c12a": c12 * math.cos(2 * math.radians(phi12)),
             "c12b": c12 * math.sin(2 * math.radians(phi12)),
             "c21a": c21 * math.cos(math.radians(phi21)), "c21b": c21 * math.sin(math.radians(phi21)),
             "c23a": c23 * math.cos(3 * math.radians(phi23)),
             "c23b": c23 * math.sin(3 * math.radians(phi23))}
    ab = make_report(terms, SIGMA, semiangle=SEMIANGLE, energy=ENERGY)["aberrations"]
    assert ab["C1"]["value"] == pytest.approx(-50.0) and ab["C1"]["unit"] == "nm"
    assert ab["A1"]["magnitude"] == pytest.approx(3.0) and ab["A1"]["angle_deg"] == pytest.approx(phi12)
    assert ab["B2"]["magnitude"] == pytest.approx(30.0) and ab["B2"]["angle_deg"] == pytest.approx(phi21)
    assert ab["A2"]["magnitude"] == pytest.approx(45.0) and ab["A2"]["angle_deg"] == pytest.approx(phi23)
    assert ab["C3"]["value"] == pytest.approx(2.0) and ab["C3"]["unit"] == "µm"
    assert ab["B2"]["sigma"] == pytest.approx(math.hypot(25, 25) / 30)
    edge = edge_phase(SEMIANGLE, ENERGY)
    assert ab["B2"]["edge_rad"] == pytest.approx(c21 * edge["c21a"])


def test_the_response_fit_recovers_a_hidden_response():
    """Two baselines and each knob stepped both ways twice: every entry of the response within
    4 of its errors of the simulated corrector's, the errors honest (pulls of unit spread, not
    much less), and each knob's main aberration, axis turn and cross-talk described."""
    sim = _corrector(seed=1)
    resp = _measure_response(sim)
    truth = _true_response()
    pull = (resp.matrix - truth) / resp.sigma
    assert np.abs(pull).max() < 4.5
    assert 0.5 < pull.std() < 1.6
    assert resp.offset == pytest.approx([OFFSET[t] for t in TERMS], abs=5 * max(SIGMA.values()))
    effects = resp.as_dict()["knob_effects"]
    assert {k: effects[k]["moves"] for k in KNOBS} == {
        "C1": "C1", "A1x": "A1", "A1y": "A1", "B2x": "B2", "B2y": "B2", "A2x": "A2", "A2y": "A2"}
    assert effects["A1x"]["effects"]["A1"]["angle_deg"] == pytest.approx(34, abs=2)
    assert effects["A1y"]["effects"]["A1"]["angle_deg"] == pytest.approx(124, abs=2)
    assert effects["B2x"]["effects"]["B2"]["per_unit"] == pytest.approx(1.1, rel=0.05)
    assert effects["B2x"]["effects"]["A1"]["per_unit"] == pytest.approx(0.25, abs=0.03)
    again = Response.from_dict(json.loads(json.dumps(resp.as_dict())))
    assert again.knobs == resp.knobs and np.allclose(again.matrix, resp.matrix)
    assert again.policy == resp.policy


def test_the_response_needs_knobs_told_apart():
    sim = _corrector()
    base = (sim.measure(), {})
    sim.change({"A1x": 2.0, "A1y": 2.0})
    both = (sim.measure(), {"A1x": 2.0, "A1y": 2.0})
    with pytest.raises(ValueError, match="2 valid reports for 2 knobs"):
        fit_response([base, both], ["A1x", "A1y"])
    with pytest.raises(ValueError, match="tell the 2 knobs apart"):
        fit_response([base, both, both], ["A1x", "A1y"])
    bad = dict(sim.measure(), valid=False)
    with pytest.raises(ValueError, match="1 not valid"):
        fit_response([base, both, (bad, {"A1x": 2.0})], ["A1x", "A1y"])
    with pytest.raises(ValueError, match="stepped but not fitted"):
        fit_response([base, both, both], ["A1x"])


@pytest.mark.parametrize("case", ["measured", "mis-scaled", "not linear"])
def test_the_loop_converges(case):
    """From A1 6 nm, B2 30 nm and A2 60 nm (0.9 to 1.4 rad at the edge), knob changes at gain
    0.5 bring every aberration with a target within tolerance in at most 10 scans. It never
    steps a knob past its limit, never uses the C1 knob (C1 is free), and keeps C3 where it is.
    The response may be measured with noise, mis-scaled by 30% or apply to a corrector that is
    not linear."""
    policy = Policy(max_step={"B2x": 8.0, "B2y": 8.0})
    sim = _corrector(seed=2, curvature=0.05 if case == "not linear" else 0.0)
    resp = _measure_response(_corrector(seed=3), policy=policy)
    if case == "mis-scaled":
        resp.matrix = resp.matrix * 1.3
    c30 = sim.aberrations()[TERMS.index("c30")]
    scaled = False
    for scan in range(10):
        rec = recommend(sim.measure(), resp)
        if rec["action"] == "none":
            break
        assert "C1" not in rec["knobs"] and "C1" in rec["skipped"]
        assert abs(rec["knobs"]["B2x"]) <= 8.0 + 1e-9 and abs(rec["knobs"]["B2y"]) <= 8.0 + 1e-9
        scaled |= rec["scale"] < 1
        sim.change(rec["knobs"])
    assert rec["action"] == "none" and "within tolerance" in rec["reason"], (scan, rec)
    assert scaled                                                  # B2's first steps were limited
    edge = edge_phase(SEMIANGLE, ENERGY)
    true = dict(zip(TERMS, sim.aberrations()))
    for name in ("A1", "B2", "A2"):
        a, b = ABERRATIONS[name]
        assert math.hypot(true[a] * edge[a], true[b] * edge[b]) < 0.35, (name, true)
    assert abs(true["c30"] - c30) * edge["c30"] < 0.2


def test_the_recommendation_gates():
    """None from an invalid fit, nor within tolerance (max(tolerance, 2σ)); a knob whose effect
    is lost in its errors is not used; knobs whose effects cannot be told apart refuse."""
    sim = _corrector(seed=4)
    resp = _measure_response(_corrector(seed=5))
    report = sim.measure()
    assert recommend(dict(report, valid=False, reasons=["a reason"]), resp) == {
        "action": "none", "gain": 0.5, "reason": "the fit is not valid: a reason"}
    zero = make_report({**dict.fromkeys(TERMS, 0.0), "c10": -600.0, "c30": 5e4}, SIGMA,
                       semiangle=SEMIANGLE, energy=ENERGY)
    rec = recommend(zero, resp)
    assert rec["action"] == "none" and "within tolerance" in rec["reason"]
    noisy = make_report({**zero["terms"], "c12a": 4.0}, {**SIGMA, "c12a": 4.0},
                        semiangle=SEMIANGLE, energy=ENERGY)         # 0.45 rad, but 2σ is 0.9
    assert recommend(noisy, resp)["action"] == "none"
    weak = Response(**{**resp.__dict__, "sigma": resp.sigma.copy()})
    weak.sigma[:, KNOBS.index("A2y")] = 1e4
    rec = recommend(report, weak)
    assert "A2y" not in rec["knobs"] and "not measured above its error" in rec["skipped"]["A2y"]
    twin = Response(**{**resp.__dict__, "knobs": [*KNOBS, "A1x2"],
                       "matrix": np.column_stack([resp.matrix, resp.matrix[:, 1]]),
                       "sigma": np.column_stack([resp.sigma, resp.sigma[:, 1]])})
    rec = recommend(report, twin)
    assert rec["action"] == "none" and "cannot be told apart" in rec["reason"]


def test_without_a_response_the_aberration_changes():
    """gain × (target − value) in the corrector's units, each within its own limit; C3 targeted
    by the policy too."""
    report = _corrector(seed=6).measure()
    rec = recommend(report, policy=Policy(gain=0.5, max_step={"A2": 20.0},
                                          targets={"A1": 0, "B2": 0, "A2": 0, "C3": 1.0}))
    ab = report["aberrations"]
    assert rec["action"] == "change" and "scan's frame" in rec["reason"]
    assert rec["changes"]["A1"]["x"] == pytest.approx(-0.5 * ab["A1"]["x"])
    assert rec["changes"]["B2"]["y"] == pytest.approx(-0.5 * ab["B2"]["y"])
    a2 = rec["changes"]["A2"]
    assert math.hypot(a2["x"], a2["y"]) == pytest.approx(20.0)     # 30 nm, limited
    assert rec["changes"]["C3"]["value"] == pytest.approx(0.5 * (1.0 - ab["C3"]["value"]))
    with pytest.raises(ValueError, match="either a target or free"):
        Policy(targets={"C1": 0.0})
    with pytest.raises(ValueError, match="0 or"):
        Policy(targets={"A1": 3.0})
    with pytest.raises(ValueError, match="gain"):
        Policy(gain=0.0)


def test_reports_from_the_fits_and_from_calibrate():
    """The transfer fit's values with its stated errors; the shift fit's beside them; no
    transfer fit: not valid and why; calibrate's calibration.json read the same way."""
    transfer = {**OFFSET, "sigma": dict.fromkeys(TERMS, 0.5), "error": SIGMA, "valid": True,
                "reasons": [], "explained": 0.8, "solves": 40, "rotation_deg": 3.0,
                "flip_cols": True, "c10_quadratic": -580.0}
    shifts = {"c10": -582.0, "c12a": 44.0, "c12b": -41.0, "rotation": 3.1, "valid": True,
              "reasons": [], "sigma": {"c10": 2.0, "c12a": 1.0, "c12b": 1.0}}
    r = report_from_fits(shifts, transfer, semiangle=SEMIANGLE, energy=ENERGY, scan="scan001")
    assert r["valid"] and r["sigma"] == SIGMA and r["terms"]["c21a"] == 700.0
    assert r["shifts"]["C1"] == pytest.approx(-58.2) and r["transfer"]["explained"] == 0.8
    assert r["scan"] == "scan001"
    r = report_from_fits(dict(shifts, valid=False, reasons=["too near focus"]), None,
                         semiangle=SEMIANGLE, energy=ENERGY)
    assert not r["valid"] and "did not run: too near focus" in r["reasons"][0]
    assert recommend(r)["action"] == "none"
    cal = {"energy": ENERGY, "semiangle": SEMIANGLE, "shift_rms_px": 0.1,
           "geometry": {"c10": -582.0, "c12": 60.0, "phi12_deg": -20.0, "rotation_deg": 3.1},
           "sigma": {"c10": 2.0}, "verdict": {"valid": True, "reasons": []},
           "higher_orders": transfer, "recording": "x.dstream"}
    r = report_from_calibration(cal)
    assert r["valid"] and r["source"] == "calibrate" and r["terms"]["c30"] == 5e4
    assert math.hypot(*r["shifts"]["A1"]) == pytest.approx(6.0)
    r = report_from_calibration({**cal, "higher_orders": {}})
    assert not r["valid"] and r["aberrations"] == {}


def test_a_knob_without_its_aberration_in_its_name():
    """Knobs named k0…k6 are found from the response: of the effects measured above their
    errors, the most nm per unit (B2's knobs move more C1 and A1 than B2 in radians)."""
    sim = _corrector(seed=7)
    resp = _measure_response(sim)
    resp.knobs = [f"k{j}" for j in range(len(KNOBS))]
    effects = resp.as_dict()["knob_effects"]
    assert [effects[f"k{j}"]["moves"] for j in range(len(KNOBS))] == [k[:2] for k in KNOBS]


# ── the per-scan reports, from simulated scans ──────────────────────────────

#: a film with C21, C23 and C30 of 0.6 to 2.2 rad at a 20 mrad aperture's edge (as test_autotune)
HIGHER = {"C12": 20.0, "phi12": 0.5, "C21": 1500.0, "phi21": -0.7, "C23": 900.0, "phi23": 0.9,
          "C30": 2e5}
SCAN = (48, 48)


@pytest.fixture(scope="module")
def film():
    from live4d.parallax.tools.simulate_4dstem import SimParams, Simulation

    p = SimParams(scan=SCAN, detector=(96, 96), semiangle=20, angular_sampling=20 / (0.3 * 96),
                  scan_step=1.5, aberrations={"C10": -600.0, **HIGHER}, rotation_deg=-15.0,
                  detector_layout="rows,-cols", dose=2e4, film=0.1, n_particles=8, seed=11)
    s = Simulation(p, device="cpu")
    return p, s.grid, np.concatenate([f for _, f in s.batches(512)])


def _true_terms():
    out = {"c10": -600.0, "c30": HIGHER["C30"]}
    for name, n in (("12", 2), ("21", 1), ("23", 3)):
        z = cmath.rect(HIGHER[f"C{name}"], n * HIGHER[f"phi{name}"])
        out[f"c{name}a"], out[f"c{name}b"] = z.real, z.imag
    return out


def _close_to_truth(report, semiangle=20.0, rad=0.4):
    """C12, C21, C23 and C30 within `rad` at the aperture's edge, C10 within a quarter depth of
    field."""
    edge, true = edge_phase(semiangle, 200e3), _true_terms()
    terms = report["terms"]
    for name in ("A1", "B2", "A2", "C3"):
        keys = ABERRATIONS[name]
        off = math.hypot(*((terms[k] - true[k]) * edge[k] for k in keys))
        assert off < rad, (name, off, terms)
    assert abs(terms["c10"] - true["c10"]) < 0.0251 / 0.02 ** 2 / 4, terms["c10"]


def _runtime(tmp_path, p, g, **settings):
    from live4d.config import PipelineConfig
    from live4d.parallax.runtime import ParallaxRuntime

    execute = settings.pop("execute", dict(mode="service", seconds=0.0, max_scans=0))
    cfg = PipelineConfig(batch_size=64, scan=dict(width=SCAN[1], height=SCAN[0]), execute=execute,
                         parallax=dict(
        enabled=True, energy=float(p.energy), semiangle=float(p.semiangle),
        angular_sampling=float(p.angular_sampling), scan_sampling=float(g.scan_step),
        flip_cols=True, accumulate="latest", out_dir=str(tmp_path / "out"), defocus=-500.0,
        rotation=-12.0, corrector_reports=True, **settings))
    return ParallaxRuntime(cfg, device="cpu")


def _scan(runtime, frames, upto=None):
    runtime.start_series((96, 96), SCAN)
    upto = len(frames) if upto is None else upto
    for lo in range(0, upto, 64):
        runtime.sink.feed(frames[lo:min(lo + 64, upto)], np.arange(lo, min(lo + 64, upto)))
    runtime.finish_series()


def test_reports_per_scan_through_the_runtime(tmp_path, film, capsys):
    """Service mode, autotune off: each complete scan gets aberrations_scanNNN.json and a line
    of aberrations.jsonl. Live, the first scan's fit waits for the steps between scans (`idle`)
    and the last scan's (`max_scans`) is fitted at its end. The values are the simulation's,
    the recommendation knob changes from a response file, and the live fit is left alone."""
    p, g, frames = film
    resp = _measure_response(_corrector(seed=8))
    path = tmp_path / "response.json"
    path.write_text(json.dumps(resp.as_dict()))
    runtime = _runtime(tmp_path, p, g, corrector_response=str(path),
                       execute=dict(mode="service", seconds=0.0, max_scans=2))
    runtime.live = True                       # fit between scans (no CUDA here: off at close)
    out = tmp_path / "out"
    _scan(runtime, frames)
    tracker = runtime.acc.autotune
    assert tracker.mode == "off" and tracker.reports_pending == 1
    assert not (out / "aberrations_scan001.json").exists()
    for _ in range(2000):
        if not tracker.reports_pending:
            break
        runtime.idle(0.05)
    assert (out / "aberrations_scan001.json").exists()
    _scan(runtime, frames)                    # the last: fitted at its end
    assert tracker.reports_pending == 0 and (out / "aberrations_scan002.json").exists()
    runtime.live = False
    runtime.close()
    lines = (out / "aberrations.jsonl").read_text().splitlines()
    assert [json.loads(x)["scan"] for x in lines] == ["scan001", "scan002"]
    for tag in ("scan001", "scan002"):
        report = json.loads((out / f"aberrations_{tag}.json").read_text())
        assert report["valid"] and report["shifts"]["valid"], report["reasons"]
        _close_to_truth(report)
        assert report["latency_s"] >= 0 and report["busy_s"] > 0
        rec = report["recommendation"]
        assert rec["action"] == "change" and set(rec["knobs"]) <= set(KNOBS) - {"C1"}
    assert tracker.fits == 0 and tracker.result is None and not tracker.history
    text = capsys.readouterr().out
    assert "[corrector] scan001: C1" in text and "[corrector] scan002: change" in text
    assert "[autotune] 0 fits" not in text


def test_a_report_reads_its_scan_at_once(film):
    """`report` reads the store before it returns: the next scan (zeros here) overwriting it does
    not change the report, fitted later in steps of about their budget, in mode off. At most
    `REPORTS_PENDING` wait; another is reported not fitted at once, and closing reports the
    waiting ones, none lost unsaid."""
    from live4d.parallax.autotune import REPORTS_PENDING, AutotuneTracker
    from live4d.algorithms.parallax.engine import ParallaxAccumulator, preprocess_geometry
    from live4d.parallax.ingest.sink import ACC_LOCK

    p, g, frames = film
    geo = preprocess_geometry(
        p.detector, p.scan, (g.scan_step, g.scan_step), p.energy, p.semiangle,
        angular_sampling=(p.angular_sampling, p.angular_sampling),
        aberration_coefs={"C10": -500.0}, rotation_angle=math.radians(-12.0), flip_cols=True)
    acc = ParallaxAccumulator(geo, device="cpu", accumulate="latest", wrap_ids=True)
    tracker = AutotuneTracker(acc, mode="off", every_s=0.0, bootstrap=20)
    acc.process(frames, np.arange(len(frames)))
    done = []
    on_done = lambda tag, fit, note: done.append((tag, fit, note))   # noqa: E731
    with ACC_LOCK:
        tracker.report("scan001", on_done)
        assert tracker.reports_pending == 1 and not done
        acc.process(np.zeros_like(frames), np.arange(len(frames)) + len(frames))   # the next scan
        for _ in range(REPORTS_PENDING - 1):
            tracker.report("later", on_done)
        tracker.report("scan009", on_done)
        assert done[-1][0] == "scan009" and done[-1][1] is None and "still waiting" in done[-1][2]
        durations = []
        while tracker.reports_pending == REPORTS_PENDING:
            t0 = time.perf_counter()
            tracker.step(0.01)
            durations.append(time.perf_counter() - t0)
    tag, fit, note = done[-1]
    assert tag == "scan001" and fit is not None and note == ""
    assert len(durations) > 5 and np.median(durations) < 0.5
    report = report_from_fits(fit, fit["higher"], semiangle=20.0, energy=float(p.energy))
    assert report["valid"], report["reasons"]
    _close_to_truth(report)
    assert tracker.fits == 0 and tracker.last is None           # the live fit's own: untouched
    tracker.close()                                              # the zeros' report, waiting
    assert done[-1][0] == "later" and "closed first" in done[-1][2]
    acc.close()


def test_an_incomplete_scan_is_reported_not_fitted(tmp_path, film):
    p, g, frames = film
    runtime = _runtime(tmp_path, p, g)
    _scan(runtime, frames, upto=len(frames) // 2)
    runtime.close()
    report = json.loads((tmp_path / "out" / "aberrations_scan001.json").read_text())
    assert not report["valid"] and "INCOMPLETE" in report["reasons"][0]
    assert report["recommendation"]["action"] == "none"


def test_the_tool_measures_the_response_and_recommends(tmp_path, capsys):
    """`tools/corrector`: steps for 1.5 rad; the response from a STEPS file of reports (paths
    relative to it) with a limit; recommend with it (knob changes within the limit) and without
    (aberration changes); show a JSONL log."""
    import yaml

    from live4d.parallax.tools.corrector import main

    main(["steps", "--semiangle", "30", "--energy", "200e3"])
    text = capsys.readouterr().out
    assert "A1: 1.33 nm" in text and "B2: 22.2 nm" in text and "C3: 2.96 µm" in text
    sim = _corrector(seed=9)
    scans, log = [], tmp_path / "aberrations.jsonl"
    for n, (knob, offset) in enumerate([(None, 0)] + [(k, s) for k, s in STEPS.items()] +
                                       [(k, -s) for k, s in STEPS.items()]):
        if knob:
            sim.change({knob: offset})
        report = sim.measure(scan=f"scan{n:03d}")
        (tmp_path / f"aberrations_scan{n:03d}.json").write_text(json.dumps(report))
        with log.open("a") as f:
            f.write(json.dumps(report) + "\n")
        scans.append({"report": f"aberrations_scan{n:03d}.json",
                      "knobs": {knob: offset} if knob else {}})
        if knob:
            sim.change({knob: -offset})
    (tmp_path / "steps.yaml").write_text(yaml.safe_dump(scans))
    out = tmp_path / "response.json"
    main(["response", str(tmp_path / "steps.yaml"), "--out", str(out), "--max-step", "A2x=5",
          "A2y=5"])
    text = capsys.readouterr().out
    assert "Fitted 7 knobs from 15 valid reports" in text and "B2x:" in text
    assert json.loads(out.read_text())["policy"]["max_step"] == {"A2x": 5.0, "A2y": 5.0}
    main(["recommend", str(tmp_path / "aberrations_scan000.json"), "--response", str(out),
          "--json"])
    rec = json.loads(capsys.readouterr().out)
    assert rec["action"] == "change" and max(abs(rec["knobs"]["A2x"]), abs(rec["knobs"]["A2y"])) \
        == pytest.approx(5.0)
    main(["recommend", str(tmp_path / "aberrations_scan000.json"), "--gain", "1"])
    assert "correct A1 by" in capsys.readouterr().out
    main(["show", str(log)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 15 and lines[0].startswith("scan000: C1 -60.1 ± 0.1 nm, A1 6.15")
