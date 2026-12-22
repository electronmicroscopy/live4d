"""A probe corrector's view of the fitted aberrations: their values in its notation, its knobs'
measured response, and the knob changes that bring the aberrations to their targets. Numerical
only (numpy), without Holoscan or torch. Service mode's per-scan reports
(`live4d.parallax.corrector`) and the command-line tool (`live4d.parallax.tools.corrector`) use it.

**Notation.** The fits give the Cartesian terms `TERMS` in Å: C10, C12 (cos 2φ12, sin 2φ12), C21
(cos φ21, sin φ21), C23 (cos 3φ23, sin 3φ23) and C30. In a corrector's notation (Uhlemann and
Haider, as CEOS software uses it) C1 = C10, A1 = C12, B2 = C21/3, A2 = C23 and C3 = C30, in nm
(C3 in µm). A1, B2 and A2 are complex: x + iy are the Cartesian terms (a third of C21's for B2),
and their angles are those of the sliders (φ12, φ21, φ23), in the frame of the scan.

**Response.** The knobs' effects are measured, not assumed. Scans at a baseline, and with each
knob stepped by a known amount, give the aberrations a = a0 + R k: `fit_response` fits a0 and R
term by term by weighted least squares. R holds each knob's scale, the turn between its axes and
the scan's, and its cross-talk into the other aberrations.

**Recommendation** (`recommend`). Only from a valid fit, and only when an aberration with a target
lies further from it than max(`tolerance_rad`, 2σ) at the aperture's edge. The knob changes that
best reach the targets (least squares in radians at the edge), times `gain`, are scaled down
together until each is within its `max_step`. Aberrations without a target are held where they
are, except the free ones (C1 by default: the scans are defocused on purpose). Without a response
it gives the aberration changes themselves, in the scan's frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: the fits' Cartesian terms, Å (`live4d.algorithms.direct_ptycho.aberrations.TERMS`)
TERMS = ("c10", "c12a", "c12b", "c21a", "c21b", "c23a", "c23b", "c30")
#: a corrector's aberrations and the terms of each
ABERRATIONS = {"C1": ("c10",), "A1": ("c12a", "c12b"), "B2": ("c21a", "c21b"),
               "A2": ("c23a", "c23b"), "C3": ("c30",)}
UNITS = {"C1": "nm", "A1": "nm", "B2": "nm", "A2": "nm", "C3": "µm"}
#: the corrector's unit per Å of each term: nm (B2 = C21/3), C3 µm
SCALE = {"c10": 0.1, "c12a": 0.1, "c12b": 0.1, "c21a": 0.1 / 3, "c21b": 0.1 / 3,
         "c23a": 0.1, "c23b": 0.1, "c30": 1e-4}
#: the fold of each complex aberration: its angle is the complex argument over it
FOLD = {"A1": 2, "B2": 1, "A2": 3}
#: the order in the aperture angle of each term's phase
ORDER = {"c10": 2, "c12a": 2, "c12b": 2, "c21a": 3, "c21b": 3, "c23a": 3, "c23b": 3, "c30": 4}
#: a knob's largest effect must exceed this many of its standard errors to be used
KNOB_Z = 3.0
#: above this condition number (knob columns normalized) the knobs cannot be told apart
COND_MAX = 1e3


def wavelength(energy: float) -> float:
    """The relativistic electron wavelength (Å) at `energy` (eV)."""
    m, e, c, h = 9.1093837e-31, 1.60217663e-19, 299792458.0, 6.62607015e-34
    return h / math.sqrt(2 * m * e * energy * (1 + e * energy / (2 * m * c * c))) * 1e10


def edge_phase(semiangle: float, energy: float) -> dict:
    """The phase (rad) at the aperture's edge per Å of each term: (2π/λ)·αⁿ/n."""
    a, k = semiangle * 1e-3, 2 * math.pi / wavelength(energy)
    return {t: k * a ** ORDER[t] / ORDER[t] for t in TERMS}


def _vector(d: dict, keys=TERMS) -> np.ndarray:
    return np.array([float(d.get(k, 0.0)) for k in keys])


# ── reports ──────────────────────────────────────────────────────────────────

def notation(terms: dict, sigma: dict, semiangle: float, energy: float) -> dict:
    """The terms (Å) ± `sigma` in the corrector's notation: per aberration its value (complex
    ones: x, y, magnitude and angle), standard errors, unit and phase at the aperture's edge."""
    edge = edge_phase(semiangle, energy)
    out = {}
    for name, keys in ABERRATIONS.items():
        rad = math.hypot(*(float(terms[k]) * edge[k] for k in keys))
        if len(keys) == 1:
            k = keys[0]
            out[name] = {"value": float(terms[k]) * SCALE[k], "sigma": float(sigma[k]) * SCALE[k],
                         "unit": UNITS[name], "edge_rad": rad}
            continue
        x, y = (float(terms[k]) * SCALE[k] for k in keys)
        sx, sy = (float(sigma[k]) * SCALE[k] for k in keys)
        out[name] = {"x": x, "y": y, "magnitude": math.hypot(x, y),
                     "angle_deg": math.degrees(math.atan2(y, x)) / FOLD[name],
                     "sigma_x": sx, "sigma_y": sy, "sigma": math.hypot(sx, sy),
                     "unit": UNITS[name], "edge_rad": rad}
    return out


def make_report(terms: dict, sigma: dict, *, semiangle: float, energy: float, valid: bool = True,
                reasons=(), **extra) -> dict:
    """A report of the aberrations `terms` (Å, `TERMS`) ± `sigma`: in the corrector's notation
    (`notation`), as the terms, and with the fit's verdict. `extra` is kept as it is."""
    terms = {k: float(terms[k]) for k in TERMS}
    sigma = {k: float(sigma[k]) for k in TERMS}
    return {"valid": bool(valid), "reasons": list(reasons),
            "aberrations": notation(terms, sigma, semiangle, energy),
            "terms": terms, "sigma": sigma, "semiangle": float(semiangle),
            "energy": float(energy), **extra}


def report_from_fits(shifts: dict | None, transfer: dict | None, *, semiangle: float,
                     energy: float, **extra) -> dict:
    """A report from the shift fit (`shifts`: c10, c12a, c12b, rotation, their `sigma`, `valid`,
    `reasons`, as autotune and the calibration give them) and the transfer fit (`transfer`:
    `aberration_summary` with `c10_quadratic`; None when it did not run). The aberrations are the
    transfer fit's, with its stated errors; the report is valid when it is. The shift fit's
    quadratic values are kept beside them (`shifts`)."""
    if shifts is not None:
        sig = shifts.get("sigma", {})
        extra["shifts"] = {
            "valid": bool(shifts.get("valid")), "reasons": list(shifts.get("reasons", [])),
            "C1": float(shifts["c10"]) * 0.1, "A1": [float(shifts["c12a"]) * 0.1,
                                                     float(shifts["c12b"]) * 0.1],
            "sigma": {"C1": float(sig.get("c10", 0.0)) * 0.1,
                      "A1": [float(sig.get("c12a", 0.0)) * 0.1, float(sig.get("c12b", 0.0)) * 0.1]},
            "rotation_deg": float(shifts.get("rotation", shifts.get("rotation_deg", 0.0))),
            **({"rms_px": float(shifts["rms_px"])} if "rms_px" in shifts else {})}
    if transfer is None:
        reason = "the transfer fit did not run" + (
            ": " + "; ".join(shifts["reasons"]) if shifts is not None and shifts.get("reasons")
            else "")
        return {"valid": False, "reasons": [reason], "aberrations": {}, "terms": {},
                "sigma": {}, "semiangle": float(semiangle), "energy": float(energy), **extra}
    extra["transfer"] = {
        k: transfer[k] for k in ("explained", "solves", "rotation_deg", "flip_cols",
                                 "c10_quadratic", "undetermined", "wall_s", "depth",
                                 "absorption") if k in transfer}
    return make_report(transfer, transfer.get("error", transfer["sigma"]), semiangle=semiangle,
                       energy=energy, valid=bool(transfer["valid"]),
                       reasons=transfer.get("reasons", []), **extra)


def report_from_calibration(cal: dict) -> dict:
    """A report from `tools/calibrate`'s calibration.json (its transfer fit, `higher_orders`)."""
    g, sig = cal["geometry"], cal.get("sigma", {})
    c12, phi = float(g["c12"]), math.radians(float(g["phi12_deg"]))
    shifts = {"c10": g["c10"], "c12a": c12 * math.cos(2 * phi), "c12b": c12 * math.sin(2 * phi),
              "rotation": g["rotation_deg"], "sigma": sig, "rms_px": cal.get("shift_rms_px", 0.0),
              "valid": cal.get("verdict", {}).get("valid", False),
              "reasons": cal.get("verdict", {}).get("reasons", [])}
    return report_from_fits(shifts, cal.get("higher_orders") or None,
                            semiangle=float(cal["semiangle"]), energy=float(cal["energy"]),
                            source="calibrate", recording=cal.get("recording", ""))


def describe_report(report: dict) -> str:
    """One line: each aberration ± its error, and the verdict."""
    ab = report.get("aberrations") or {}
    if not ab:
        return "not measured: " + "; ".join(report.get("reasons", []))
    parts = []
    for name, v in ab.items():
        if "value" in v:
            parts.append(f"{name} {v['value']:.3g} ± {v['sigma']:.2g} {v['unit']}")
        else:
            parts.append(f"{name} {v['magnitude']:.3g} ± {v['sigma']:.2g} {v['unit']} at "
                         f"{v['angle_deg']:.0f}°")
    verdict = "valid" if report["valid"] else "not valid: " + "; ".join(report["reasons"])
    return ", ".join(parts) + f" ({verdict})"


# ── the response ─────────────────────────────────────────────────────────────

@dataclass
class Policy:
    """How a recommendation is made. `targets`: aberration → its target in the corrector's units
    (C1 nm, C3 µm; A1, B2, A2 nm: 0 or [x, y]); `free`: aberrations neither driven nor held;
    the others are held where they are. `max_step`: knob → its largest change (knob units), or,
    without a response, aberration → its largest change (its units)."""
    gain: float = 0.5
    tolerance_rad: float = 0.2
    max_step: dict = field(default_factory=dict)
    targets: dict = field(default_factory=lambda: {"A1": 0.0, "B2": 0.0, "A2": 0.0})
    free: tuple = ("C1",)

    def __post_init__(self):
        self.free = tuple(self.free)
        if not 0 < float(self.gain) <= 1:
            raise ValueError("the gain must be in (0, 1]")
        if not float(self.tolerance_rad) >= 0:
            raise ValueError("the tolerance must be a nonnegative number of radians")
        unknown = (set(self.targets) | set(self.free)) - set(ABERRATIONS)
        if unknown:
            raise ValueError(f"unknown aberrations {', '.join(sorted(unknown))}: some of "
                             f"{', '.join(ABERRATIONS)}")
        both = set(self.targets) & set(self.free)
        if both:
            raise ValueError(f"{', '.join(sorted(both))}: either a target or free, not both")
        for name, value in self.targets.items():
            n = len(ABERRATIONS[name])
            vec = np.atleast_1d(np.asarray(value, dtype=float))
            if not (vec.size == n or (vec.size == 1 and float(vec[0]) == 0.0)) or \
                    not np.isfinite(vec).all():
                raise ValueError(f"the target of {name}: " + ("a number" if n == 1 else
                                                                 "0 or [x, y]"))
        for knob, step in self.max_step.items():
            if not float(step) > 0:
                raise ValueError(f"the largest step of {knob} must be positive")

    def target_terms(self, name: str) -> np.ndarray:
        """The target of aberration `name` as its terms, Å."""
        keys = ABERRATIONS[name]
        vec = np.atleast_1d(np.asarray(self.targets[name], dtype=float))
        if vec.size == 1 and len(keys) > 1:
            vec = np.zeros(len(keys))
        return vec / np.array([SCALE[k] for k in keys])

    def as_dict(self) -> dict:
        return {"gain": float(self.gain), "tolerance_rad": float(self.tolerance_rad),
                "max_step": {k: float(v) for k, v in self.max_step.items()},
                "targets": {k: (np.asarray(v, dtype=float).tolist()) for k, v in
                            self.targets.items()},
                "free": list(self.free)}


@dataclass
class Response:
    """The aberrations against the knobs: terms = `offset` + `matrix` @ knobs (Å, knob units),
    with standard errors and each term's reduced χ²."""
    knobs: list
    matrix: np.ndarray          # (8, n) Å per knob unit
    sigma: np.ndarray           # (8, n)
    offset: np.ndarray          # (8,) Å at the knobs' zero
    offset_sigma: np.ndarray    # (8,)
    chi2: np.ndarray            # (8,) reduced χ² of each term's fit (nan without freedom)
    reports: int
    semiangle: float
    energy: float
    policy: Policy = field(default_factory=Policy)

    def as_dict(self) -> dict:
        return {"terms": list(TERMS), "knobs": list(self.knobs),
                "matrix": self.matrix.tolist(), "sigma": self.sigma.tolist(),
                "offset": self.offset.tolist(), "offset_sigma": self.offset_sigma.tolist(),
                "chi2": [None if not math.isfinite(c) else float(c) for c in self.chi2],
                "reports": int(self.reports), "semiangle": float(self.semiangle),
                "energy": float(self.energy), "policy": self.policy.as_dict(),
                "knob_effects": describe_response(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "Response":
        if list(d.get("terms", TERMS)) != list(TERMS):
            raise ValueError("the response's terms are not live4d's")
        n = len(d["knobs"])
        arrays = {k: np.asarray(d[k], dtype=float) for k in ("matrix", "sigma")}
        if any(a.shape != (len(TERMS), n) for a in arrays.values()):
            raise ValueError(f"the response's matrix must be {len(TERMS)} terms by {n} knobs")
        return cls(knobs=list(d["knobs"]), offset=np.asarray(d["offset"], dtype=float),
                   offset_sigma=np.asarray(d.get("offset_sigma", np.zeros(len(TERMS))),
                                           dtype=float),
                   chi2=np.array([np.nan if c is None else c for c in
                                  d.get("chi2", [None] * len(TERMS))], dtype=float),
                   reports=int(d.get("reports", 0)), semiangle=float(d["semiangle"]),
                   energy=float(d["energy"]), policy=Policy(**d.get("policy", {})), **arrays)


def fit_response(samples, knobs=None, *, semiangle: float | None = None,
                 energy: float | None = None, policy: Policy | None = None) -> Response:
    """The response from `samples`: (report, {knob: offset from the baseline}) pairs, a knob left
    out at 0. Each term is fitted on its own, a0 + Σ R·k weighted by 1/σ²; the errors are scaled
    up by the reduced χ² where it exceeds 1. Invalid reports are left out. It needs a baseline and
    knob settings that tell the knobs apart: at least one scan per knob, stepped on its own."""
    samples = list(samples)
    good = [(r, k) for r, k in samples if r.get("valid") and r.get("terms")]
    if knobs is None:
        knobs = sorted({name for _, k in good for name in k})
    knobs = list(knobs)
    if not knobs:
        raise ValueError("no knob was stepped")
    n, m = len(knobs), len(good)
    if m < n + 1:
        raise ValueError(f"{m} valid reports for {n} knobs: a baseline and at least one scan per "
                         f"knob are needed ({len(samples) - m} not valid)")
    extra = {name for _, k in good for name in k} - set(knobs)
    if extra:
        raise ValueError(f"knobs stepped but not fitted: {', '.join(sorted(extra))}")
    x = np.array([[1.0] + [float(k.get(name, 0.0)) for name in knobs] for _, k in good])
    rank = np.linalg.matrix_rank(x)
    if rank < n + 1:
        raise ValueError(f"the knob settings do not tell the {n} knobs apart (rank {rank - 1}): "
                         f"step each on its own from the baseline")
    y = np.array([_vector(r["terms"]) for r, _ in good])                 # (m, 8)
    s = np.array([_vector(r["sigma"]) for r, _ in good])
    s = np.maximum(s, 1e-6 * np.maximum(np.abs(y).max(axis=0), 1.0))  # no zero errors
    beta = np.zeros((len(TERMS), n + 1))
    err = np.zeros_like(beta)
    chi2 = np.full(len(TERMS), np.nan)
    dof = m - (n + 1)
    for i in range(len(TERMS)):
        w = 1.0 / s[:, i]
        xw, yw = x * w[:, None], y[:, i] * w
        b, *_ = np.linalg.lstsq(xw, yw, rcond=None)
        cov = np.linalg.inv(xw.T @ xw)
        if dof > 0:
            chi2[i] = float(((xw @ b - yw) ** 2).sum() / dof)
            cov = cov * max(1.0, chi2[i])
        beta[i], err[i] = b, np.sqrt(np.diag(cov))
    first = good[0][0]
    return Response(knobs=knobs, matrix=beta[:, 1:], sigma=err[:, 1:], offset=beta[:, 0],
                    offset_sigma=err[:, 0], chi2=chi2, reports=m,
                    semiangle=float(semiangle if semiangle is not None else first["semiangle"]),
                    energy=float(energy if energy is not None else first["energy"]),
                    policy=policy or Policy())


def _knob_effects(response: Response, j: int) -> dict:
    """Knob j's effect per unit on each aberration: in its units, rad at the edge, and z (the
    effect over its standard error)."""
    edge = edge_phase(response.semiangle, response.energy)
    out = {}
    for name, keys in ABERRATIONS.items():
        idx = [TERMS.index(k) for k in keys]
        r, e = response.matrix[idx, j], response.sigma[idx, j]
        rad = math.hypot(*(float(v) * edge[k] for v, k in zip(r, keys)))
        z = float(np.hypot.reduce(r) / max(float(np.hypot.reduce(e)), 1e-30))
        if len(keys) == 1:
            out[name] = {"per_unit": float(r[0]) * SCALE[keys[0]], "rad": rad, "z": z}
        else:
            x, y = (float(v) * SCALE[k] for v, k in zip(r, keys))
            out[name] = {"per_unit": math.hypot(x, y), "x": x, "y": y,
                         "angle_deg": math.degrees(math.atan2(y, x)), "rad": rad, "z": z}
    return out


def knob_aberration(knob: str, effects: dict) -> str:
    """The aberration a knob is for: the one its name starts with (C1, A1x, B2y, "A2 y", c3 …),
    else, of those it moves significantly (z ≥ `KNOB_Z`), the one it moves the most nm per unit
    (C3's µm counted as nm); the largest z if none is. Not radians at the edge: there a coma
    knob's small parasitic A1 and C1 outweigh its own B2, a low order being steeper there."""
    name = knob.strip().upper()[:2]
    if name in ABERRATIONS:
        return name
    significant = [a for a in effects if effects[a]["z"] >= KNOB_Z]
    if not significant:
        return max(effects, key=lambda a: effects[a]["z"])
    return max(significant,
               key=lambda a: effects[a]["per_unit"] * (1e3 if UNITS[a] == "µm" else 1.0))


def describe_response(response: Response) -> dict:
    """Per knob: the aberration it is for (`knob_aberration`), whether its effect on it is
    measured (z ≥ `KNOB_Z`), and its effect per unit on every aberration (complex: the effect's
    magnitude and argument, i.e. the knob's axis in the scan's frame; the others are its
    cross-talk), in their units and radians at the edge."""
    out = {}
    for j, knob in enumerate(response.knobs):
        eff = _knob_effects(response, j)
        main = knob_aberration(knob, eff)
        out[knob] = {"moves": main, "measured": eff[main]["z"] >= KNOB_Z, "effects": eff}
    return out


def condition(matrix: np.ndarray) -> float:
    """The condition number of `matrix` with its columns scaled to unit length (independent of
    the knobs' units)."""
    norms = np.linalg.norm(matrix, axis=0)
    if matrix.size == 0 or not (norms > 0).all():
        return math.inf
    sv = np.linalg.svd(matrix / norms, compute_uv=False)
    return float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf


# ── recommendations ──────────────────────────────────────────────────────────

def deviations(report: dict, policy: Policy) -> dict:
    """Per aberration with a target: its distance from it and the limit past which it is
    corrected (max(tolerance, 2σ)), rad at the aperture's edge."""
    edge = edge_phase(report["semiangle"], report["energy"])
    terms, sigma = report["terms"], report["sigma"]
    out = {}
    for name in policy.targets:
        keys = ABERRATIONS[name]
        e = np.array([edge[k] for k in keys])
        a = np.array([terms[k] for k in keys])
        s = np.array([sigma[k] for k in keys])
        rad = float(np.hypot.reduce((policy.target_terms(name) - a) * e))
        limit = max(float(policy.tolerance_rad), 2 * float(np.hypot.reduce(s * e)))
        out[name] = {"rad": rad, "limit_rad": limit, "out": rad > limit}
    return out


def recommend(report: dict, response: Response | None = None,
              policy: Policy | None = None) -> dict:
    """What to change after this `report`: `action` "none" (with its `reason`) or "change", with
    `knobs` (knob → change in its units, with a response) or `changes` (aberration → change in its
    units, in the scan's frame, without one), and the aberrations' `deviation` from their targets.
    With a response also the `predicted` deviations after the change and the change in every
    aberration, held and free ones too (cross-talk)."""
    policy = policy or (response.policy if response is not None else Policy())
    out = {"action": "none", "gain": float(policy.gain)}
    if not report.get("valid") or not report.get("terms"):
        out["reason"] = "the fit is not valid: " + "; ".join(report.get("reasons", []))
        return out
    dev = deviations(report, policy)
    out["deviation"] = dev
    driven = [name for name, d in dev.items() if d["out"]]
    if not driven:
        out["reason"] = (f"within tolerance (max({policy.tolerance_rad:g} rad, 2σ) at the "
                         f"aperture's edge)")
        return out
    terms = _vector(report["terms"])
    want = np.zeros(len(TERMS))                 # the change of each term wanted, Å
    for name in driven:
        idx = [TERMS.index(k) for k in ABERRATIONS[name]]
        want[idx] = policy.target_terms(name) - terms[idx]
    if response is None:
        return _aberration_changes(out, want, driven, policy)
    return _knob_changes(out, report, response, want, driven, policy)


def _aberration_changes(out: dict, want: np.ndarray, driven: list, policy: Policy) -> dict:
    """Without a response: `gain` × the change wanted, per aberration, each within its
    `max_step` (its units)."""
    changes = {}
    for name in driven:
        keys = ABERRATIONS[name]
        v = np.array([want[TERMS.index(k)] * SCALE[k] for k in keys]) * policy.gain
        limit = policy.max_step.get(name)
        size = float(np.hypot.reduce(v))
        if limit is not None and size > float(limit):
            v = v * float(limit) / size
        changes[name] = ({"value": float(v[0])} if len(keys) == 1 else
                         {"x": float(v[0]), "y": float(v[1])})
        changes[name]["unit"] = UNITS[name]
    out.update(action="change", changes=changes,
               reason=f"{', '.join(driven)} out of tolerance; the changes are in the scan's "
                      f"frame: measure the corrector's response for knob changes")
    return out


def _knob_changes(out: dict, report: dict, response: Response, want: np.ndarray, driven: list,
                  policy: Policy) -> dict:
    """With a response: the knob changes whose predicted effect best matches the change wanted
    over the aberrations driven and held (rad at the edge), from the knobs that mainly move one of
    those and are measured; `gain` times that, scaled down together to every `max_step`."""
    edge = edge_phase(report["semiangle"], report["energy"])
    rows = [i for i, t in enumerate(TERMS)
            if not any(t in ABERRATIONS[f] for f in policy.free)]
    effects = describe_response(response)
    use, skipped = [], {}
    for j, knob in enumerate(response.knobs):
        e = effects[knob]
        if e["moves"] in policy.free:
            skipped[knob] = f"it mainly moves {e['moves']}, which is free"
        elif not e["measured"]:
            skipped[knob] = (f"its effect on {e['moves']} is not measured above its error "
                             f"(z {e['effects'][e['moves']]['z']:.1f}): step it further")
        else:
            use.append(j)
    if not use:
        out["reason"] = "no knob of the response moves the aberrations driven"
        out["skipped"] = skipped
        return out
    e = np.array([edge[TERMS[i]] for i in rows])
    a = response.matrix[np.ix_(rows, use)] * e[:, None]            # rad per knob unit
    b = want[rows] * e
    cond = condition(a)
    out["condition"] = cond
    if skipped:
        out["skipped"] = skipped
    if cond > COND_MAX:
        out["reason"] = (f"the knobs' effects cannot be told apart over the aberrations driven "
                         f"and held (condition number {cond:.3g}): measure the response again")
        return out
    norms = np.linalg.norm(a, axis=0)
    y, *_ = np.linalg.lstsq(a / norms, b, rcond=None)
    step = y / norms * policy.gain
    limits = [policy.max_step.get(response.knobs[j]) for j in use]
    ratio = [abs(float(s)) / float(lim) for s, lim in zip(step, limits) if lim is not None]
    scale = 1.0 / max(ratio) if ratio and max(ratio) > 1 else 1.0
    step = step * scale
    knobs = {response.knobs[j]: float(s) for j, s in zip(use, step)}
    delta = response.matrix[:, use] @ step                            # Å, every term
    after = {**report, "terms": dict(zip(TERMS, (_vector(report["terms"]) + delta).tolist()))}
    pred = deviations(after, policy)
    change = notation(dict(zip(TERMS, delta)), dict.fromkeys(TERMS, 0.0), report["semiangle"],
                      report["energy"])
    out.update(action="change", knobs=knobs, scale=scale,
               predicted={name: pred[name]["rad"] for name in pred},
               predicted_change={name: {k: v for k, v in c.items()
                                        if k in ("value", "x", "y", "unit", "edge_rad")}
                                 for name, c in change.items()},
               reason=f"{', '.join(driven)} out of tolerance"
                      + (f"; scaled by {scale:.2f} to the largest steps" if scale < 1 else ""))
    return out


def describe_recommendation(rec: dict) -> str:
    """One line."""
    if rec["action"] == "none":
        return "no change: " + rec["reason"]
    if "knobs" in rec:
        return ("change " + ", ".join(f"{k} by {v:+.3g}" for k, v in rec["knobs"].items())
                + f" ({rec['reason']})")
    parts = []
    for name, c in rec["changes"].items():
        parts.append(f"{name} by {c['value']:+.3g} {c['unit']}" if "value" in c else
                     f"{name} by ({c['x']:+.3g}, {c['y']:+.3g}) {c['unit']}")
    return "correct " + ", ".join(parts) + f" ({rec['reason']})"


# ── a simulated corrector, for tests ─────────────────────────────────────────

class SimulatedCorrector:
    """A corrector whose response the fit does not see: knob values → aberrations
    `offset` + `matrix` @ knobs (Å), measured with Gaussian noise of `sigma` (Å per term, or a
    dict) and reported as `make_report` reports. `curvature` adds a quadratic term per knob
    (Å per unit², along its own column) to test a loop against a response that is not linear."""

    def __init__(self, knobs, matrix, offset, *, sigma=1.0, semiangle: float = 30.0,
                 energy: float = 200e3, curvature: float = 0.0, seed: int = 0):
        self.knobs = list(knobs)
        self.matrix = np.asarray(matrix, dtype=float)
        self.offset = np.asarray(offset, dtype=float)
        self.sigma = (_vector(sigma) if isinstance(sigma, dict) else
                      np.full(len(TERMS), float(sigma)))
        self.semiangle, self.energy = float(semiangle), float(energy)
        self.curvature = float(curvature)
        self.values = np.zeros(len(self.knobs))
        self.rng = np.random.default_rng(seed)

    def change(self, changes: dict) -> None:
        for knob, v in changes.items():
            self.values[self.knobs.index(knob)] += float(v)

    def aberrations(self) -> np.ndarray:
        """The true terms, Å."""
        k = self.values
        bend = self.curvature * (self.matrix / np.maximum(np.linalg.norm(self.matrix, axis=0),
                                                          1e-30)) @ (k * np.abs(k))
        return self.offset + self.matrix @ k + bend

    def measure(self, **extra) -> dict:
        terms = self.aberrations() + self.rng.normal(size=len(TERMS)) * self.sigma
        return make_report(dict(zip(TERMS, terms)), dict(zip(TERMS, self.sigma)),
                           semiangle=self.semiangle, energy=self.energy, **extra)
