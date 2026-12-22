"""Tests for `tools/calibrate_parallax.py`: the geometry measured from a simulated scan is the one
it was simulated with, for every detector layout, and its `run.py` flags rebuild the simulator's
own reconstruction geometry. That simulation is quadratic (C10, C12), so the transfer fit must
find no higher orders; others have C21, C23 and C30 too, which it must find or call not valid.

The simulations repeat with the scan, so the noiseless ones are fitted without the taper real scans
need (`untapered`): on fields this small it would bias the fit by 0.2 rad at the aperture's edge,
ten times these tests' bounds. The test with shot noise keeps it, on an object with an amorphous
film, whose high frequencies hold C21, C23 and C30 as carbon's do."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


from live4d.parallax.algorithm import ParallaxAlgorithm  # noqa: E402
from live4d.algorithms.direct_ptycho.aberrations import _edge_phase  # noqa: E402
from live4d.algorithms.parallax.config import config_from_args  # noqa: E402
from live4d.algorithms.parallax.engine import (  # noqa: E402
    _electron_wavelength,
    preprocess_geometry,
)
from live4d.algorithms.parallax.orientation import (  # noqa: E402
    DETECTOR_LAYOUTS,
    layout_frames,
)
from live4d.parallax.tools.calibrate_parallax import (  # noqa: E402
    _wrap_deg,
    array_batches,
    calibrate,
    fit_disk,
    shift_matrix,
)
from live4d.parallax.tools.simulate_4dstem import SimParams, Simulation, reconstruct_flags  # noqa: E402

C10, C12, PHI12, ROT = -1000.0, 120.0, 25.0, -15.0


@pytest.fixture
def untapered(monkeypatch):
    """The transfer fit without the taper: the simulated scan repeats."""
    from live4d.algorithms.direct_ptycho import aberrations

    monkeypatch.setattr(aberrations, "TAPER", 0.0)


@pytest.fixture(scope="module")
def sim():
    """A noiseless canonical scan; every layout is a re-lay of the same frames."""
    p = SimParams(scan=(48, 48), detector=(64, 64), semiangle=10, angular_sampling=0.5,
                  scan_step=2.0, aberrations={"C10": C10, "C12": C12, "phi12": np.deg2rad(PHI12)},
                  rotation_deg=ROT, dose=0, n_particles=8, seed=11)
    s = Simulation(p, device="cpu")
    return p, s.grid, np.concatenate([f for _, f in s.batches(512)])


def _calibrate(p, g, frames, **kw):
    kw.setdefault("loss", False)
    kw.setdefault("refine", False)
    kw.setdefault("bootstrap", 20)
    return calibrate(array_batches(frames), p.scan, p.energy, p.semiangle, p.angular_sampling,
                     g.scan_step, log=lambda *a: None, **kw)


def _edge_errors(cal, p, rotation):
    """|fitted − simulated| of the transfer fit's aberrations as the phase (rad) each is worth at
    the edge of the aperture, and of the rotation as the phase it turns C10 by there."""
    ab, h = p.aberrations.get, cal.higher_orders
    k, a = 2 * np.pi / _electron_wavelength(p.energy), p.semiangle * 1e-3
    true = {"c10": ab("C10", 0.0), "c30": ab("C30", 0.0)}
    for name, n in (("12", 2), ("21", 1), ("23", 3)):
        z = ab(f"C{name}", 0.0) * np.exp(1j * n * ab(f"phi{name}", 0.0))
        true.update({f"c{name}a": z.real, f"c{name}b": z.imag})
    order = {"c10": 2, "c12a": 2, "c12b": 2, "c30": 4}
    out = {t: abs(h[t] - v) * k * a ** order.get(t, 3) / order.get(t, 3) for t, v in true.items()}
    turn = np.deg2rad(_wrap_deg(h["rotation_deg"] - rotation))
    return {**out, "rotation": abs(turn * true["c10"]) * k * a**2 / 2}


@pytest.mark.parametrize("layout", list(DETECTOR_LAYOUTS))
def test_recovers_every_layout(sim, layout, untapered):
    p, g, frames = sim
    rot_add, flip = DETECTOR_LAYOUTS[layout]
    true_rot = _wrap_deg(ROT + np.rad2deg(rot_add))
    cal = _calibrate(p, g, np.ascontiguousarray(layout_frames(frames, layout)),
                     rotation_prior=true_rot)
    g = cal.geometry
    assert g["flip_cols"] == flip
    assert abs(_wrap_deg(g["rotation_deg"] - true_rot)) < 0.2
    assert g["c10"] == pytest.approx(C10, rel=0.01)
    assert g["c12"] == pytest.approx(C12, abs=3)
    assert abs(_wrap_deg(2 * (g["phi12_deg"] - PHI12)) / 2) < 2
    assert cal.shift_rms_px < 0.05 and cal.outliers == 0
    # the transfer fit agrees and finds no higher orders: errors in rad at the aperture's edge
    assert cal.higher_orders["valid"], cal.higher_orders["reasons"]
    assert max(_edge_errors(cal, p, true_rot).values()) < 0.02


_HIGHER = {"C12": 20.0, "phi12": 0.5, "C21": 1500.0, "phi21": -0.7, "C23": 900.0, "phi23": 0.9,
           "C30": 2e5}


def _higher_sim(det, layout, c10=-600.0, dose=0.0, film=0.0):
    p = SimParams(scan=(48, 48), detector=(det, det), semiangle=20,
                  angular_sampling=20 / (0.3 * det), scan_step=1.5,
                  aberrations={"C10": c10, **_HIGHER}, rotation_deg=ROT, detector_layout=layout,
                  dose=dose, n_particles=8, film=film, seed=11)
    s = Simulation(p, device="cpu")
    cal = _calibrate(p, s.grid, np.concatenate([f for _, f in s.batches(512)]),
                     rotation_prior=_wrap_deg(ROT + np.rad2deg(DETECTOR_LAYOUTS[layout][0])))
    return p, cal, _wrap_deg(ROT + np.rad2deg(DETECTOR_LAYOUTS[layout][0]))


@pytest.mark.parametrize("det, layout", [(96, "rows,cols"), (96, "cols,-rows"),
                                         (192, "rows,-cols"), (192, "cols,rows")])
def test_recovers_the_higher_orders(det, layout, untapered):
    """C21, C23 and C30 worth 0.8 to 2.5 rad at the edge of the aperture, on both frame sizes and
    four detector layouts, from a scan where the shifts give C10 + b·C30 alone."""
    from live4d.algorithms.parallax.calibration import quadratic_projection

    p, cal, rotation = _higher_sim(det, layout)
    h = cal.higher_orders
    assert h["valid"], h["reasons"]
    errors = _edge_errors(cal, p, rotation)
    assert max(errors.values()) < 0.1, errors
    assert h["c21"] == pytest.approx(1500, rel=0.05) and h["c23"] == pytest.approx(900, rel=0.05)
    assert _wrap_deg(h["phi21_deg"] - np.rad2deg(-0.7)) == pytest.approx(0, abs=3)
    b = quadratic_projection(cal._kappa)
    assert h["c10_quadratic"] == pytest.approx(h["c10"] + b * h["c30"])
    assert cal.geometry["c10"] == pytest.approx(h["c10_quadratic"], rel=0.03)
    assert cal.verdict["valid"], cal.verdict["reasons"]
    settings, flags = cal.settings(), cal.flags()          # written for direct ptychography
    assert settings["c21"] == pytest.approx(h["c21"], abs=0.1) and settings["c30"] == pytest.approx(
        h["c30"], abs=10) and settings["phi23"] == pytest.approx(h["phi23_deg"], abs=0.01)
    assert settings["defocus"] == pytest.approx(cal.c10, abs=0.1)    # the quadratic fit
    assert f"--c21={h['c21']:.0f}" in flags and any(f.startswith("--c30=") for f in flags)
    from live4d.parallax.settings import validate
    validate(settings)


def test_shifts_the_transfer_contradicts_are_not_valid():
    """A shift geometry at another handedness, rotation or C10 than a valid transfer fit's is not
    valid; one a transfer fit that is not valid disagrees with is judged by the shifts alone, and
    so is a C10 apart by less than three of their errors or a quarter of it."""
    from types import SimpleNamespace

    from live4d.algorithms.parallax.calibration import contradiction

    def cal(c10, rotation, valid=True, quadratic=-350.0, error=5.0, flip=False):
        return SimpleNamespace(
            geometry={"c10": c10, "rotation_deg": rotation, "flip_cols": flip},
            higher_orders={"c10_quadratic": quadratic, "rotation_deg": 5.0, "flip_cols": False,
                           "valid": valid, "error": {"c10_quadratic": error}},
            sigma={"rotation_deg": 0.1, "c10": 1.0}, depth_of_field=28.0)

    assert contradiction(cal(-345.0, 5.5)) == ""
    assert "contradicts" in contradiction(cal(-250.0, 5.0))             # 100 Å: > 3σ and C10/4
    assert "contradicts" in contradiction(cal(-345.0, -28.0))
    assert "contradicts" in contradiction(cal(-345.0, 5.0, flip=True))
    assert "contradicts" in contradiction(cal(+264.0, 5.0, quadratic=-55.0))   # as near focus
    assert contradiction(cal(-250.0, -28.0, valid=False)) == ""
    assert contradiction(cal(-343.0, 4.8, quadratic=-290.0)) == ""      # Gd₂O₃ r02: depths
    assert contradiction(cal(-250.0, 5.0, error=40.0)) == ""            # within 3σ
    assert contradiction(cal(348.0, -175.0)) == ""                      # the twin
    assert "contradicts" in contradiction(cal(-348.0, -175.0))


@pytest.mark.parametrize("c10", [-600.0, -100.0, 0.0])
def test_higher_orders_with_shot_noise_are_right_or_not_valid(c10):
    """At 2e4 e/Å² on a film of 0.1 rad rms, from well defocused to focus, tapered as real scans
    are: a fit called valid is right to three of its stated errors (and to 0.6 rad at the edge);
    the defocused one must be valid."""
    p, cal, rotation = _higher_sim(96, "rows,cols", c10, dose=2e4, film=0.1)
    h = cal.higher_orders
    if c10 == -600.0:
        assert h["valid"], h["reasons"]
    if h["valid"]:
        off = _edge_errors(cal, p, rotation)
        stated = _edge_phase(p.semiangle, p.energy)
        for term, phase in stated.items():
            assert off[term] < min(3 * h["error"][term] * phase + 0.1, 0.6), term
    else:                                                  # nothing written for them
        assert not {"c21", "c23", "c30"} & set(cal.settings())
        assert not any(f.startswith(("--c21", "--c30")) for f in cal.flags())


def test_aberration_surface_and_its_differences():
    """χ of every term against the sum written with the complex tilt ω = αx + iαy, Re of
    C10 ωω̄/2, C12 ω̄²/2, C21 ω²ω̄/3 … (Krivanek's notation), and the transfer fit's terms and
    differences against it."""
    from live4d.algorithms.direct_ptycho import aberrations as A
    from live4d.algorithms.parallax.readout import aberration_surface

    ab = {"C10": -350.0, "C12": 40.0, "phi12": 0.6, "C21": 700.0, "phi21": -2.1, "C23": 400.0,
          "phi23": 0.8, "C30": 9e4}
    lam = _electron_wavelength(200e3)

    def chi(ax, ay):
        w = ax + 1j * ay
        v = np.conj(w)
        z = {n: ab[f"C{n}"] * np.exp(1j * m * ab[f"phi{n}"]) for n, m in (("12", 2), ("21", 1),
                                                                         ("23", 3))}
        s = (ab["C10"] * w * v / 2 + z["12"] * v**2 / 2 + z["21"] * w * v**2 / 3
             + z["23"] * v**3 / 3 + ab["C30"] * (w * v) ** 2 / 4)
        return 2 * np.pi / lam * s.real

    ax, ay = np.random.default_rng(0).uniform(-0.03, 0.03, (2, 50))
    want = chi(ax, ay)
    np.testing.assert_allclose(
        aberration_surface(np.hypot(ax, ay), np.arctan2(ay, ax), lam, ab), want, rtol=1e-9)
    coefs = [ab["C10"], *(f(m * ab[f"phi{n}"]) * ab[f"C{n}"] for n, m in (("12", 2), ("21", 1), ("23", 3))
                          for f in (np.cos, np.sin)), ab["C30"]]
    tx, ty = torch.as_tensor(ax), torch.as_tensor(ay)
    c = torch.tensor(coefs, dtype=torch.float64)
    ours = torch.tensordot(c, A._surface(tx, ty), 1).numpy()
    np.testing.assert_allclose(2 * np.pi / lam * ours, want, rtol=1e-9)
    # χ(k) − χ(k − s), and its change as k turns, from the monomials of k
    sx, sy = torch.as_tensor(np.random.default_rng(1).uniform(-0.03, 0.03, (2, 50)))
    cubic = torch.einsum("n,bnm->bm", c, A._differences(sx, sy))
    differ = lambda ax, ay: chi(ax, ay) - chi(ax - sx.numpy(), ay - sy.numpy())     # noqa: E731
    got = (cubic * A._monomials(tx, ty).T).sum(1).numpy()
    np.testing.assert_allclose(2 * np.pi / lam * got, differ(ax, ay), rtol=1e-6, atol=1e-9)
    turned = (cubic @ torch.as_tensor(A._turning(), dtype=torch.float64)
              * A._monomials(tx, ty).T).sum(1).numpy()
    e = 1e-6
    num = (differ(ax - e * ay, ay + e * ax) - differ(ax + e * ay, ay - e * ax)) / (2 * e)
    np.testing.assert_allclose(2 * np.pi / lam * turned, num, rtol=1e-4, atol=1e-4)


def test_twin_without_prior(sim):
    """A detector turned by 180° (total rotation 165°) without a prior: the twin with |θ| ≤ 90°,
    i.e. the opposite C10, describes the same shifts."""
    p, g, frames = sim
    cal = _calibrate(p, g, np.ascontiguousarray(layout_frames(frames, "-rows,-cols")))
    g = cal.geometry
    assert abs(g["rotation_deg"]) <= 90
    assert g["c10"] == pytest.approx(-C10, rel=0.01)
    np.testing.assert_allclose(
        shift_matrix(g["c10"], g["rotation_deg"], g["flip_cols"], g["c12"], g["phi12_deg"]),
        shift_matrix(C10, 165.0, False, C12, PHI12), rtol=0, atol=0.02 * abs(C10))


def test_loss_minimum_at_the_fit_and_handedness(sim):
    p, g, frames = sim
    cal = _calibrate(p, g, np.ascontiguousarray(layout_frames(frames, "cols,-rows")),
                     rotation_prior=75.0, loss=True)
    lo = cal.loss
    assert lo["best_c10"] == pytest.approx(cal.geometry["c10"], abs=0.05 * abs(C10))
    assert abs(lo["best_rotation"] - cal.geometry["rotation_deg"]) < 1.0
    assert lo["geometry"] < 0.5 * lo["best_other_handedness"]
    assert lo["geometry"] < 0.5 * lo["no_shift"]


def _geometry(flags):
    algo = ParallaxAlgorithm()
    parser = argparse.ArgumentParser()
    algo.add_cli_args(parser)
    args = parser.parse_args(algo.preprocess_argv(flags))
    assert not algo.check_args(args)
    cfg = config_from_args(args)
    return preprocess_geometry(cfg.detector_shape, cfg.scan_shape, cfg.scan_sampling, cfg.energy,
                               cfg.semiangle_cutoff, angular_sampling=cfg.angular_sampling,
                               aberration_coefs=cfg.aberration_coefs,
                               rotation_angle=cfg.rotation_angle, probe_center=cfg.probe_center,
                               flip_cols=cfg.flip_cols)


def test_flags_rebuild_the_simulators_geometry(sim):
    """The measured flags (--rotation + --flip-cols, measured --center) and the simulator's own
    (--detector-layout) select the same bright-field pixels with the same shifts."""
    p, g, frames = sim
    layout = "cols,-rows"
    cal = _calibrate(p, g, np.ascontiguousarray(layout_frames(frames, layout)), rotation_prior=75)
    p_layout = SimParams(**{**p.__dict__, "detector_layout": layout})
    ours, theirs = _geometry(cal.flags()), _geometry(reconstruct_flags(p_layout, g))
    order_o, order_t = np.argsort(ours.bf_flat_inds), np.argsort(theirs.bf_flat_inds)
    np.testing.assert_array_equal(ours.bf_flat_inds[order_o], theirs.bf_flat_inds[order_t])
    diff = np.abs(ours.shifts[order_o] - theirs.shifts[order_t])
    assert diff.max() <= 1 and diff.mean() < 0.05


_NOISY = dict(scan=(48, 48), detector=(64, 64), semiangle=10, angular_sampling=0.5, scan_step=2.0,
              rotation_deg=ROT, dose=20000, n_particles=8)


def _frames(sims):
    """The frames of several simulations of one scan, summed: in the weak-phase limit, one
    specimen holding all their objects, each at its own defocus."""
    return sum(np.concatenate([f for _, f in s.batches(512)]).astype(np.float32) for s in sims)


def test_refinement_keeps_the_fit_without_a_lattice():
    """Amorphous-like particles only: no C10 makes lattice spots stand out of the shot noise's
    speckle, so --defocus keeps the shift fit."""
    s = Simulation(SimParams(**_NOISY, seed=11, aberrations={"C10": C10}), device="cpu")
    cal = _calibrate(s.params, s.grid, _frames([s]), refine=True)
    rf = cal.refine
    assert rf["band"] == pytest.approx([0.5 / s.grid.scan_step, 0.95 / s.grid.scan_step])
    assert not rf["clear"] and not rf["used"]
    assert cal.c10 == cal.geometry["c10"] == pytest.approx(C10, rel=0.02)
    assert f"--defocus={cal.geometry['c10']:.0f}" in cal.flags()


def test_refinement_finds_the_plane_of_the_lattice():
    """Particles (low-frequency contrast) at C10 −1000 Å and a 3 Å lattice (beyond the ~3.7 Å
    Nyquist period of the scan) 500 Å closer to focus: the shift fit measures the particles' plane,
    the refinement the lattice's. Reconstructed at C10′ the lattice transfers about as
    sin(πλC10′q²), near a zero at −500 Å for 3 Å, so the best C10′ sits a little beyond it."""
    sims = [Simulation(SimParams(**_NOISY, seed=11 + i, aberrations={"C10": c10}), device="cpu")
            for i, c10 in enumerate((-1000.0, -500.0))]
    lattice = sims[1]
    ny, nx = lattice.grid.object_shape
    y, x = np.mgrid[:ny, :nx] / np.array([ny, nx])[:, None, None]
    n = round(ny * lattice.grid.dx / 3.0)                  # whole periods: 3 Å on the object
    lattice.phase = 0.15 * (np.cos(2 * np.pi * n * x) + np.cos(2 * np.pi * n * y))
    lattice._trans = torch.as_tensor(np.exp(1j * lattice.phase).astype(np.complex64))
    p, g = sims[0].params, sims[0].grid
    cal = _calibrate(p, g, _frames(sims), refine=True)
    assert cal.geometry["c10"] == pytest.approx(-1000, rel=0.03)
    assert cal.refine["used"] and cal.refine["gain"] > 10
    assert abs(cal.c10 - (-500)) < 0.5 * cal.depth_of_field
    assert f"--defocus={cal.c10:.0f}" in cal.flags()


def test_disk_and_flagged_pixels():
    yy, xx = np.indices((96, 96))
    mean = np.where(np.hypot(yy - 47.3, xx - 49.6) <= 28.0, 3.0, 0.05)
    mean[61, 90] = 1600.0                    # hot, outside the disk
    mean[50, 50] = 65535.0                   # the detector's defective-pixel flag, inside
    disk = fit_disk(mean, top=65535.0)
    assert disk.center == pytest.approx((47.3, 49.6), abs=0.1)
    assert disk.radius == pytest.approx(28.0, abs=0.3)
    assert disk.flagged == [(50, 50)] and disk.inside((50, 50))
    assert (61, 90) in disk.hot and not disk.inside((61, 90))


def test_cli_on_a_recording(tmp_path):
    """End to end from a .dstream: the written flags parse with run.py's own CLI."""
    pytest.importorskip("cbor2")
    from live4d.parallax.tools import calibrate_parallax
    from live4d.parallax.tools.simulate_4dstem import write

    p = SimParams(scan=(48, 48), detector=(64, 64), semiangle=10, angular_sampling=0.5,
                  scan_step=2.0, aberrations={"C10": -800.0}, rotation_deg=20,
                  detector_layout="rows,-cols", dose=20000, n_particles=8, seed=4)
    meta = write(p, tmp_path / "s", formats=("dstream",), device="cpu")
    step = meta["grid"]["scan_step"]
    cal = calibrate_parallax.main([str(tmp_path / "s.dstream"), "--scan", "48", "48",
                                   "--energy", "300000", "--semiangle", "10",
                                   "--angular-sampling", "0.5", "--scan-sampling", str(step),
                                   "--rotation-prior", "20", "--no-loss",
                                   "--out", str(tmp_path / "cal")])
    assert cal.geometry["flip_cols"]
    assert abs(cal.geometry["rotation_deg"] - 20) < 1
    assert cal.geometry["c10"] == pytest.approx(-800, rel=0.05)
    flags = (tmp_path / "cal.flags").read_text().split()
    assert "--flip-cols" in flags
    _geometry(flags)
    assert (tmp_path / "cal.json").exists()


# ── tools/calibrate.py: settings, verdict, descan, both image sizes ────────────

def _sim_npy(tmp_path, det, **kw):
    """A noiseless 48² scan on a det × det detector (disk radius 0.3·det), written as a
    (Ny, Nx, H, W) .npy."""
    from live4d.parallax.tools.simulate_4dstem import write

    p = SimParams(**{**dict(scan=(48, 48), detector=(det, det), semiangle=10,
                            angular_sampling=10 / (0.3 * det), scan_step=2.0,
                            aberrations={"C10": C10, "C12": C12, "phi12": np.deg2rad(PHI12)},
                            rotation_deg=ROT, detector_layout="rows,-cols", dose=0,
                            n_particles=8, seed=11), **kw})
    meta = write(p, tmp_path / f"s{det}", formats=("npy",), device="cpu")
    return p, meta, tmp_path / f"s{det}.npy"


def _tool_argv(p, meta, path, out, *extra):
    return [str(path), "--energy", f"{p.energy:g}", "--semiangle", f"{p.semiangle:g}",
            "--scan-sampling", str(meta["grid"]["scan_step"]), "--bootstrap", "20",
            "--device", "cpu", "--out", str(out), *extra]


@pytest.mark.parametrize("det", [96, 192])
def test_tool_recovers_the_geometry_at_both_sizes(tmp_path, det):
    """Both ARINA sizes, the angular sampling derived from the disk: the centre, the derived
    sampling, the flip, the rotation, C10 and C12 of the simulation, and settings that validate
    and rebuild the simulator's own reconstruction geometry."""
    import yaml

    from live4d.parallax.settings import validate
    from live4d.parallax.tools import calibrate as tool

    p, meta, path = _sim_npy(tmp_path, det)
    cal = tool.main(_tool_argv(p, meta, path, tmp_path / "cal", "--rotation-prior", str(ROT)))
    assert cal.verdict["valid"], cal.verdict
    assert cal.angular_sampling_derived
    assert cal.angular_sampling == pytest.approx(p.angular_sampling, rel=0.02)
    flags = reconstruct_flags(p, _sim_grid(p))
    centre = [float(v) for v in flags[flags.index("--center") + 1:][:2]]
    assert cal.disk.center == pytest.approx(centre, abs=0.15)
    g = cal.geometry
    assert g["flip_cols"] and abs(_wrap_deg(g["rotation_deg"] - ROT)) < 0.3
    # C10 and C12 scale with the derived angular sampling
    scale = cal.angular_sampling / p.angular_sampling
    assert g["c10"] / scale == pytest.approx(C10, rel=0.01)
    assert g["c12"] / scale == pytest.approx(C12, abs=4)
    assert cal.descan["fraction_of_radius"] < 0.02   # the specimen's own CoM contrast
    text = (tmp_path / "cal" / "calibration.yaml").read_text()
    assert "# as a corrector names them: C1 " in text and "C21 " in text
    blocks = yaml.safe_load(text)
    assert blocks["scan"] == {"height": 48, "width": 48}
    par = validate(blocks["parallax"])
    assert par["enabled"] and par["flip_cols"] and par["defocus"] == pytest.approx(g["c10"], abs=0.1)
    assert par["c12"] == pytest.approx(g["c12"], abs=0.1)
    assert (tmp_path / "cal" / "calibration.json").exists()


def test_tool_quadratic_skips_the_transfer_fit(tmp_path):
    """--quadratic: the same shift fit without the transfer fit, whose tiles are not read; no
    C21, C23 or C30 and no `higher_orders` in the settings, and a report, a header and a plot that
    say so. Without it a valid transfer fit also sets `higher_orders`."""
    import yaml

    from live4d.parallax.settings import validate
    from live4d.parallax.tools import calibrate as tool

    p, meta, path = _sim_npy(tmp_path, 96)
    full = tool.main(_tool_argv(p, meta, path, tmp_path / "full", "--rotation-prior", str(ROT)))
    quad = tool.main(_tool_argv(p, meta, path, tmp_path / "quad", "--rotation-prior", str(ROT),
                                "--quadratic"))
    assert quad.verdict["valid"], quad.verdict
    assert quad.higher_orders == {} and quad.loss["with_higher_orders"] is None
    for key in ("c10", "c12", "phi12_deg", "rotation_deg", "flip_cols"):
        assert quad.geometry[key] == pytest.approx(full.geometry[key], rel=1e-6, abs=1e-6), key
    assert quad.timings["transfer_fit_s"] < 0.01 < full.timings["transfer_fit_s"]
    text = (tmp_path / "quad" / "calibration.yaml").read_text()
    assert "C21, C23 and C30: not fitted (--quadratic)" in text
    assert "c21/c23/c30 are not written: not fitted (--quadratic)." in text
    par = validate(yaml.safe_load(text)["parallax"])
    assert par["enabled"] and par["c21"] is None and par["c30"] is None
    assert par["higher_orders"] is False
    assert "--higher-orders" not in quad.flags() and "--c21" not in " ".join(quad.flags())
    full_par = yaml.safe_load((tmp_path / "full" / "calibration.yaml").read_text())["parallax"]
    assert full_par.get("higher_orders", False) is bool(full.higher_settings())
    assert ("--higher-orders" in full.flags()) is bool(full.higher_settings())
    assert any("not fitted" in line for line in tool.report(quad))


def _sim_grid(p):
    from live4d.parallax.tools.simulate_4dstem import sim_grid
    return sim_grid(p)


def test_no_specimen_contrast_is_not_valid(tmp_path):
    """Shot noise only (no particles): the shifts are noise, the verdict says so, the YAML is
    written disabled and no pipeline.yaml is merged."""
    import yaml

    from live4d.parallax.tools import calibrate as tool

    p, meta, path = _sim_npy(tmp_path, 96, n_particles=0, dose=200)
    cal = tool.main(_tool_argv(p, meta, path, tmp_path / "cal", "--template",
                               str(Path(__file__).parents[2] / "config" / "basic_ingest.yaml")))
    v = cal.verdict
    assert not v["valid"] and v["reasons"] and v["advice"]
    blocks = yaml.safe_load((tmp_path / "cal" / "calibration.yaml").read_text())
    assert blocks["parallax"]["enabled"] is False
    assert not (tmp_path / "cal" / "pipeline.yaml").exists()


def test_descan_is_measured(sim):
    """Frames moved by 0, 1 and 2 detector px across the scan's columns (a descan): the fit
    finds the drift and the verdict warns; the geometry is still measured."""
    from live4d.algorithms.parallax.calibration import descan

    p, g, frames = sim
    ny, nx = p.scan
    moved = frames.reshape(ny, nx, *frames.shape[1:]).copy()
    for k, cols in enumerate(np.array_split(np.arange(nx), 3)):
        moved[:, cols] = np.roll(moved[:, cols], k, axis=-1)
    cal = _calibrate(p, g, moved.reshape(frames.shape), rotation_prior=ROT, descan_block=4)
    d = cal.descan
    assert d["valid"] and 0.8 < d["drift_px"] < 1.5
    # rows: 1, y, x (each −1…1); columns: centroid row, col. The least-squares slope of the
    # 0/1/2 staircase over x is cov(x, f)/var(x) = (4/9)/(1/3) = 4/3.
    lin = np.asarray(d["linear"]["coef"])
    assert lin[2, 1] == pytest.approx(4 / 3, abs=0.2) and abs(lin[1, 1]) < 0.15
    assert any("drifts" in w for w in cal.verdict["warnings"])
    # a constant field has no drift
    flat = np.full((ny, nx, 2), 30.0)
    assert descan(flat, 20.0, 0.5)["drift_px"] < 1e-9


def test_fixed_handedness_with_dominant_astigmatism():
    """det S = C10² − C12² < 0 (astigmatism larger than defocus) flips the sign of det M: only
    the given handedness decomposes it right."""
    from live4d.algorithms.parallax.calibration import decompose

    M = shift_matrix(-100.0, 30.0, True, 250.0, 20.0)
    assert np.linalg.det(M) > 0                      # looks unflipped
    d = decompose(M, 30.0, flip_cols=True)
    assert d["flip_cols"] and d["c10"] == pytest.approx(-100.0) and d["c12"] == pytest.approx(250.0)
    assert d["rotation_deg"] == pytest.approx(30.0) and d["phi12_deg"] == pytest.approx(20.0)


def test_commission_on_a_source(tmp_path):
    """tools/commission.py with --source: the session folder holds the calibration, the merged
    pipeline YAML (which loads) and the log."""
    pytest.importorskip("cbor2")
    from live4d.config import load_config
    from live4d.parallax.tools import commission
    from live4d.parallax.tools.simulate_4dstem import write

    p = SimParams(scan=(48, 48), detector=(64, 64), semiangle=10, angular_sampling=0.5,
                  scan_step=2.0, aberrations={"C10": -800.0}, rotation_deg=20,
                  detector_layout="rows,-cols", dose=20000, n_particles=8, seed=4)
    meta = write(p, tmp_path / "s", formats=("dstream",), device="cpu")
    session = tmp_path / "session"
    cal = commission.main(["--session", str(session), "--source", str(tmp_path / "s.dstream"),
                           "--energy", "300000", "--semiangle", "10", "--angular-sampling", "0.5",
                           "--scan-sampling", str(meta["grid"]["scan_step"]),
                           "--rotation-prior", "20", "--bootstrap", "20", "--device", "cpu",
                           "--template",
                           str(Path(__file__).parents[2] / "config" / "basic_ingest.yaml")])
    assert cal.verdict["valid"]
    out = session / "s"
    cfg = load_config(out / "pipeline.yaml")
    assert cfg.parallax["enabled"] and cfg.parallax["flip_cols"]
    assert cfg.parallax["defocus"] == pytest.approx(-800, rel=0.05)
    assert cfg.scan == {"width": 48, "height": 48}
    assert cfg.zmq["endpoint"] == "tcp://127.0.0.1:5555"          # the template's own
    assert "verdict: VALID" in (out / "commission.log").read_text()
