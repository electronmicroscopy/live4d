"""The probe's aberrations from the direct ptychography model: C10, C12, C21, C23, C30 and the
scan/detector rotation, from one scan's bright-field pixels.

To first order in the object the scan's Fourier transform of the bright-field pixel at tilt k is

    F_k(q) = Σ_G u(q + G)·P_k(q + G) + v(q + G)·M_k(q + G),
    P_k(s) = A(k)·A(k − s)·exp(i(χ(k) − χ(k − s))),  M_k(s) = −A(k)·A(k + s)·exp(−i(χ(k) − χ(k + s))),

the overlaps direct ptychography uses. u = v for a pure phase object and u = −v for pure
absorption. G are the reciprocal vectors of the scan: a step coarser than the probe's Nyquist
folds the object's higher frequencies onto q, and near focus at a 2 Å step they hold most of the
signal. Layers at different depths see different defoci. At each q the object is thus a few dozen
unknowns (`ALIASES` frequencies × phase and absorption × one or two depths, `DEPTHS`), against as
many measurements as the disk has pixels, and the right χ is the one whose transfers explain the
most of them.

With f = F/√m and the transfers times √m (m the pixel's mean: shot noise is then white), the fit
maximises

    Σ_q −K·log(1 − |projection of f on the transfers|² / |f|²),

the likelihood with the object and each frequency's noise variance profiled out, less what so many
unknowns would gain on noise alone. A Bragg spot the model cannot explain counts as one frequency
instead of dominating.

Speed: χ(k) − χ(k − s) is a cubic in k whose coefficients depend on s alone (`_differences`), so the
normal equations of the 9 parameters are a few batched matrix products (`TransferFit.normal`: about
3 ms on an A40 for 140 frequencies × 36 unknowns × 700 pixels), and a few hundred frequencies
determine them. Their spectra are sums over the positions (`Spectra`), read a chunk at a time from a
recording, or from the store of bright-field values that direct ptychography covers the scan from.

Compared with the shifts of virtual bright-field images (`algorithms.parallax.calibration`), which
follow from this model at low q for pixels far from the edge of the disk, it holds near focus,
where C21, C23 and C30 reverse the contrast of parts of the disk and shifts align the images
wrongly, and needs no correction for the bias of a correlation peak.

`fit_aberrations` finds the defocus from scratch, or with `start` refines known values.
`AberrationFit.reasons` says why a fit cannot be used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from live4d.algorithms.parallax.engine import _electron_wavelength

#: the coefficients fitted, Å: C12 (cos 2φ12, sin 2φ12), C21 (cos φ21, sin φ21) and
#: C23 (cos 3φ23, sin 3φ23) as components
TERMS = ("c10", "c12a", "c12b", "c21a", "c21b", "c23a", "c23b", "c30")
QUADRATIC = ("c10", "c12a", "c12b", "rotation")
ALL = (*TERMS, "rotation")

#: object frequencies per scan frequency, the nearest to the axis
ALIASES = 9
#: half the distance between the two depths of the object, in depths of field λ/α² (28 Å at 200 kV
#: and 30 mrad); 0: one depth. The one that explains the most for its number of unknowns is used
DEPTHS = (0.0, 0.7)
#: transfers (frequencies × aliases × 2 sides × 2 depths) per solve: the statistics against the time
COLUMNS = 10000
#: the part of the scan, at each end of its rows and columns, over which it is tapered; 0: not at
#: all, for a scan that repeats (a simulation's). Each pixel's image moves with its tilt, so each
#: sees the object through the taper a little differently: on small fields far from focus that
#: biases the fit (0.2 rad at the aperture's edge at C10 = −1000 Å over a 110 Å field)
TAPER = 0.15
#: of a C10 scan, and of the fits from its best starts, with one depth and a pure phase object
SCAN_COLUMNS = 1500
COARSE_COLUMNS = 4000


# ── χ and its differences as polynomials of the tilt ───────────────────────────

#: each term's surface α²/2 … α⁴/4 as {(i, j): factor of x^i·y^j}
_SURFACES = ({(2, 0): 1 / 2, (0, 2): 1 / 2}, {(2, 0): 1 / 2, (0, 2): -1 / 2}, {(1, 1): 1.0},
             {(3, 0): 1 / 3, (1, 2): 1 / 3}, {(2, 1): 1 / 3, (0, 3): 1 / 3},
             {(3, 0): 1 / 3, (1, 2): -1.0}, {(2, 1): 1.0, (0, 3): -1 / 3},
             {(4, 0): 1 / 4, (2, 2): 1 / 2, (0, 4): 1 / 4})
#: the monomials of a difference of two of them
_POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))


def _surface(ax, ay):
    """The terms' surfaces α²/2 … α⁴/4 (Å per Å) at tilts (rad): (8, …)."""
    return torch.stack([sum(c * ax**i * ay**j for (i, j), c in s.items()) for s in _SURFACES])


def _monomials(ax, ay):
    """(10, …) the monomials `_POWERS` at tilts (rad)."""
    return torch.stack([ax**i * ay**j for i, j in _POWERS])


def _differences(sx, sy):
    """(…, 8, 10) the coefficients of `_monomials`(k) in the surfaces' χ(k) − χ(k − s)."""
    out = torch.zeros((*sx.shape, len(_SURFACES), len(_POWERS)), dtype=sx.dtype, device=sx.device)
    for n, surface in enumerate(_SURFACES):
        for (i, j), c in surface.items():                # −c·((x − sx)^i·(y − sy)^j − x^i·y^j)
            for a in range(i + 1):
                for b in range(j + 1):
                    if (a, b) != (i, j):
                        out[..., n, _POWERS.index((a, b))] -= (
                            c * math.comb(i, a) * math.comb(j, b)
                            * (-sx) ** (i - a) * (-sy) ** (j - b))
    return out


def _turning() -> np.ndarray:
    """(10, 10) each monomial's derivative as the tilts turn (dx = −y·dθ, dy = x·dθ)."""
    out = np.zeros((10, 10), np.float32)
    for m, (i, j) in enumerate(_POWERS):
        if i:
            out[m, _POWERS.index((i - 1, j + 1))] -= i
        if j:
            out[m, _POWERS.index((i + 1, j - 1))] += j
    return out


# ── the scan frequencies and their spectra ─────────────────────────────────────

def _taper(n: int, edge: float | None = None) -> np.ndarray:
    """(n,) a cosine rise and fall over the fraction `edge` (`TAPER`) of the positions at each
    end."""
    edge = TAPER if edge is None else edge
    x = (np.minimum(np.arange(n), np.arange(n)[::-1]) + 0.5) / max(edge * n, 1e-9)
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


class ScanFrequencies:
    """The scan frequencies a fit uses and all that depends on the acquisition alone: built once
    for a scan, reused by every fit.

    `scan` (Ny, Nx) positions `scan_sampling` Å apart; `kappa` (K, 2): the (binned) bright-field
    pixels' tilts from the disk centre on the raw frame (rad), `pixel` (rad) wide. As many
    frequencies as `columns` allows are drawn from half the plane, evenly over |q| (a specimen's
    signal falls with |q|), and kept in random order: the first n of them are a fair sample too."""

    def __init__(self, scan, scan_sampling: float, energy: float, semiangle: float, kappa,
                 pixel: float, *, columns: int = COLUMNS, device="cpu", seed: int = 0):
        self.scan, self.device = (int(scan[0]), int(scan[1])), torch.device(device)
        self.wavelength, self.alpha = float(_electron_wavelength(energy)), semiangle * 1e-3
        self.pixel, self.step = float(pixel), float(scan_sampling)
        self.kappa = self._on(kappa)
        ny, nx = self.scan
        fy, fx = np.fft.fftfreq(ny), np.fft.fftfreq(nx)               # cycles per position
        iy, ix = np.nonzero((fy[:, None] > 0) | ((fy[:, None] == 0) & (fx > 0)))
        folds = self.wavelength / self.step                           # rad
        reach = int(2 * self.alpha / folds) + 2
        g = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, indexing="ij"), -1)
        g = g.reshape(-1, 2) * folds
        q = np.stack([fy[iy], fx[ix]], 1) * folds
        limit = 1.95 * self.alpha                                     # just short of 2α
        order = np.random.default_rng(seed).permutation(len(q))
        if min(ny, nx) > 1 and 0.5 * folds > limit:                   # finer than the probe needs
            order = order[np.hypot(*q[order].T) < limit]
        sample = q[order[:2000], None] + g
        inside = np.sort(np.hypot(sample[..., 0], sample[..., 1]), 1)[:, :ALIASES] < limit
        count = max(60, int(columns / (4 * max(inside.sum(1).mean(), 1.0))))
        # evenly over |q|: drawn without replacement with a chance ∝ 1/|q|
        chance = np.random.default_rng(seed + 1).exponential(size=len(order))
        order = order[np.argsort(chance * np.hypot(*q[order].T), kind="stable")[:count]]
        order = np.random.default_rng(seed + 2).permutation(order)
        shift = q[order, None] + g
        far = np.hypot(shift[..., 0], shift[..., 1])
        near = np.argsort(far, 1, kind="stable")[:, :ALIASES]
        near = near[:, :max(1, int((np.take_along_axis(far, near, 1) < limit).any(0).sum()))]
        far = np.take_along_axis(far, near, 1)
        self.shift = self._on(np.take_along_axis(shift, near[..., None], 1))     # (Q, A, 2) rad
        self.used = self._on(far < limit)
        self.q = self._on(np.hypot(*q[order].T) / self.wavelength)               # 1/Å
        # exp(−2πi q·r) of the rows and of the columns, (Ny, Q) and (Nx, Q), tapered at the edges
        # of the scan: it does not repeat, and the step would leak between frequencies
        self._rows, self._columns = (
            torch.as_tensor((np.exp(-2j * np.pi * np.outer(np.arange(n), f))
                             * _taper(n)[:, None]).astype(np.complex64), device=self.device)
            for n, f in ((ny, fy[iy[order]]), (nx, fx[ix[order]])))
        k = 2 * math.pi / self.wavelength
        self.both = torch.cat([self.shift, -self.shift], 1)                      # (Q, 2A, 2)
        self.sign = torch.ones(2 * near.shape[1], device=self.device)
        self.sign[near.shape[1]:] = -1.0
        self.difference = (k * _differences(self.both[..., 0], self.both[..., 1])
                           * self.sign[:, None, None])                           # (Q, 2A, 8, 10)
        # one radian at the edge of the aperture, Å (and a radian of rotation): the units of a fit
        edge = _edge_phase(semiangle, energy)
        self.unit = torch.tensor([1 / edge[t] for t in TERMS] + [1.0], dtype=torch.float32,
                                 device=self.device)
        self.turning = torch.as_tensor(_turning(), device=self.device)
        self.depth_of_field = self.wavelength / self.alpha**2

    def _on(self, a) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a, np.float32), device=self.device)

    def __len__(self) -> int:
        return len(self.q)

    def first(self, columns: int) -> int:
        """How many frequencies make `columns` transfers with one depth and a pure phase object."""
        return min(len(self), max(60, int(columns / (2 * float(self.used.sum(1).mean())))))

    def tilts(self, rotation: float, flip: bool):
        """The pixels' tilts (rad) in the scan frame, (K,) each."""
        c, sn = math.cos(rotation), math.sin(rotation)
        k0, k1 = self.kappa[:, 0], -self.kappa[:, 1] if flip else self.kappa[:, 1]
        return c * k0 - sn * k1, sn * k0 + c * k1


class Spectra:
    """The spectra of the pixels at a `ScanFrequencies`, summed over the positions a chunk at a
    time, in any order; positions left out count as missing."""

    def __init__(self, frequencies: ScanFrequencies):
        self.at = frequencies
        q, k, dev = len(frequencies), len(frequencies.kappa), frequencies.device
        self.sums = torch.zeros((q, k), dtype=torch.complex64, device=dev)
        self.window = torch.zeros(q, dtype=torch.complex64, device=dev)
        self.total = torch.zeros(k, dtype=torch.float64, device=dev)
        self.positions = 0
        self.weight = 0.0            # the sum of the taper's squares: of the shot noise

    def add(self, values: torch.Tensor, pos: torch.Tensor) -> None:
        """The counts (B, K) of the pixels at the flat positions `pos` (B,)."""
        nx = self.at.scan[1]
        wave = self.at._rows[pos // nx] * self.at._columns[pos % nx]             # (B, Q)
        values = values.to(torch.float32)
        real = torch.view_as_real(wave).permute(2, 1, 0) @ values                # (2, Q, K)
        self.sums += torch.complex(real[0], real[1])
        self.window += wave.sum(0)
        self.total += values.sum(0, dtype=torch.float64)
        self.weight = self.weight + (wave[:, 0].abs() ** 2).sum()
        self.positions += len(pos)

    @classmethod
    def of(cls, frequencies: ScanFrequencies, values: torch.Tensor, chunk: int = 8192) -> "Spectra":
        """Of the counts (K, Ny, Nx) over the scan; positions without a count are missing."""
        out, flat = cls(frequencies), values.reshape(len(values), -1)
        placed = torch.nonzero(flat.sum(0) > 0).squeeze(1)
        for pos in placed.split(chunk):
            out.add(flat[:, pos].T, pos)
        return out


# ── the fit ────────────────────────────────────────────────────────────────────

@dataclass
class Solution:
    """A fit: `coefs` (`TERMS`, Å) and the rotation (rad) with their covariance (`ALL`), and the
    log-likelihood gain over no object, per frequency, above that expected of noise."""
    coefs: torch.Tensor
    rotation: float
    flip: bool
    gain: float
    covariance: torch.Tensor | None = None
    start: float = 0.0
    iterations: int = 0

    def twin(self) -> "Solution":
        """Turned by 180° with C10, C12 and C30 of the other sign: the same transfer, of the object
        with the opposite phase."""
        sign = torch.tensor([-1, -1, -1, 1, 1, 1, 1, -1.0], device=self.coefs.device)
        return replace(self, coefs=self.coefs * sign, rotation=self.rotation + math.pi)

    def mirror(self) -> "Solution":
        """Every term of the other sign. Near focus, where the transfers carry little phase, this
        explains a scan almost as well: the start of the rival `fitting` checks."""
        return replace(self, coefs=-self.coefs, gain=0.0, covariance=None)

    def towards(self, rotation: float) -> "Solution":
        """This solution or its twin, whichever lies within 90° of `rotation` (rad)."""
        s = self if math.cos(self.rotation - rotation) >= 0 else self.twin()
        return replace(s, rotation=rotation + math.remainder(s.rotation - rotation, 2 * math.pi))

    def values(self) -> dict:
        out = dict(zip(TERMS, self.coefs.tolist()))
        return {**out, "rotation_deg": math.degrees(self.rotation)}

    def sigma(self) -> dict:
        s = self.covariance.diagonal().clamp(min=0).sqrt().tolist()
        return {**dict(zip(TERMS, s)), "rotation_deg": math.degrees(s[8])}


@dataclass(frozen=True)
class Model:
    """The object's unknowns: at ±`depth` (Å) about C10, or 0 for one depth; its phase, and with
    `absorption` that too."""
    depth: float = 0.0
    absorption: bool = True

    @property
    def depths(self) -> tuple:
        return (-self.depth, self.depth) if self.depth else (0.0,)

    @property
    def per_alias(self) -> int:
        return len(self.depths) * (2 if self.absorption else 1)


class TransferFit:
    """The fit of the transfers to one scan's `Spectra`."""

    def __init__(self, spectra: Spectra):
        s, at = spectra, spectra.at
        mean = (s.total / max(s.positions, 1)).to(torch.float32)
        f = ((s.sums - s.window[:, None] * mean)
             / torch.sqrt(mean.clamp_min(1e-12) * s.weight))
        self.at, self.f, self.mean = at, f, mean
        self.power = (f.abs() ** 2).sum(1)
        self._frame = None
        self._random = torch.Generator(f.device).manual_seed(0)
        self.solves = 0                            # `normal`s so far

    def _turn(self, rotation: float, flip: bool) -> None:
        """The pixels in the scan frame: their monomials (10, K) and the amplitude of each transfer
        (Q, 2A, K), kept for the last rotation."""
        if self._frame == (rotation, flip):
            return
        at = self.at
        ax, ay = at.tilts(rotation, flip)
        tilt = torch.hypot(ax - at.both[..., 0, None], ay - at.both[..., 1, None])
        inside = ((at.alpha - tilt) / at.pixel + 0.5).clamp(0, 1)
        used = torch.cat([at.used, at.used], 1) * at.sign
        self._amplitude = inside * used[..., None] * self.mean.sqrt()
        self._mono = _monomials(ax, ay)
        self._frame = (rotation, flip)

    def _tile(self, coefs, s: slice):
        """(…, Q, 2A, 1) how much of a transfer is left after averaging over a pixel: the sinc of
        its phase's change across it, from the quadratic terms (the same for every pixel)."""
        at, c = self.at, coefs[..., None, None, :]
        x, y = at.both[s, :, 0], at.both[s, :, 1]
        gx, gy = (c[..., 0] + c[..., 1]) * x + c[..., 2] * y, (c[..., 0] - c[..., 1]) * y + c[..., 2] * x
        co, sn, w = math.cos(self._frame[0]), math.sin(self._frame[0]), at.pixel / at.wavelength
        return (torch.sinc((co * gx + sn * gy) * w) * torch.sinc((co * gy - sn * gx) * w))[..., None]

    def _transfers(self, coefs, model: Model, s: slice):
        """The transfers of each depth's two sides, [(…, Q, 2A, K)], for coefs (…, 8), and the
        coefficients of their phases in the monomials."""
        sides, phases = [], []
        for z in model.depths:
            c = coefs + z * torch.eye(1, 8, device=coefs.device)[0]
            p = torch.tensordot(c, self.at.difference[s], dims=([-1], [2]))      # (…, Q, 2A, 10)
            amplitude = self._amplitude[s] * self._tile(c, s)
            angle = p @ self._mono
            sides.append(torch.complex(amplitude * torch.cos(angle), amplitude * torch.sin(angle)))
            phases.append(p)
        return sides, phases

    def _project(self, sides, model: Model, s: slice):
        """The object of least squares at the frequencies `s`: (t, its transfers (…, Q, unknowns,
        K); the Cholesky factor of T†T; the object; the residual; its power)."""
        n = self.at.used.shape[1]
        rows = []
        for e in sides:
            rows.append(e[..., :n, :] + e[..., n:, :])                          # phase
            if model.absorption:
                rows.append(e[..., :n, :] - e[..., n:, :])
        t = torch.cat(rows, -2)
        gram = t.conj() @ t.mT
        ridge = 1e-3 * gram.diagonal(dim1=-2, dim2=-1).real.amax(-1, keepdim=True) + 1e-9
        gram = gram + torch.diag_embed(ridge.expand(gram.shape[:-1])).to(gram.dtype)
        root = torch.linalg.cholesky(gram)
        f = self.f[s, :, None]
        phi = torch.cholesky_solve(t.conj() @ f, root)
        resid = f - t.mT @ phi
        rss = torch.maximum((f.conj() * resid).sum((-2, -1)).real, 1e-6 * self.power[s])
        return t, root, phi[..., 0], resid[..., 0], rss

    def rank(self, model: Model, s: slice = slice(None)) -> torch.Tensor:
        """The object's unknowns at each of the frequencies `s`."""
        return self.at.used[s].sum(1) * model.per_alias

    def _gain(self, rss, model: Model, s: slice):
        """`Solution.gain` (…,): the log-likelihood gain over no object per frequency, less that so
        many unknowns are expected to have on noise alone."""
        k = len(self.mean)
        return (-k * torch.log(rss / self.power[s])).mean(-1) - self._expected(model, s)

    def _expected(self, model: Model, s: slice) -> float:
        """The gain per frequency that the object's unknowns have on noise alone."""
        k = torch.tensor(float(len(self.mean)), device=self.f.device)
        return float((k * (torch.digamma(k) - torch.digamma(k - self.rank(model, s)))).mean())

    def gains(self, coefs, rotation: float, flip: bool, model: Model, n: int) -> torch.Tensor:
        """`Solution.gain` over the first `n` frequencies, for each row of coefs (P, 8)."""
        self._turn(rotation, flip)
        s = slice(0, n)
        rss = self._project(self._transfers(coefs, model, s)[0], model, s)[4]
        return self._gain(rss, model, s)

    def _jacobian(self, sides, phases, phi, model: Model, s: slice):
        """(Q, 9, K) the change with `ALL` (in `unit`s) of the transfers times the object `phi`."""
        at, k = self.at, len(self.mean)
        q, n, kinds = len(phi), at.used.shape[1], 2 if model.absorption else 1
        jac = 0
        for i, (side, p) in enumerate(zip(sides, phases)):
            u = phi[:, kinds * i * n:(kinds * i + 1) * n]
            v = phi[:, (kinds * i + 1) * n:(kinds * i + 2) * n] if model.absorption else 0
            u = torch.cat([u + v, u - v], 1)                                     # of each side
            terms = torch.cat([at.difference[s], (p @ at.turning)[:, :, None]], 2)   # (Q, 2A, 9, 10)
            rows = terms.reshape(q, 2 * n, 90).mT.to(side.dtype) @ (1j * u[..., None] * side)
            jac = jac + (rows.reshape(q, 9, 10, k) * self._mono).sum(2)
        return jac * at.unit[:, None]

    def normal(self, coefs, rotation: float, flip: bool, model: Model, s: slice,
               each: bool = False, noise: bool = True):
        """The gain over the frequencies `s` (summed), half its gradient, the Gauss-Newton matrix and
        the same without the noise of the object, for `ALL` (in `unit`s), on the host; or with
        `each` the gradient and the last matrix of each frequency, (Q, 9) and (Q, 9, 9). Without
        `noise` (a step of a refinement) the last is the Gauss-Newton matrix too.

        The Gauss-Newton matrix takes the fitted object, which holds noise too: an unknown with
        noise alone (an alias without signal) adds curvature as if it knew the aberrations, the
        more the higher its frequency. That share is the matrix of a draw of the object's noise,
        taken off."""
        self._turn(rotation, flip)
        self.solves += 1
        k = len(self.mean)
        sides, phases = self._transfers(coefs, model, s)
        t, root, phi, resid, rss = self._project(sides, model, s)
        weight = (k / rss).sqrt()
        # the noise of each frequency: its residual's, but no more than most frequencies' (shot
        # noise is the same at all of them; a residual above it is the model's misfit)
        objects = [phi]
        if noise:
            level = rss / (k - self.rank(model, s))
            scale = torch.minimum(level, level.median()).sqrt()
            draw = torch.randn(phi.shape + (2,), generator=self._random, device=phi.device)
            draw = torch.view_as_complex(draw * math.sqrt(0.5)) * scale[:, None]
            objects.append(torch.linalg.solve_triangular(root.mH, draw[..., None],
                                                         upper=True)[..., 0])
        matrices = []
        for p in objects:
            jac = self._jacobian(sides, phases, p, model, s) * weight[:, None, None]
            left = jac - torch.cholesky_solve(t.conj() @ jac.mT, root).mT @ t   # the object refitted
            jac, left = (torch.view_as_real(x).flatten(2) for x in (jac, left))  # (Q, 9, 2K)
            matrices.append(left @ jac.mT)
            if p is phi:
                r = torch.view_as_real(resid * weight[:, None]).flatten(1)
                grad = (jac @ r[..., None])[..., 0]
        hess = matrices[0]
        true = hess - matrices[1] if noise else hess
        if each:
            return grad.double().cpu(), true.double().cpu()
        total = (-k * torch.log(rss / self.power[s])).sum()
        out = torch.cat([total[None], grad.sum(0), hess.sum(0).flatten(),
                         true.sum(0).flatten()]).double().cpu()
        return float(out[0]), out[1:10], *out[10:].reshape(2, 9, 9)

    def refine(self, start: Solution, model: Model, s: slice = slice(None), free=ALL,
               iterations: int = 20, tol: float = 0.01, errors: bool = True) -> Solution:
        """`refining`, to the end."""
        return _drain(self.refining(start, model, s, free, iterations, tol, errors))

    def refining(self, start: Solution, model: Model, s: slice = slice(None), free=ALL,
                 iterations: int = 20, tol: float = 0.01, errors: bool = True):
        """Levenberg-Marquardt from `start` over the frequencies `s`: a generator, a solve per step,
        that returns the `Solution`, with its covariance if `errors` (two solves more). Converged
        when no term moves by `tol` rad at the edge."""
        dev = self.f.device
        mask = torch.tensor([name in free for name in ALL])
        block = lambda m: m[mask][:, mask]                                       # noqa: E731
        coefs, rotation, damping, it = start.coefs, start.rotation, 1e-3, 0
        now = self.normal(coefs, rotation, start.flip, model, s, noise=False)
        for it in range(1, iterations + 1):
            yield
            total, grad, hess, _ = now
            # damped by the curvature of each term, at least a millionth of the largest: a term
            # the scan does not hold (no curvature) would leave the system singular
            scale = hess.diagonal()[mask]
            scale = scale.clamp(min=1e-6 * float(scale.max().clamp(min=1e-30)))
            step = torch.zeros(9, dtype=torch.float64)
            solved, info = torch.linalg.solve_ex(block(hess) + damping * torch.diag(scale),
                                                 grad[mask])
            if int(info) != 0 or not bool(torch.isfinite(solved).all()):
                damping *= 8                                     # as a rejected step
                if damping > 1e5:
                    break
                continue
            step[mask] = solved
            step = (step / max(1.0, float(step.abs().max()))).to(torch.float32)
            step[8] = step[8].clamp(-MAX_TURN, MAX_TURN)
            trial = coefs + step[:8].to(dev) * self.at.unit[:8], rotation + float(step[8])
            then = self.normal(*trial, start.flip, model, s, noise=False)
            if then[0] > total - 1e-7 * abs(total):
                (coefs, rotation), now, damping = trial, then, damping * 0.2
            else:
                damping *= 8
            if float(step.abs().max()) < tol or damping > 1e5:
                break
        covariance = None
        if errors:
            yield
            covariance = yield from self._covarying(coefs, rotation, start.flip, model, s, free)
        gain = now[0] / len(self.power[s]) - self._expected(model, s)
        return Solution(coefs, rotation, start.flip, gain, covariance, start.start, it)

    def covariance(self, solution: Solution, model: Model, s: slice = slice(None),
                   free=ALL) -> torch.Tensor:
        """`covarying`, to the end."""
        return _drain(self.covarying(solution, model, s, free))

    def covarying(self, solution: Solution, model: Model, s: slice = slice(None), free=ALL):
        """(9, 9) the covariance of the terms `free` at `solution` (`SIGMA`; in Å and rad): a
        generator, a solve a step."""
        return (yield from self._covarying(solution.coefs, solution.rotation, solution.flip,
                                           model, s, free))

    def _covarying(self, coefs, rotation, flip, model, s, free):
        mask = torch.tensor([name in free for name in ALL])
        block = lambda m: m[mask][:, mask]                                       # noqa: E731
        _, _, hess, true = self.normal(coefs, rotation, flip, model, s)
        cov, index = torch.zeros(9, 9, dtype=torch.float64), mask.nonzero().squeeze(1)
        curvature = _curvature(block(hess), block(true))
        if SIGMA == "jackknife":
            yield
            part = _jackknife(curvature, *(m[:, mask] for m in self.normal(
                coefs, rotation, flip, model, s, True)), mask)
        else:
            inverse = torch.linalg.inv(curvature)
            part = inverse @ block(hess) @ inverse
        cov[index[:, None], index] = part
        unit = self.at.unit.double().cpu()
        return unit[:, None] * cov * unit

    def scan(self, c10, base, rotation: float, flip: bool, batch: int = 8) -> list[Solution]:
        """`scanning`, to the end."""
        return _drain(self.scanning(c10, base, rotation, flip, batch))

    def scanning(self, c10, base, rotation: float, flip: bool, batch: int = 8):
        """The gain at each defocus of `c10` (Å) with the other terms of `base`, on a few
        frequencies with one depth and a pure phase object: a generator, `batch` defocus values
        a step, that returns a `Solution` of each."""
        model, n = Model(absorption=False), self.at.first(SCAN_COLUMNS)
        coefs = base.repeat(len(c10), 1)
        coefs[:, 0] = torch.as_tensor(np.asarray(c10, np.float32), device=coefs.device)
        gains = []
        for c in coefs.split(batch):
            gains.append(self.gains(c, rotation, flip, model, n))
            yield
        return [Solution(c, rotation, flip, g, start=float(c[0]))
                for c, g in zip(coefs, torch.cat(gains).tolist())]

    def spacing(self) -> float:
        """The step of a scan of C10, Å: half a radian of phase between the two sides of the disk at
        the higher of the object's frequencies."""
        at = self.at
        q = torch.hypot(at.shift[..., 0], at.shift[..., 1])[at.used > 0].quantile(0.8)
        return 0.6 * at.wavelength / (math.pi * float(q) * 1.6 * at.alpha)

    def explained(self, solution: Solution, model: Model) -> tuple[float, float]:
        """The part of the signal above shot noise that the solution explains, and that signal: the
        mean over the frequencies of the logarithm of their power in units of the noise, so that a
        few Bragg spots do not decide it. The part explained is judged on the frequencies that hold
        the signal the more surely: all of them (an amorphous film's signal is spread thin), or
        those whose power stands out of the noise by `SIGNIFICANT` times its scatter, 1/√K in the
        logarithm (a crystal's few spots: the rest hold noise alone, and over all of them there
        would be next to nothing to divide by). Where neither holds it `SIGNIFICANT` times above
        the noise of their sum, there is no signal to explain: (0, 0). Of uncounted (simulated)
        data the noise is the least residual."""
        s, k = slice(None), len(self.mean)
        self._turn(solution.rotation, solution.flip)
        rss = self._project(self._transfers(solution.coefs, model, s)[0], model, s)[4]
        left, power = rss / (k - self.rank(model)), self.power / k
        least = float(left.quantile(0.1))
        noise = 1.0 if least > 0.5 else max(least, 1e-12)
        above, scatter = torch.log(power / noise), 1 / math.sqrt(k)
        held = above > SIGNIFICANT * scatter
        sure = lambda use: float(above[use].sum()) / (scatter * math.sqrt(max(int(use.sum()), 1)))  # noqa: E731
        use = max((torch.ones_like(held), held), key=sure)
        if sure(use) < SIGNIFICANT:
            return 0.0, 0.0
        part = 1 - float(torch.log(left[use] / noise).sum() / above[use].sum())
        return min(max(part, 0.0), 1.0), float(above.mean())


def _jackknife(curvature, gradients, curvatures, mask):
    """The covariance of the fitted parameters from how far each frequency alone moves them: right
    also where the frequencies scatter more than shot noise, or where few of them hold the signal.
    `curvature` of all the frequencies; `gradients` (Q, 9) and `curvatures` (Q, 9, 9), of each."""
    curvatures = curvatures[:, :, mask]
    root = torch.linalg.cholesky(curvature)
    solve = lambda b: torch.linalg.solve_triangular(root, b, upper=False)        # noqa: E731
    share = solve(solve(curvatures).mT)
    val, vec = torch.linalg.eigh((share + share.mT) / 2)
    # how far the fit moves each frequency's own gradient: by its share of the curvature (HC2;
    # at least a tenth of the curvature stays where one frequency alone holds a parameter)
    keep = (1 - val).clamp(min=0.1).sqrt()
    moved = vec @ ((vec.mT @ solve(gradients[..., None])) / keep[..., None])
    moved = torch.linalg.solve_triangular(root.mT, moved, upper=True)[..., 0]
    return moved.T @ moved


def _curvature(hess, true, floor: float = 0.02):
    """`true`, kept above `floor` of the Gauss-Newton matrix along every direction (the data hold
    next to nothing along the others)."""
    root = torch.linalg.cholesky(hess + (1e-9 * hess.diagonal().max() + 1e-12)
                                 * torch.eye(len(hess), dtype=hess.dtype, device=hess.device))
    inverse = torch.linalg.inv(root)
    val, vec = torch.linalg.eigh(inverse @ true @ inverse.T)
    side = root @ vec
    return (side * val.clamp(min=floor)) @ side.T


@dataclass
class AberrationFit:
    values: dict                 # `TERMS` in Å and rotation_deg, in the scan frame
    sigma: dict                  # standard errors (statistical: `_jackknife`)
    flip_cols: bool
    gain_per_q: float            # `Solution.gain`
    explained: float             # part of the signal above shot noise (`TransferFit.explained`)
    signal: float                # that signal
    model: Model                 # the object's unknowns
    focus: float = 0.0           # Å from the model's C10 to the values' (at one depth): take it
                                 # off to start a fit with the model from these values
    rival: dict = field(default_factory=dict)   # the best different solution: values, and the
                                                # part of the gain it reaches (`share`)
    solutions: list = field(default_factory=list)
    n_pixels: int = 0
    n_q: int = 0
    solves: int = 0              # `TransferFit.normal`s it took

    def error(self, semiangle: float, energy: float) -> dict:
        """How far off each value may be: its standard error and the model's own error, which goes
        with the part of the signal the model leaves unexplained (`MODEL_RAD`), together."""
        edge, left = _edge_phase(semiangle, energy), 1 - min(max(self.explained, 0.0), 1.0)
        return {k: math.hypot(s, (MODEL_FLOOR_RAD.get(k, 0.0) + MODEL_RAD.get(k, 0.0) * left)
                              / edge.get(k, 1.0))
                for k, s in self.sigma.items()}

    def undetermined(self, semiangle: float, energy: float) -> str:
        """The coefficient the scan does not determine, if any."""
        edge = _edge_phase(semiangle, energy)
        unsure = max(TERMS, key=lambda k: self.sigma[k] * edge[k])
        if self.sigma[unsure] * edge[unsure] < MAX_SIGMA_RAD:
            return ""
        return (f"{unsure.upper()} is undetermined: ±{self.sigma[unsure]:.0f} Å, "
                f"{self.sigma[unsure] * edge[unsure]:.1f} rad at the aperture edge")

    def reasons(self, semiangle: float, energy: float) -> list[str]:
        """Why the fit cannot be used (empty: it can)."""
        out = [r for r in (self.undetermined(semiangle, energy),) if r]
        if self.signal < MIN_SIGNAL:
            out.append("no signal above shot noise")
        elif self.explained < MIN_EXPLAINED:
            out.append(f"the model explains {100 * max(self.explained, 0.0):.0f}% of the signal "
                       f"above shot noise (valid from {100 * MIN_EXPLAINED:.0f}%): the specimen "
                       f"is too thick or too crystalline")
        if self.rival and self.rival["share"] > MAX_RIVAL:
            out.append(f"another solution (C10 {self.rival['c10']:.0f} Å) explains the scan "
                       f"{100 * self.rival['share']:.0f}% as well")
        return out


#: rad the rotation may turn in one step of a refinement (a radian, as the other terms, would let it
#: run off to another solution)
MAX_TURN = 0.05
#: the standard errors: "model" (the curvature without the object's noise, and the scatter of the
#: gradient with it), or "jackknife" (each frequency left out)
SIGMA = "jackknife"
#: a fit is valid while its standard errors are below this phase at the edge of the aperture, there
#: is this much signal, it explains this part of it, and no different solution comes this close to
#: its gain
MAX_SIGMA_RAD = 0.5
MIN_SIGNAL = 0.003
MIN_EXPLAINED = 0.2
#: times its scatter by which a frequency's power, or the signal of a set of frequencies, stands out
#: of the noise (`TransferFit.explained`)
SIGNIFICANT = 3.0
MAX_RIVAL = 0.9
#: solutions are different when C12, C21 or C23 are apart by the first (rad at the edge of the
#: aperture), or C10 or C30, which trade off against each other and the object's depth, by the second
APART_RAD = {t: 4.0 if t in ("c10", "c30") else 1.0 for t in TERMS}
#: the model's error, rad at the edge of the aperture: whatever it explains (C10: the object's
#: depth), and more the less it explains, up to the sum if it explained nothing
MODEL_FLOOR_RAD = {"c10": 0.5}
MODEL_RAD = {t: 1.5 if t in ("c10", "c30") else 0.6 for t in TERMS}


def _edge_phase(semiangle: float, energy: float) -> dict:
    """rad at the edge of the aperture per Å of each term."""
    a, k = semiangle * 1e-3, 2 * math.pi / _electron_wavelength(energy)
    order = {"c10": 2, "c12a": 2, "c12b": 2, "c30": 4}
    return {t: float(k * a ** order.get(t, 3) / order.get(t, 3)) for t in TERMS}


def _same(at: ScanFrequencies, a: Solution, b: Solution) -> bool:
    """Whether two solutions agree (`APART_RAD`)."""
    turned = abs(math.remainder(a.rotation - b.rotation, 2 * math.pi)) < math.radians(3)
    apart = ((a.coefs - b.coefs) / at.unit[:8]).abs().tolist()
    return a.flip == b.flip and turned and all(d < m for d, m in zip(apart, APART_RAD.values()))


def as_solution(fit: TransferFit, start: dict) -> Solution:
    """Known values (`TERMS` in Å, `rotation_deg`, `flip_cols`; what is left out is 0)."""
    coefs = torch.tensor([float(start.get(k, 0.0)) for k in TERMS], device=fit.f.device,
                         dtype=torch.float32)
    return Solution(coefs, math.radians(start.get("rotation_deg", 0.0)),
                    bool(start.get("flip_cols", False)), 0.0)


def models(at: ScanFrequencies, depths=DEPTHS) -> list[Model]:
    """The object models a fit chooses from, the fewest unknowns first: a pure phase object, then
    phase and absorption at each of `depths` (depths of field)."""
    return [Model(absorption=False)] + [Model(depth=d * at.depth_of_field) for d in depths]


def _drain(steps):
    """What a generator returns, run to its end."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def choosing(fit: TransferFit, start: Solution, candidates, free=ALL, s: slice = slice(None),
             done: dict | None = None):
    """The model, and the solution refined with it on the frequencies `s`, that explains the most:
    more unknowns only where they gain more than twice the noise of the gain. A generator, a solve
    a step; `done` holds models already refined from `start`."""
    done = done or {}
    model = candidates[0]
    best = done.get(model) or (yield from fit.refining(start, model, s, free, errors=False))
    for m in candidates[1:]:
        trial = done.get(m) or (yield from fit.refining(best, m, s, free, errors=False))
        more = float((fit.rank(m, s) - fit.rank(model, s)).float().mean())
        if trial.gain > best.gain + 2 * math.sqrt(max(more, 0.0) / len(fit.rank(m, s))):
            model, best = m, trial
    return model, best


def fit_aberrations(spectra: Spectra, start: dict | None = None, **options) -> AberrationFit:
    """`fitting`, to the end."""
    return _drain(fitting(spectra, start, **options))


def fitting(spectra: Spectra, start: dict | None = None, *, c10_range: float = 1200.0, rotations=(0.0,), flips=(False,), free=ALL,
            depths=DEPTHS, keep: int = 6, model: Model | None = None):
    """Fit the transfers: a generator, a solve (a few milliseconds on a GPU) a step, that returns
    the `AberrationFit`.

    - `start` (`as_solution`'s values): refined with each of the models (`models`, `choosing`),
      or with `model` alone, as when following a scan from its last fit.
    - else: C10 is scanned over ±`c10_range` Å at each of `rotations` (rad; the first tells the
      two twins of a solution apart, `Solution.towards`) and `flips`, with one depth and a pure
      phase object, and the best few starts refined (quadratic terms, then all).

    Without `start`, the best two solutions are refined with absorption, and so is the best one's
    `mirror`: one of those that reaches `MAX_RIVAL` of its gain makes the fit not valid
    (`AberrationFit.reasons`)."""
    fit, at = TransferFit(spectra), spectra.at
    found: list[Solution] = []
    rival: dict = {}
    first, n = Model(absorption=False), slice(0, at.first(COARSE_COLUMNS))
    quadratic = tuple(k for k in QUADRATIC if k in free)
    if start is not None:
        best = as_solution(fit, start)
    else:
        step, zero = fit.spacing(), torch.zeros(8, device=at.device)
        c10 = np.arange(-int(c10_range / step), int(c10_range / step) + 1) * step
        looked = []
        for flip in flips:
            for turn in rotations:
                looked += yield from fit.scanning(c10, zero, turn, flip)
        looked.sort(key=lambda s: -s.gain)
        starts: list[Solution] = []
        for s in looked:
            if all(abs(s.start - o.start) > 3 * step or s.flip != o.flip
                   or math.cos(s.rotation - o.rotation) < 0.8 for o in starts):
                starts.append(s)
            if len(starts) == keep:
                break
        refined = []
        for s in starts:
            refined.append((yield from fit.refining(s, first, n, quadratic, 8, 0.03,
                                                    errors=False)))
        coarse = []
        for s in sorted(refined, key=lambda s: -s.gain)[:4]:
            coarse.append((yield from fit.refining(s, first, n, free, 12, 0.03,
                                                   errors=False)).towards(rotations[0]))
        coarse.sort(key=lambda s: -s.gain)
        for s in coarse:
            if not any(_same(at, s, o) for o in found):
                found.append(s)
        refined = []
        for s in found[:2]:
            refined.append((yield from fit.refining(s, Model(), free=free, errors=False)))
        refined.sort(key=lambda s: -s.gain)
        best = refined[0]
        refined.append((yield from fit.refining(best.mirror(), Model(), free=free, iterations=8,
                                                tol=0.03, errors=False)))
        found = sorted(refined, key=lambda s: -s.gain)
        best = found[0]
        rivals = [s for s in found[1:] if not _same(at, s, best)]
        if rivals and best.gain > 0:
            rival = {**rivals[0].values(), "flip_cols": rivals[0].flip,
                     "share": rivals[0].gain / best.gain}
    if model is None:
        done = {Model(): best} if start is None else {}
        model, best = yield from choosing(fit, best, models(at, depths), free, slice(None), done)
    best = yield from fit.refining(best, model, free=free)
    yield
    explained, signal = fit.explained(best, model)
    values, sigma, focus = best.values(), best.sigma(), 0.0
    if model.depth and "c10" in free:
        # C10 at one depth, the rest held: a thin object lies wholly at one of the pair's two
        # depths, which puts C10 off by the depth; a thick one is refocused about its middle
        # (its error that of the one-depth model, all terms free)
        one = yield from fit.refining(best, Model(), free=("c10",), errors=False)
        focus = float(one.coefs[0] - best.coefs[0])
        yield
        one = replace(one, covariance=(yield from fit.covarying(one, Model(), free=free)))
        values["c10"], sigma["c10"] = values["c10"] + focus, one.sigma()["c10"]
    return AberrationFit(
        values=values, sigma=sigma, flip_cols=best.flip, gain_per_q=best.gain,
        explained=explained, signal=signal, model=model, focus=focus, rival=rival,
        solutions=[(s.start, s.gain, s.values()) for s in found],
        n_pixels=len(fit.mean), n_q=len(at), solves=fit.solves)
