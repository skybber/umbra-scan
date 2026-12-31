"""Statistic, donor-based null distribution and blinding guard.

Everything is reduced to counts on 60 x 60 cells of 0.1 deg in the plate frame.
For shadow shape (p, h) with cell fractions f, a plate with cell counts C and
total N, and the normal distribution of candidates q (sum 1):

    O = sum(C f),   E = N sum(q f),   U = O - E,   s = Var_q(f).

If a fraction phi of candidates are flashes that cannot occur in shadow, then
to first order E[U] = -phi N s, so (O - E) is also the score for phi.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from . import data, geometry as g

NCELL, NC2 = 60, 3600
ALTITUDES = np.unique(np.r_[np.arange(5000, 35501, 500), np.arange(18000, 27001, 250), 35793]).astype(float)
N_INSTANTS = 45
TIME_MARGIN_MIN = 5.0
MAP_SMOOTH_CELLS, MAP_CAP = 3.0, 200
K_DONORS = 60
CLIP = 1.5
CACHE = data.ROOT / "data" / "interim"


class BlindingError(RuntimeError):
    pass


def cell_grid():
    c = (np.arange(NCELL) + 0.5) * 0.1 - 3.0
    xi, eta = np.meshgrid(c, c)
    return xi.ravel(), eta.ravel()


def _shape(args):
    ra, dec, mid, exp, rot = args
    xi, eta = cell_grid()
    return g.shadow_fraction(g.sky_from_tangent(xi, eta, ra, dec), mid, exp, ALTITUDES,
                             N_INSTANTS, sun_transform=rot).astype(np.float32)


def shapes(plates, mids, rot=None, cache=True):
    """Shadow fractions, (plates, altitudes, cells); cached by input hash."""
    args = [(r, d, np.datetime64(m, "ns"), e, rot)
            for r, d, m, e in zip(plates.ra_c, plates.dec_c, mids, plates.exp)]
    if not cache:
        return np.stack([_shape(a) for a in args])
    h = hashlib.sha256(repr((args if rot is None else [(a[:4], np.asarray(rot).tolist()) for a in args],
                             ALTITUDES.tolist(), N_INSTANTS)).encode())
    path = CACHE / f"shapes_{h.hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    with ProcessPoolExecutor(12) as pool:
        out = np.stack(list(pool.map(_shape, args, chunksize=8)))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, out)
    os.replace(tmp, path)
    return out


def ever_touched(plates):
    """Plates with any shadow at any altitude, either time source, +/- 5 min."""
    t = np.zeros(len(plates), bool)
    for src in data.TIME_SOURCES:
        for dt in (-TIME_MARGIN_MIN, 0.0, TIME_MARGIN_MIN):
            m = plates[f"mid_{src}"] + pd.to_timedelta(dt, unit="min")
            t |= (shapes(plates, m.values) > 0).any((1, 2))
    return t


def cell_counts(cat, plate_names, touched_names, unblind=False):
    """Candidate counts per cell. Refuses touched plates unless unblinded."""
    sealed = set(plate_names) & set(touched_names)
    if sealed and not unblind:
        raise BlindingError(f"{len(sealed)} shadow-touched plates requested without --unblind")
    c = cat[cat.on_plate & cat.plate.isin(plate_names)]
    ix = np.clip(((c.xi + 3) / 0.1).astype(int), 0, NCELL - 1)
    iy = np.clip(((c.eta + 3) / 0.1).astype(int), 0, NCELL - 1)
    row = pd.Series(np.arange(len(plate_names)), index=plate_names).loc[c.plate].values
    out = np.zeros((len(plate_names), NC2), np.float32)
    np.add.at(out, (row, iy * NCELL + ix), 1)
    return out


def density_map(counts):
    """Normal candidate distribution over the plate; busy plates are capped."""
    n = counts.sum(1)
    w = np.where(n > 0, np.minimum(n, MAP_CAP) / np.maximum(n, 1), 0)
    m = gaussian_filter((w @ counts).reshape(NCELL, NCELL).astype(float), MAP_SMOOTH_CELLS, mode="nearest").ravel()
    return m / m.sum()


def covariates(plates):
    """Donor-matching properties that a shadow cannot influence."""
    from astropy.coordinates import SkyCoord
    b = SkyCoord(plates.ra_c.values, plates.dec_c.values, unit="deg").galactic.b.deg
    x = np.c_[plates.dec_c, np.abs(b), plates.exp, plates.mid_hill.astype("int64") / 3.156e16]
    return (x - x.mean(0)) / x.std(0)


def donor_lists(cov_targets, cov_donors, k=K_DONORS, exclude=None):
    d = ((cov_targets[:, None] - cov_donors[None]) ** 2).sum(-1)
    if exclude is not None:
        d[exclude] = np.inf
    return np.argsort(d, axis=1, kind="stable")[:, :k]


class ShapeSet:
    """Shadow shapes of the target plates plus what the statistic needs."""

    def __init__(self, F, q):
        self.F = np.asarray(F, np.float32)            # (P, H, cells)
        self.e = self.F @ q.astype(np.float32)        # expected fraction
        self.s = np.maximum((self.F ** 2) @ q.astype(np.float32) - self.e ** 2, 0)
        self.P, self.H = self.e.shape

    def observed(self, C):
        """Shadow-weighted count for every shape on every row of C: (P, H, D)."""
        return (self.F.reshape(-1, NC2) @ np.asarray(C, np.float32).T).reshape(self.P, self.H, -1)

    def observed_own(self, C):
        """Row p of C under shape p: (P, H)."""
        return np.einsum("phc,pc->ph", self.F, np.asarray(C, np.float32), optimize=True)


def fit_overdispersion(sh, C, O=None):
    """Var(U) = s N (D + K N), fitted on donors (all shapes with s > 0.01)."""
    N = C.sum(1)
    O = sh.observed(C) if O is None else O
    ok = sh.s > 0.01
    good = N >= 5
    y = ((O[ok][:, good] - sh.e[ok][:, None] * N[good]) ** 2 / (sh.s[ok][:, None] * N[good])).mean(0)
    x, D, K = N[good], 1.0, 0.01
    for _ in range(50):
        w = 1 / (D + K * x)
        A = np.c_[np.ones_like(x), x] * w[:, None]
        D, K = np.maximum(np.linalg.lstsq(A, y * w, rcond=None)[0], [1.0, 1e-5])
    return float(D), float(K)


def terms(O, N, e, s, DK, clip=None):
    """Per-plate numerator and squared weight of the clipped score.

    U = O - N e has variance V = s N (D + K N) and standard score z = U/sqrt(V).
    The optimal weight on z for a common flash fraction is a = sqrt(s N/(D + K N)).
    Scores are clipped at +/- ``clip`` so that no single plate can decide the result.
    """
    clip = CLIP if clip is None else clip
    d = DK[0] + DK[1] * N
    a2 = s * N / d
    z = np.where(a2 > 0, (O - N * e) / np.sqrt(np.maximum(s * N * d, 1e-12)), 0)
    return np.sqrt(a2) * np.clip(z, -clip, clip), a2


def combine(num, a2):
    """Combined score; exactly 0 where no plate carries information."""
    return np.where(a2 > 1e-9, num / np.sqrt(np.maximum(a2, 1e-9)), 0.0)


def statistic(O, N, e, s, DK, axis=0, clip=None):
    """Returns (Z, R): robust weighted score (negative = deficit) and the plain
    observed/expected ratio, which is descriptive only."""
    num, a2 = terms(O, N, e, s, DK, clip)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = O.sum(axis) / (N * e).sum(axis)
    return combine(num.sum(axis), a2.sum(axis)), R


class Replicas:
    """Null replicas: every target plate's shadow is laid on one random donor.

    The same donor serves all altitudes, preserving correlation between them,
    and the same replicas serve the full and leave-one-out statistics.
    """

    def __init__(self, sh, O_table, N_donor, donors, DK, n_rep, seed, clip=None):
        rng = np.random.default_rng(seed)
        D = len(N_donor)
        T = O_table.transpose(0, 2, 1)                    # (P, D, H)
        num, a2 = terms(T, N_donor[None, :, None], sh.e[:, None], sh.s[:, None], DK, clip)
        self.num, self.a2 = num.reshape(-1, sh.H).astype(np.float32), a2.reshape(-1, sh.H).astype(np.float32)
        self.O = T.reshape(-1, sh.H)
        self.E = (N_donor[None, :, None] * sh.e[:, None]).reshape(-1, sh.H)
        p = np.arange(sh.P)
        self.flat = donors[p, rng.integers(donors.shape[1], size=(n_rep, sh.P))] + p * D
        self.M = csr_matrix((np.ones(self.flat.size, np.float32), self.flat.ravel(),
                             np.arange(n_rep + 1) * sh.P), shape=(n_rep, sh.P * D))
        self.sum_num, self.sum_a2 = self.M @ self.num, self.M @ self.a2

    def Z(self):
        return combine(self.sum_num, self.sum_a2)

    def R(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.M @ self.O) / (self.M @ self.E)

    def Z_without(self, p, n=None):
        k = self.flat[:n, p]
        return combine(self.sum_num[:n] - self.num[k], self.sum_a2[:n] - self.a2[k])


class Null:
    """Local p-values from ranks; global p from the smallest local p."""

    def __init__(self, Z):
        self.Z = np.nan_to_num(Z, nan=0.0)
        self.sorted = np.sort(self.Z, axis=0)
        self.n = len(Z)
        self.min_sorted = np.sort(self.local_p(self.Z, member=True).min(1))

    def local_p(self, z, member=False):
        z = np.nan_to_num(np.atleast_2d(z), nan=0.0)
        k = np.stack([np.searchsorted(self.sorted[:, h], z[:, h], side="right") for h in range(z.shape[1])], 1)
        return k / self.n if member else (k + 1) / (self.n + 1)

    def global_p(self, z):
        k = np.searchsorted(self.min_sorted, self.local_p(z).min(1), side="right")
        return (k + 1) / (self.n + 1)


class Calibration:
    """Maps nominal p-values to the false-alarm rate measured on signal-free
    pseudo-data (results/calibration_pvalues.csv, fixed before unblinding)."""

    def __init__(self, path=None):
        d = pd.read_csv(path or data.ROOT / "results" / "calibration_pvalues.csv")
        self.t = {c: np.sort(d[c].values) for c in d.columns if c.startswith("p_")}

    def __call__(self, p, test="p_global"):
        t = self.t[test]
        cal = (np.searchsorted(t, np.asarray(p) * (1 + 1e-6), side="right") + 1) / (len(t) + 1)
        return np.maximum(cal, p)                          # never more significant than nominal
