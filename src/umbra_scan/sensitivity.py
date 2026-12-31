"""Phase 1 controls. Uses candidates on shadow-untouched plates only.

    python -m umbra_scan.sensitivity calibration|false_shadows|injections
"""
from __future__ import annotations

import multiprocessing as mp
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import kstest

from . import analysis as A, data, geometry as g

SEED = 20261231
N_NULL = 20_000
PHIS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70)
INJ_ALTS = (10_000, 15_000, 20_000, 22_500, 25_000, 30_000, 35_793, "mix")
N_EXP = 1000
LOO_P = 0.05          # every leave-one-plate-out global p must stay below this
OUT = data.ROOT / "results"
S = {}                # shared with forked workers


def setup(source="hill"):
    plates, cat = data.load_plates(), data.load_catalog()
    t = A.ever_touched(plates)
    tn, dn = plates.index[t], plates.index[~t]
    C = A.cell_counts(cat, dn, tn)
    q = A.density_map(C)
    F = A.shapes(plates[t], plates.loc[t, f"mid_{source}"].values)
    cov = A.covariates(plates)
    return dict(plates=plates, t=t, C=C, N=C.sum(1), q=q, F=F, cov=cov, sh=A.ShapeSet(F, q))


def summarise(p):
    p = np.asarray(p)
    return dict(n=len(p), frac_p_lt_0_01=(p < 0.01).mean(), frac_p_lt_0_05=(p < 0.05).mean(),
                frac_p_lt_0_5=(p < 0.5).mean(), ks_p=kstest(p, "uniform").pvalue)


# ---------------------------------------------------------------- calibration
def _split(i):
    """Pseudo-data from one half of the untouched plates; map, dispersion and
    null from the other half, so the check is not circular."""
    s, rng = S, np.random.default_rng([SEED, 1, i])
    perm = rng.permutation(len(s["C"]))
    a, b = perm[: len(perm) // 2], perm[len(perm) // 2:]
    q = A.density_map(s["C"][b])
    sh = A.ShapeSet(s["F"], q)
    cov, t = s["cov"], s["t"]
    Ob, Nb = sh.observed(s["C"][b]), s["N"][b]
    DK = A.fit_overdispersion(sh, s["C"][b], Ob)
    k = A.K_DONORS // 2
    n = A.Replicas(sh, Ob, Nb, A.donor_lists(cov[t], cov[~t][b], k), DK, N_NULL, [SEED, 2, i])
    o = A.Replicas(sh, sh.observed(s["C"][a]), s["N"][a],
                   A.donor_lists(cov[t], cov[~t][a], k), DK, 250, [SEED, 3, i])
    Zn, Rn, Zo, Ro = n.Z(), n.R(), o.Z(), o.R()
    nz, nr = A.Null(Zn), A.Null(Rn)
    loc = nz.local_p(Zo)
    h = [int(np.argmin(abs(A.ALTITUDES - x))) for x in (22_500, 35_793)]
    return pd.DataFrame(dict(split=i, p_global=nz.global_p(Zo), plainR_global=nr.global_p(Ro),
                             p_22500=loc[:, h[0]], p_35793=loc[:, h[1]]))


def calibration():
    S.update(setup())
    with mp.get_context("fork").Pool(12) as pool:
        d = pd.concat(pool.map(_split, range(40), chunksize=1))
    d.to_csv(OUT / "calibration_pvalues.csv", index=False, float_format="%.5g")
    out = pd.DataFrame({c: summarise(d[c]) for c in d.columns[1:]}).T
    by = d.groupby("split")
    out["sd_between_splits_0_05"] = [by[c].apply(lambda x: (x < 0.05).mean()).std() for c in out.index]
    out["se_0_05"] = out.sd_between_splits_0_05 / np.sqrt(d.split.nunique())
    out.to_csv(OUT / "calibration.csv", index_label="test")
    print(out.round(4).to_string())


# -------------------------------------------------------------- false shadows
def ecliptic_rotation(dlon, dlat, sun):
    """Rotation moving the antisolar point by dlon along and dlat across the ecliptic."""
    eps = np.radians(23.4457)
    pole = np.array([0, -np.sin(eps), np.cos(eps)])

    def rot(axis, deg):
        axis = axis / np.linalg.norm(axis)
        th = np.radians(deg)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

    anti = -sun / np.linalg.norm(sun)
    # rotating about (anti x pole) moves the antisolar point toward the pole
    return rot(pole, dlon) @ rot(np.cross(anti, pole), dlat)


FALSE_SHIFTS = [(s * d, 0) for d in (20, 30, 40, 50, 60, 75, 90) for s in (-1, 1)] + \
               [(d, lat) for lat in (25, 40, 60) for d in (-40, 0, 40)]


def _false(args):
    i, (dlon, dlat) = args
    s = S
    pl = s["plates"][~s["t"]]
    mids = pl.mid_hill.values
    xi, eta = A.cell_grid()
    F = np.stack([g.shadow_fraction(
        g.sky_from_tangent(xi, eta, p.ra_c, p.dec_c), m, p.exp, A.ALTITUDES, A.N_INSTANTS,
        sun_transform=ecliptic_rotation(dlon, dlat, g.sun_position(m))).astype(np.float32)
        for p, m in zip(pl.itertuples(), mids)])
    hit = np.flatnonzero((F > 0).any((1, 2)))
    if len(hit) < 5:
        return None
    # The map must not use the tested plates, as in the real analysis.
    rest = np.setdiff1d(np.arange(len(pl)), hit)
    if len(rest) < 100:
        rest = np.arange(len(pl))
    q = A.density_map(s["C"][rest])
    sh = A.ShapeSet(F[hit], q)
    C, N = s["C"], s["N"]
    O = sh.observed(C)
    DK = A.fit_overdispersion(sh, C[rest], O[:, :, rest])
    cov = s["cov"][~s["t"]]
    L = rest[A.donor_lists(cov[hit], cov[rest])]
    Z = A.Replicas(sh, O, N, L, DK, N_NULL, [SEED, 4, i]).Z()
    own = O[np.arange(len(hit)), :, hit]
    z, r = A.statistic(own, N[hit][:, None], sh.e, sh.s, DK)
    n = A.Null(Z)
    loc = n.local_p(z)[0]
    j = int(loc.argmin())
    h = [int(np.argmin(abs(A.ALTITUDES - x))) for x in (22_500, 35_793)]
    return dict(dlon=dlon, dlat=dlat, plates=len(hit), donors=len(rest), p_global=n.global_p(z)[0],
                best_altitude_km=A.ALTITUDES[j], best_ratio=r[j],
                ratio_22500=r[h[0]], p_22500=loc[h[0]], ratio_35793=r[h[1]], p_35793=loc[h[1]])


def false_shadows():
    S.update(setup())
    with mp.get_context("fork").Pool(12) as pool:
        d = pd.DataFrame([x for x in pool.imap(_false, enumerate(FALSE_SHIFTS)) if x])
    d.to_csv(OUT / "false_shadows.csv", index=False, float_format="%.5g")
    print(d.round(4).to_string(index=False))
    print(summarise(d.p_global))


# ----------------------------------------------------------------- injections
def inject(rng, Fc, N, phi, alt, cdf):
    """Add flashes so they are a fraction phi of the pre-mask total, then remove
    each with probability equal to its shadow fraction. Returns dO, dN.
    ``Fc`` is the shape array ordered (plates, cells, altitudes)."""
    P, _, H = Fc.shape
    n = rng.poisson(N * phi / (1 - phi))
    p = np.repeat(np.arange(P), n)
    cell = np.minimum(np.searchsorted(cdf, rng.random(len(p))), A.NC2 - 1)
    if alt == "mix":
        hh = np.abs(A.ALTITUDES[:, None] - rng.uniform(20_000, 35_000, len(p))).argmin(0)
    else:
        hh = np.full(len(p), int(np.argmin(abs(A.ALTITUDES - alt))))
    keep = rng.random(len(p)) >= Fc[p, cell, hh]
    p, cell = p[keep], cell[keep]
    dN = np.bincount(p, minlength=P)
    # p is sorted, so each plate's flashes form one contiguous block
    M = csr_matrix((np.ones(len(p), np.float32), np.arange(len(p)), np.r_[0, dN.cumsum()]), shape=(P, len(p)))
    return M @ Fc[p, cell], dN


def prepare_injections(s, n_null=N_NULL):
    s["O"] = s["sh"].observed(s["C"])
    s["DK"] = A.fit_overdispersion(s["sh"], s["C"], s["O"])
    s["L"] = A.donor_lists(s["cov"][s["t"]], s["cov"][~s["t"]])
    rep = A.Replicas(s["sh"], s["O"], s["N"], s["L"], s["DK"], n_null, [SEED, 5])
    s["null"], s["nullR"] = A.Null(rep.Z()), A.Null(rep.R())
    s["cdf"] = np.cumsum(s["q"])
    s["loo"] = loo_nulls(s["sh"], rep, 5000)


def loo_nulls(sh, rep, n):
    """A null for each informative plate left out."""
    return {int(p): A.Null(rep.Z_without(p, n)) for p in np.flatnonzero((sh.s > 0.01).any(1))}


def loo_global(sh, loo, DK, O, N):
    """Nominal global p with each informative plate removed."""
    num, a2 = A.terms(O, N[:, None], sh.e, sh.s, DK)
    sn, sa = num.sum(0), a2.sum(0)
    return {p: null.global_p(A.combine(sn - num[p], sa - a2[p]))[0] for p, null in loo.items()}


def _inj(args):
    i, alt, phi, n_exp = args
    s, sh = S, S["sh"]
    rng = np.random.default_rng([SEED, 7, i])
    h0 = [int(np.argmin(abs(A.ALTITUDES - x))) for x in (22_500, 35_793)]
    pp = np.arange(sh.P)
    rec = []
    for _ in range(n_exp):
        d = s["L"][pp, rng.integers(s["L"].shape[1], size=sh.P)]
        N, O = s["N"][d], s["O"][pp, :, d]
        if phi > 0:
            dO, dN = inject(rng, s["Fc"], N, phi, alt, s["cdf"])
            O, N = O + dO, N + dN
        z, r = A.statistic(O, N[:, None], sh.e, sh.s, s["DK"])
        loc = s["null"].local_p(z)[0]
        pg = s["null"].global_p(z)[0]
        pg = s["cal"](pg)
        full = pg < 0.01 and max(s["cal"](p) for p in loo_global(sh, s["loo"], s["DK"], O, N).values()) < LOO_P
        rec.append((pg, s["nullR"].global_p(r)[0], loc[h0[0]], loc[h0[1]], full, A.ALTITUDES[loc.argmin()]))
    r = np.array(rec, float)
    return dict(true_altitude=alt, flash_fraction=phi, n=n_exp,
                power_global_0_01=(r[:, 0] < 0.01).mean(), power_global_0_05=(r[:, 0] < 0.05).mean(),
                power_full_rule=r[:, 4].mean(), power_plain_R_0_01=(r[:, 1] < 0.01).mean(),
                power_fixed22500_0_01=(r[:, 2] < 0.01).mean(), power_fixed35793_0_01=(r[:, 3] < 0.01).mean(),
                median_best_altitude=np.median(r[:, 5]))


def injections():
    S.update(setup())
    S["Fc"] = np.ascontiguousarray(np.asarray(S["F"]).transpose(0, 2, 1))
    prepare_injections(S)
    S["cal"] = A.Calibration()
    print("D, K =", S["DK"], " informative plates:", len(S["loo"]), flush=True)
    jobs = [(a, p) for a in INJ_ALTS for p in PHIS if p > 0] + [("none", 0.0)]
    reps = 5
    tasks = [(i, a, p, N_EXP // reps) for i, (a, p) in enumerate(j for j in jobs for _ in range(reps))]
    with mp.get_context("fork").Pool(12) as pool:
        d = pd.DataFrame(pool.map(_inj, tasks, chunksize=1))
    d = d.groupby(["true_altitude", "flash_fraction"], sort=False).mean().reset_index()
    d["n"] = N_EXP
    d.to_csv(OUT / "injections.csv", index=False, float_format="%.4g")
    print(d.to_string(index=False))


# --------------------------------------------------------------- upper limits
UL_PHIS = np.r_[0, 0.02, 0.05, np.arange(0.1, 0.96, 0.05)]


def limit_samples(s, h, n=1000):
    """Z(h) for flashes at altitude index h, for each fraction in UL_PHIS.

    Given the number of surviving flashes on a plate, their summed shadow
    weight is drawn from a normal with the exact mean and variance.
    """
    sh, q = s["sh"], s["q"]
    f = np.asarray(s["F"][:, h], float)
    live = f @ -q + 1
    mu = ((1 - f) * f) @ q / live.clip(1e-9)
    var = (((1 - f) * f * f) @ q / live.clip(1e-9) - mu ** 2).clip(0)
    rng = np.random.default_rng([SEED, 8, h])
    out, pp = [], np.arange(sh.P)
    for phi in UL_PHIS:
        d = s["L"][pp, rng.integers(s["L"].shape[1], size=(n, sh.P))]
        N, O = s["N"][d], s["O"][pp, h, d]
        dN = rng.poisson(N * phi / (1 - phi) * live)
        dO = np.clip(rng.normal(dN * mu, np.sqrt(dN * var)), 0, dN)
        out.append(A.statistic(O + dO, N + dN, sh.e[:, h], sh.s[:, h], s["DK"], axis=1)[0])
    return np.array(out)


def upper_limit(samples, z_obs, cl=0.95):
    """Smallest fraction excluded at ``cl``; NaN if none in the grid is.

    phi is excluded when a deficit as weak as observed has probability < 1 - cl.
    """
    tail = np.minimum.accumulate((samples >= z_obs).mean(1))
    if tail[-1] >= 1 - cl:
        return np.nan
    i = int(np.argmax(tail < 1 - cl))
    if i == 0:
        return 0.0
    t0, t1 = tail[i - 1], tail[i]
    return float(UL_PHIS[i - 1] + (t0 - (1 - cl)) / (t0 - t1) * (UL_PHIS[i] - UL_PHIS[i - 1]))


def _expected_limit(h):
    x = limit_samples(S, h)
    return dict(altitude_km=int(A.ALTITUDES[h]), informative_plates=int((S["sh"].s[:, h] > 0.01).sum()),
                expected_limit_95=upper_limit(x, np.median(x[0])),
                limit_if_1sigma_deficit=upper_limit(x, np.quantile(x[0], 0.16)),
                limit_if_1sigma_excess=upper_limit(x, np.quantile(x[0], 0.84)))


def limits():
    S.update(setup())
    prepare_injections(S, 5000)
    with mp.get_context("fork").Pool(12) as pool:
        d = pd.DataFrame(pool.map(_expected_limit, range(len(A.ALTITUDES))))
    d.to_csv(OUT / "expected_limits.csv", index=False, float_format="%.4g")
    print(d.iloc[::6].to_string(index=False))


if __name__ == "__main__":
    {"calibration": calibration, "false_shadows": false_shadows,
     "injections": injections, "limits": limits}[sys.argv[1]]()
