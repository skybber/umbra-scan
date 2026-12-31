"""EXPLORATORY, added after an external review: checks of its objections.

    python -m umbra_scan.review_checks variants|coverage|loo
"""
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from . import analysis as A, compare_hill as H, data, run, sensitivity as S

SEED = S.SEED
G = {}


def base(centres):
    plates, cat = data.load_plates(), data.load_catalog().drop(columns="prob")
    if centres == "control":
        plates = H.control_centres(plates)
        cat = H.recentre(cat, plates)
    t = A.ever_touched(plates)
    C = A.cell_counts(cat, plates.index[~t], plates.index[t])
    F = np.asarray(A.shapes(plates[t], plates.mid_hill[t].values))
    return dict(plates=plates, cat=cat, t=t, C=C, N=C.sum(1), F=F, cov=A.covariates(plates))


def held_out(args):
    """Nominal global p of signal-free pseudo-data drawn from donors that the map,
    dispersion and null never saw. ``pool`` is the share of donors behind the null."""
    centres, pool, k, clip, i = args
    b = G[centres]
    rng = np.random.default_rng([SEED, 60, i])
    perm = rng.permutation(len(b["C"]))
    n = int(round(pool * len(perm)))
    use, out = perm[:n], perm[n:]
    q = A.density_map(b["C"][use])
    sh = A.ShapeSet(b["F"], q)
    O = sh.observed(b["C"][use])
    DK = A.fit_overdispersion(sh, b["C"][use], O)
    cov, t = b["cov"], b["t"]
    kk = min(int(round(k * pool)), len(use))
    null = A.Null(A.Replicas(sh, O, b["N"][use], A.donor_lists(cov[t], cov[~t][use], kk), DK, 10_000, [SEED, 61, i], clip).Z())
    ko = max(int(round(min(k, len(perm)) * (1 - pool))), 8)
    z = A.Replicas(sh, sh.observed(b["C"][out]), b["N"][out], A.donor_lists(cov[t], cov[~t][out], ko), DK, 250, [SEED, 62, i], clip).Z()
    return null.global_p(z)


VARIANTS = [("header", 60, 1.5), ("header", 60, 3.0), ("header", 60, np.inf), ("header", 474, 1.5), ("header", 474, np.inf),
            ("control", 60, 1.5), ("control", 60, 3.0), ("control", 60, np.inf), ("control", 474, 1.5)]


def variants():
    for c in ("header", "control"):
        G[c] = base(c)
    jobs = [(c, .5, k, cl, i) for c, k, cl in VARIANTS for i in range(40)]
    # does the calibration depend on the size of the donor pool? (plan's settings)
    pools = [(c, f, 60, 1.5, i) for c in ("header", "control") for f in (.7, .85) for i in range(60)]
    with mp.get_context("fork").Pool(16) as pool:
        cal = pool.map(held_out, jobs + pools, chunksize=2)
    cal = dict(zip(jobs + pools, cal))
    real = {}
    for c, k, cl in VARIANTS:
        A.CLIP = cl
        A.donor_lists.__defaults__ = (k, None)      # the default is bound when the function is defined
        b = G[c]
        a = run.Analysis(b, b["plates"].mid_hill[b["t"]].values, b["cat"], True, 50_000, [SEED, 63], None)
        real[c, k, cl] = a.p_global, A.ALTITUDES[a.p_local.argmin()]
    rows = []
    for (c, k, cl), (p, alt) in real.items():
        for f, m in ((.5, 40), (.7, 60), (.85, 60)):
            if (c, f, k, cl, 0) not in cal:
                continue
            by = np.array([(cal[c, f, k, cl, i] <= p).mean() for i in range(m)])
            al = np.concatenate([cal[c, f, k, cl, i] for i in range(m)])
            rows.append(dict(centres=c, donors_nearest=k, clip=cl, best_altitude_km=alt, nominal_p=p, null_pool=f, calibrated_p=by.mean(),
                             se=by.std(ddof=1) / np.sqrt(m), false_alarm_at_0_01=(al < .01).mean(), false_alarm_at_0_05=(al < .05).mean()))
    d = pd.DataFrame(rows)
    d.to_csv(data.ROOT / "results" / "review_variants.csv", index=False, float_format="%.4g")
    print(d.round(4).to_string(index=False))


def _cover(args):
    h, phi, i = args
    s = G["s"]
    rng = np.random.default_rng([SEED, 64, h, i, int(phi * 100)])
    pp, sh, z = np.arange(s["sh"].P), s["sh"], []
    for _ in range(100):
        d = s["L"][pp, rng.integers(s["L"].shape[1], size=sh.P)]
        dO, dN = S.inject(rng, s["Fc"], s["N"][d], phi, A.ALTITUDES[h], s["cdf"])
        z.append(A.statistic(s["O"][pp, h, d] + dO[:, h], s["N"][d] + dN, sh.e[:, h], sh.s[:, h], s["DK"])[0])
    x = G["x"][h]
    floor = S.upper_limit(x, np.quantile(x[0], .84))
    ul = np.array([S.upper_limit(x, v) for v in z])
    ul = np.where(np.isnan(ul), 1, np.maximum(ul, floor))
    return h, phi, (ul >= phi).mean()


def coverage():
    """Share of trials whose 95% limit is at or above the injected fraction, with
    flashes placed one by one instead of the normal approximation."""
    s = S.setup()
    S.prepare_injections(s, 5000)
    s["Fc"] = np.ascontiguousarray(np.asarray(s["F"]).transpose(0, 2, 1))
    hs = [int(np.argmin(abs(A.ALTITUDES - a))) for a in (7000, 11_000, 22_500, 35_793)]
    G.update(s=s, x={h: S.limit_samples(s, h, 4000) for h in hs})
    with mp.get_context("fork").Pool(10) as pool:
        d = pd.DataFrame(pool.map(_cover, [(h, f, i) for h in hs for f in (.1, .2, .3, .5) for i in range(5)], chunksize=1),
                         columns=["h", "flash_fraction", "coverage"])
    d["altitude_km"] = A.ALTITUDES[d.h]
    d = d.groupby(["altitude_km", "flash_fraction"]).coverage.mean().reset_index()
    d.to_csv(data.ROOT / "results" / "review_coverage.csv", index=False, float_format="%.4g")
    print(d.pivot(index="altitude_km", columns="flash_fraction", values="coverage").round(3).to_string())


def loo():
    """Leave-one-out over all touched plates, not only the informative ones."""
    b = base("header")
    a = run.Analysis(b, b["plates"].mid_hill[b["t"]].values, b["cat"], True, 100_000, [SEED, 10, 0], None)
    nulls = {p: A.Null(a.rep.Z_without(p, 20_000)) for p in range(a.sh.P)}
    p = pd.Series(S.loo_global(a.sh, nulls, a.DK, a.Oo, a.No))
    names = b["plates"].index[b["t"]]
    cal = A.Calibration()
    d = pd.DataFrame(dict(plate=names, nominal=p.values, calibrated=cal(p.values), informative=(a.sh.s > .01).any(1)))
    d.to_csv(data.ROOT / "results" / "review_leave_one_out_all.csv", index=False, float_format="%.5g")
    print(len(d), "plates;", (~d.informative).sum(), "omitted before; full nominal", a.p_global)
    print(d[~d.informative].calibrated.describe()[["min", "max"]].to_dict(), "overall max", d.calibrated.max())
    # plates that make the two dips
    for alt in (7000, 11_000):
        h = int(np.argmin(abs(A.ALTITUDES - alt)))
        num, a2 = A.terms(a.Oo[:, h], a.No, a.sh.e[:, h], a.sh.s[:, h], a.DK)
        c = pd.Series(num / np.sqrt(a2.sum()), names).sort_values()
        print(alt, "Z", round(float(c.sum()), 2), "largest contributions", c.head(6).round(2).to_dict())
    print(d[d.plate.isin(["XE637", "XE435", "XE491"])].to_string())


if __name__ == "__main__":
    {"variants": variants, "coverage": coverage, "loo": loo}[sys.argv[1]]()
