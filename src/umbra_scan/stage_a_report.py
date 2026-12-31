"""Phase 5 stage A: apply the cuts and judge the criteria in docs/DETECTION_PLAN.md."""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import poisson

from . import data, gaia_deep

DIR = data.ROOT / "data" / "interim" / "stage_a"
MAG = {"point": (14.5, 17.7), "short trail": (14.5, 18.4)}   # measured magnitude ranges
SHAPE = ("major", "minor", "conc")
CLUMP_DEG, CLUMP_P = 0.1, 1e-4


def shape_cut(d, ref):
    """Keep shapes inside the central 99% of artificial flashes of similar magnitude."""
    keep = np.ones(len(d), bool)
    order = np.sort(ref.det_mag.values)
    for c in SHAPE:
        r = ref.sort_values("det_mag")[c].values
        lo, hi = np.full(len(d), np.nan), np.full(len(d), np.nan)
        pos = np.searchsorted(order, d["m"].values)
        for i, p in enumerate(pos):
            w = r[max(p - 150, 0):p + 150]
            lo[i], hi[i] = np.nanpercentile(w, [0.5, 99.5])
        keep &= (d[c].values >= lo) & (d[c].values <= hi)
    return keep


def declump(d):
    """Flag members of groups too dense for the plate's own mean density."""
    xy = d[["xi", "eta"]].values
    n = np.array([len(k) - 1 for k in cKDTree(xy).query_ball_point(xy, CLUMP_DEG)])
    mean = len(d) / 36 * np.pi * CLUMP_DEG ** 2
    return poisson.sf(n - 1, mean) > CLUMP_P


def overdispersion(xi, eta):
    """Mean squared deviation of half-plate counts over the value for independent points."""
    a = np.radians(np.arange(0, 180, 15))
    k = (np.outer(xi, np.cos(a)) + np.outer(eta, np.sin(a)) > 0).mean(0)
    return float(np.mean((k - .5) ** 2) / (.25 / len(xi)))


def main():
    cat = data.load_catalog()
    rows, unif, comp = [], [], []
    for plate in gaia_deep.DEV_PLATES:
        f = DIR / f"{plate}_injected.parquet"
        if not f.exists():
            print("missing", plate)
            continue
        I, R = pd.read_parquet(f), pd.read_parquet(DIR / f"{plate}_detections.parquet")
        inside = lambda d: d[(d.xi.abs() < 3) & (d.eta.abs() < 3)].copy()
        I, R = inside(I), inside(R)
        I["m"], R["m"] = I.det_mag, R.mag
        kept = np.zeros(len(I), bool)
        sel = np.zeros(len(R), bool)
        # a source is kept if it looks like either kind of artificial flash
        R["group"] = ""
        for a, group in ((7, "short trail"), (0, "point")):
            ref = I[(I.length == a) & I.found & I.det_mag.between(*MAG[group]) & I.major.notna()]
            i = np.flatnonzero(I.found & I.det_mag.between(*MAG[group]) & I.major.notna())
            kept[i[shape_cut(I.iloc[i], ref)]] = True
            j = np.flatnonzero(R.mag.between(*MAG[group]))
            j = j[shape_cut(R.iloc[j], ref)]
            sel[j] = True
            R.loc[R.index[j], "group"] = group
        I["kept"] = kept
        L = R[sel].copy()
        dense = declump(L)
        final = L[dense]
        final.to_parquet(DIR / f"{plate}_list.parquet")
        c = cat[(cat.plate == plate) & cat.on_plate]
        if len(c):
            t = cKDTree(final[["xi", "eta"]].values)
            # catalogue positions are about the archive centre, as ours
            match = (t.query(c[["xi", "eta"]].values)[0] * 3600 < 6).mean()
        cell = (np.digitize(I.eta, [-1, 1]) * 3 + np.digitize(I.xi, [-1, 1]))
        for L_ in (0, 7):
            q = I[(I.mag == 17) & (I.length == L_)]
            u = q.groupby(cell[q.index] if isinstance(cell, pd.Series) else pd.Series(cell, I.index)[q.index]).kept.mean()
            unif.append(dict(plate=plate, length=L_, flashes=len(q), found=q.kept.mean(), lowest_ninth=u.min(), highest_ninth=u.max(),
                             max_departure=float(np.abs(u - q.kept.mean()).max())))
            for m, z in I[I.length == L_].groupby("mag"):
                comp.append(dict(plate=plate, length=L_, mag=m, flashes=len(z), detected=z.found.mean(), kept=z.kept.mean()))
        rows.append(dict(plate=plate, not_a_star=len(R), after_shape=len(L), final=len(final), trails=int((final.group == "short trail").sum()),
                         overdispersion=overdispersion(final.xi, final.eta),
                         points_overdispersion=overdispersion(*final.loc[final.group == "point", ["xi", "eta"]].values.T), vasco=len(c),
                         vasco_overdispersion=overdispersion(c.xi, c.eta), vasco_recovered=match))
    A, U = pd.DataFrame(rows), pd.DataFrame(unif)
    # scatter of a half-plate count in candidates: how many flashes it takes to stand out
    A["count_noise_ratio"] = np.sqrt(A.final * A.overdispersion.clip(1) / (A.vasco * A.vasco_overdispersion.clip(1)))
    pd.DataFrame(comp).to_csv(data.ROOT / "results" / "stage_a_completeness.csv", index=False, float_format="%.3f")
    A.to_csv(data.ROOT / "results" / "stage_a_lists.csv", index=False, float_format="%.3f")
    U.to_csv(data.ROOT / "results" / "stage_a_criteria.csv", index=False, float_format="%.3f")
    print(A.round(2).to_string(index=False)); print(U.round(3).to_string(index=False))
    p = U[U.length == 0]
    print(json.dumps(dict(points_found_ok=(p.found >= .8).tolist(), points_even_ok=(p.max_departure <= .1).tolist())))


if __name__ == "__main__":
    main()
