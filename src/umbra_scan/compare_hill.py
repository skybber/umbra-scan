"""Phase 4: reproduce Hill's headline shadow ratio with our own code.

His definitions were read from github.com/donalhill/poss-transients at the pinned
commit; none of his code is run or imported. Starting from our own numbers at
35,793 km, one ingredient at a time is changed to his. Post-unblinding: descriptive.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from . import analysis as A, data, geometry as g

# Published values: docs/figures.json, fig.shadow_forest (n, summed weight, O, E)
HILL = {"XE356": (100, 22.1, 3.7, 1.2), "XE369": (84, 24.6, 10.6, 12.2), "XE413": (157, 71.6, 1.4, 1.6),
        "XE415": (301, 127.9, 53.6, 66.7), "XE472": (7, 3.7, 2.9, 3.0), "XE532": (12, 5.0, 1.3, 2.2)}
HILL_TOTAL = (73.47, 86.83, 0.8461)
SIGMAS = (0.5, 1, 1.5, 2, 3, 4, 6)
R_ORBIT = 42_164.0


def disc_fraction(u, mid, exp, n=21):
    """Exposure-averaged hidden share of the solar disc behind a straight limb."""
    out = np.zeros(len(u))
    for t in g.exposure_instants(mid, exp, n):
        site, sun = g.site_position(t), g.sun_position(t)
        b = u @ site
        d = g.shadow_depth(site + (-b + np.sqrt(b * b - site @ site + R_ORBIT ** 2))[:, None] * u, sun)
        x = np.clip(1 - 2 * d, -1, 1)
        out += (np.arccos(x) - x * np.sqrt(1 - x * x)) / np.pi
    return out / n


def weighted_counts(cat, names, w):
    """Weighted counts per 0.1 deg cell, (plates, cells)."""
    c = cat[cat.on_plate & cat.plate.isin(names)]
    ix = np.clip(((c.xi + 3) / 0.1).astype(int), 0, 59)
    iy = np.clip(((c.eta + 3) / 0.1).astype(int), 0, 59)
    out = np.zeros((len(names), A.NC2))
    np.add.at(out, (pd.Series(np.arange(len(names)), index=names).loc[c.plate].values, iy * 60 + ix), w[c.index])
    return out


def smooth(m, s):
    x = gaussian_filter(m.reshape(60, 60), s, mode="nearest").ravel()
    return x / x.sum()


def host_map(C, names):
    """Equal weight per plate; smoothing chosen by ten-fold prediction, as he does."""
    ok = C.sum(1) > 0
    C, fold = C[ok], np.array([int(n[2:]) % 10 for n in names[ok]])
    M = C / C.sum(1, keepdims=True)
    score = {s: sum(float((C[fold == k] @ np.log(smooth(M[fold != k].mean(0), s))).sum()) for k in range(10)) for s in SIGMAS}
    best = max(score, key=score.get)
    return smooth(M.mean(0), best), best


def control_centres(plates):
    """His plate centres: the mean direction of VASCO's random control points."""
    c = pd.read_csv(data.VASCO / "alina_control_sample_v2.0.0.csv")
    v = pd.DataFrame(g.unit_vectors(c.RA.values, c.Dec.values)).groupby(c.Name).mean().reindex(plates.index)
    out = plates.copy()
    ok = v[0].notna()
    out.loc[ok, "ra_c"] = (np.degrees(np.arctan2(v[1], v[0])) % 360)[ok]
    out.loc[ok, "dec_c"] = np.degrees(np.arcsin(v[2] / np.sqrt((v ** 2).sum(axis=1))))[ok]
    return out


def recentre(cat, centres):
    c = centres.loc[cat.plate]
    out = cat.copy()
    out["xi"], out["eta"], r = data.gnomonic(cat.ra.values, cat.dec.values, c.ra_c.values, c.dec_c.values)
    out["on_plate"] = (r < 90) & (out.xi.abs() < 3) & (out.eta.abs() < 3)
    return out


def nearest_plate(cat, plates):
    """His assignment: among plates whose archive date equals the candidate's archive
    date, the nearest centre (by max offset) within 0.2 deg of the footprint."""
    import zipfile
    with zipfile.ZipFile(data.VASCO / "scored_catalog.zip") as z, z.open("scored_catalog.csv") as f:
        s = pd.read_csv(f, usecols=["ra", "dec", "obs_date", "prob"])
    h = pd.read_parquet(data.HILL / "xe_headers.parquet").drop_duplicates("plate").set_index("plate")
    date = h.date.reindex(plates.index).dt.strftime("%Y-%m-%d")
    out = s.rename(columns={"prob": "w"}).assign(plate="", xi=np.nan, eta=np.nan)
    d0, rmin = s.obs_date.astype(str).str[:10], np.full(len(s), 3.45)
    for d, idx in s.groupby(d0).groups.items():
        for q in plates.index[date == d]:
            x, e, r = data.gnomonic(s.ra.values[idx], s.dec.values[idx], plates.ra_c[q], plates.dec_c[q])
            m = np.where(r < 90, np.maximum(abs(x), abs(e)), np.inf)
            b = m < rmin[idx]
            j = np.asarray(idx)[b]
            rmin[j] = m[b]
            out.loc[j, "plate"] = q
            out.loc[j, "xi"], out.loc[j, "eta"] = x[b], e[b]
    out["on_plate"] = (out.xi.abs() < 3) & (out.eta.abs() < 3)
    return out


def ratio(C, F, q):
    O, E = (C * F).sum(1), C.sum(1) * (F @ q)
    return O, E


def main():
    plates, cat = data.load_plates(), data.load_catalog()
    cat["prob_scored"] = data.join_scored(cat).fillna(0)
    t = A.ever_touched(plates)
    h = int(np.argmin(abs(A.ALTITUDES - g.GEO_ALTITUDE_KM)))
    Fall = np.asarray(A.shapes(plates[t], plates.mid_hill[t].values)[:, h], float)
    tn, dn = plates.index[t], plates.index[~t]
    xi, eta = A.cell_grid()
    hit = tn[(Fall > 0).any(1)]
    Fd = np.stack([disc_fraction(g.sky_from_tangent(xi, eta, p.ra_c, p.dec_c), p.mid_hill.to_datetime64(), p.exp)
                   for p in plates.loc[hit].itertuples()])
    # plates no geosynchronous shadow reaches; same rule as his hosts, up to his atmosphere margin
    gn = plates.index.difference(hit)
    six = [p for p, f in zip(hit, Fd) if (f <= 0).any() and f.mean() >= 0.01]
    is6 = hit.isin(six)
    one = np.ones(len(cat))
    cen = control_centres(plates)
    off = np.degrees(np.arccos(np.clip((g.unit_vectors(plates.ra_c.values, plates.dec_c.values)
                                        * g.unit_vectors(cen.ra_c.values, cen.dec_c.values)).sum(1), -1, 1)))
    off = pd.Series(off, plates.index)
    catc, near = recentre(cat, cen), nearest_plate(cat, cen)
    Fc = np.stack([disc_fraction(g.sky_from_tangent(xi, eta, p.ra_c, p.dec_c), p.mid_hill.to_datetime64(), p.exp)
                   for p in cen.loc[hit].itertuples()])
    assert [p for p, f in zip(hit, Fc) if (f <= 0).any() and f.mean() >= 0.01] == six
    steps, per = [], None

    def add(name, O, E, names):
        k = names != "XE415"
        steps.append(dict(step=name, plates=len(names), observed=O.sum(), expected=E.sum(), ratio=O.sum() / E.sum(),
                          ratio_without_XE415=O[k].sum() / E[k].sum()))

    q0 = A.density_map(weighted_counts(cat, dn, one))
    F0 = Fall[(Fall > 0).any(1)]
    C = weighted_counts(cat, hit, one)
    add("our analysis", *ratio(C, F0, q0), hit)
    add("+ his plate selection", *ratio(C[is6], F0[is6], q0), hit[is6])
    add("+ his Sun-disc edge", *ratio(C[is6], Fd[is6], q0), hit[is6])
    q1, _ = host_map(weighted_counts(cat, gn, one), gn)
    add("+ his plate map (unweighted)", *ratio(C[is6], Fd[is6], q1), hit[is6])
    w = cat.prob_scored.values
    q2, _ = host_map(weighted_counts(cat, gn, w), gn)
    add("+ his ML weights", *ratio(weighted_counts(cat, hit, w)[is6], Fd[is6], q2), hit[is6])
    q5, _ = host_map(weighted_counts(catc, gn, w), gn)
    add("+ his plate centres", *ratio(weighted_counts(catc, hit, w)[is6], Fc[is6], q5), hit[is6])
    wn = near.w.values
    Cg = weighted_counts(near, gn, wn)
    q3, sig = host_map(Cg, gn)
    C3 = weighted_counts(near, hit[is6], wn)
    O, E = ratio(C3, Fc[is6], q3)
    add("+ his plate assignment = his analysis", O, E, hit[is6])
    q4, _ = host_map(weighted_counts(near, gn, np.ones(len(near))), gn)
    add("his analysis without ML weights", *ratio(weighted_counts(near, hit[is6], np.ones(len(near))), Fc[is6], q4), hit[is6])
    st = pd.DataFrame(steps)
    st.to_csv(data.ROOT / "results" / "hill_comparison.csv", index=False, float_format="%.5g")
    n = near[near.on_plate].groupby("plate").size()
    per = pd.DataFrame([(p, n[p], C3[i].sum(), O[i], E[i], *HILL.get(p, (np.nan,) * 4)) for i, p in enumerate(hit[is6])],
                       columns="plate n weight O E hill_n hill_weight hill_O hill_E".split())
    per["centre_offset_deg"] = off[per.plate].values
    per["n_catalogue_v2"] = cat[cat.on_plate].groupby("plate").size().reindex(per.plate).values
    per.to_csv(data.ROOT / "results" / "hill_per_plate.csv", index=False, float_format="%.5g")

    # his null: hosts with 0.7-1.4 times the candidates (+2) within 15 deg of declination
    hn = n.reindex(gn).fillna(0).values
    dec = plates.dec_c
    rng = np.random.default_rng([20261231, 40])
    M = 20_000
    q = q3
    Os, Es, N3 = np.zeros(M), np.zeros(M), Cg.sum(1)
    for p, f in zip(hit[is6], Fc[is6]):
        c = np.flatnonzero((hn >= .7 * n[p]) & (hn <= 1.4 * n[p] + 2) & (hn > 0) & (abs(dec[gn] - dec[p]) < 15).values)
        k = rng.choice(c, M)
        Os += (Cg @ f)[k]
        Es += N3[k] * (f @ q)
    R = Os / Es
    out = dict(published=dict(zip(("observed", "expected", "ratio"), HILL_TOTAL)), published_p=0.136,
               reproduced=steps[6], smoothing_cells=sig, p_his_matching=float((R <= O.sum() / E.sum()).mean()),
               centre_offset_median_deg=float(off.median()), centre_offset_max_deg=float(off.max()),
               null_median=float(np.median(R)), hosts=len(gn), replicas=M)
    (data.ROOT / "results" / "hill_comparison.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(st.round(3).to_string(index=False)); print(per.round(1).to_string(index=False)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
