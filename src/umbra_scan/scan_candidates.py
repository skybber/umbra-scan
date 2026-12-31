"""Phase 5, EXPLORATORY: VASCO candidates on the scans, inside and outside the XE415 shadow shape.

Width is the second-moment radius (pixels) in a 15 x 15 cut-out, compared with
unsaturated detections of similar peak height on the same plate.
"""
import json

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu

from . import analysis as A, compare_hill as H, data, geometry as g
from .scan_stars import OUT as STARS, SCANS


def shape(im, off, x, y):
    """Half-light-like width and elongation from background-subtracted moments."""
    out = np.full((len(x), 2), np.nan)
    v, u = np.mgrid[-7:8, -7:8]
    for i, (a, b) in enumerate(zip(x.astype(int) - 1, y.astype(int) - 1)):
        c = im[b - 7:b + 8, a - 7:a + 8].astype(float) + off
        if c.shape != (15, 15):
            continue
        edge = np.r_[c[0], c[-1], c[:, 0], c[:, -1]]
        w = np.clip(c - np.median(edge) - 1.5 * 1.4826 * np.median(abs(edge - np.median(edge))), 0, None) * (u * u + v * v <= 36)
        s = w.sum()
        if s <= 0:
            continue
        mx, my = (w * u).sum() / s, (w * v).sum() / s
        xx, yy, xy = (w * (u - mx) ** 2).sum() / s, (w * (v - my) ** 2).sum() / s, (w * (u - mx) * (v - my)).sum() / s
        d = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
        lo, hi = max((xx + yy) / 2 - d, 1e-3), (xx + yy) / 2 + d
        out[i] = np.sqrt((lo + hi) / 2), np.sqrt(hi / lo)
    return out


def main():
    P, cat = data.load_plates(), data.load_catalog()
    ref = P.loc["XE415"]
    xi, eta = A.cell_grid()
    F = H.disc_fraction(g.sky_from_tangent(xi, eta, ref.ra_c, ref.dec_c), ref.mid_hill.to_datetime64(), ref.exp)
    rng = np.random.default_rng(1)
    rows, out = [], {"label": "exploratory"}
    for path in sorted(STARS.glob("*.parquet")):
        n = path.stem
        s = pd.read_parquet(path)
        c = cat[(cat.plate == n) & cat.on_plate]
        d, i = cKDTree(s[["xi", "eta"]].values.astype(float) * 3600).query(c[["xi", "eta"]].values * 3600)
        ok = d < 6
        m = s.iloc[i[ok]]
        cell = ((c.eta + 3) / .1).astype(int).clip(0, 59) * 60 + ((c.xi + 3) / .1).astype(int).clip(0, 59)
        f = F[cell.values][ok]
        with fits.open(next(SCANS.glob(n.lower() + "_*_00_00.fits")), memmap=True, do_not_scale_image_data=True) as h:
            im, off = h[0].data, float(h[0].header.get("BZERO", 0))
            q = shape(im, off, m.x.values, m.y.values)
            order = np.argsort(s.peak.values)
            j = np.searchsorted(s.peak.values[order], m.peak.values)
            pick = order[np.clip(j[:, None] + rng.integers(-150, 151, (len(j), 8)), 0, len(s) - 1)].ravel()
            r = shape(im, off, s.x.values[pick], s.y.values[pick])
        a, b = f > .9, f < .1
        ref_w = np.nanmedian(r[:, 0])
        rows.append(dict(plate=n, candidates=len(c), found_within_6as=int(ok.sum()), in_shape=int(a.sum()), outside=int(b.sum()),
                         width=np.nanmedian(q[:, 0]), field_width=ref_w, narrower_than_90pct=float(np.nanmean(q[:, 0] < np.nanpercentile(r[:, 0], 10))),
                         snr_in=np.median(m.snr[a]) if a.any() else np.nan, snr_out=np.median(m.snr[b]) if b.any() else np.nan,
                         width_in=np.nanmedian(q[a, 0]) if a.any() else np.nan, width_out=np.nanmedian(q[b, 0]) if b.any() else np.nan))
        if n == "XE415":
            for k, v in (("snr", m.snr.values), ("width", q[:, 0]), ("elongation", q[:, 1])):
                x, y = v[a], v[b]
                out[f"p_{k}_in_vs_out"] = float(mannwhitneyu(x[np.isfinite(x)], y[np.isfinite(y)]).pvalue)
    t = pd.DataFrame(rows)
    t.to_csv(data.ROOT / "results" / "scan_candidates.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))

    # does the gap follow the shadow edge? compare templates on XE415
    tt = A.ever_touched(P)
    Cd = A.cell_counts(cat, P.index[~tt], P.index[tt])
    q = A.density_map(Cd)
    C = A.cell_counts(cat, ["XE415"], P.index[tt], unblind=True)[0]
    band = np.digitize(F, [1e-9, .1, .5, .9, 1 - 1e-9])
    out["by_shadow_share"] = [dict(share=k, observed=int(C[band == i].sum()), expected=round(float(C.sum() * q[band == i].sum()), 1))
                              for i, k in enumerate(["0", "0-0.1", "0.1-0.5", "0.5-0.9", "0.9-1", "1"])]
    N = Cd.sum(1)
    keep = N >= 50
    tm = {"shadow": F, "straight edge, same side": (xi > np.quantile(xi, 1 - F.mean())).astype(float), "east-west gradient": xi, "north-south gradient": eta}
    for a in range(0, 360, 30):
        v = xi * np.cos(np.radians(a)) + eta * np.sin(np.radians(a))
        tm[f"half plate, direction {a}"] = (v > 0).astype(float)
    out["templates"] = {}
    for k, T in tm.items():
        e, sd = q @ T, np.sqrt(q @ T ** 2 - (q @ T) ** 2)
        z = (Cd[keep] @ T / N[keep] - e) / sd
        z0 = (C @ T / C.sum() - e) / sd
        out["templates"][k] = dict(shift=round(float(z0), 3), share_of_donors_lower=round(float((z <= z0).mean()), 3))
    (data.ROOT / "results" / "scan_candidates.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
