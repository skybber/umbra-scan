"""Phase 5, EXPLORATORY: do red candidates have a counterpart on the blue plate of the same field?

Fixed before the blue scans were opened:
* a blue counterpart is a blue detection above 4 sigma within 4 arcsec;
* the chance rate comes from the same positions displaced by 40 arcsec in eight directions;
* going on makes sense only if, on both plates, our list without counterparts is no longer
  than VASCO's list and its count noise is no larger.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from . import data
from .gaia_deep import load as gaia
from .scan_stars import SCANS, header_centre, standard_coords
from .stage_a_report import DIR, overdispersion

FIELDS, RADIUS, SIGMA = ("474", "487"), 4.0, 4.0
BLOCK, PAD = 720, 30


def strip(job):
    path, y0 = job
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as f:
        im, off, out = f[0].data, float(f[0].header.get("BZERO", 0)), []
        scale = f[0].header["XPIXELSZ"] / 1000 * f[0].header["PLTSCALE"]
        sg = 2.0 / scale
        for x0 in range(0, im.shape[1], BLOCK):
            ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
            b = im[ya:y0 + BLOCK + PAD, xa:x0 + BLOCK + PAD].astype(np.float32) + off
            m = gaussian_filter(b, sg) - gaussian_filter(b, 5 * sg)
            s = 1.4826 * np.median(np.abs(m - np.median(m)))
            if s <= 0:
                continue
            y, x = np.nonzero((m == maximum_filter(m, 5)) & (m > SIGMA * s))
            Y, X = y + ya, x + xa
            k = (Y >= y0) & (Y < y0 + BLOCK) & (X >= x0) & (X < x0 + BLOCK)
            out.append(np.c_[X[k], Y[k], m[y[k], x[k]] / s])
        return np.vstack(out) if out else np.empty((0, 3))


def sky(xi, eta, ra0, dec0):
    x, e, a, d = map(np.radians, (xi, eta, ra0, dec0))
    den = np.cos(d) - e * np.sin(d)
    ra = a + np.arctan2(x, den)
    return np.degrees(ra) % 360, np.degrees(np.arctan2(np.sin(d) + e * np.cos(d), np.hypot(x, den)))


def align(xy, G, year):
    """Smooth correction of plate positions (arcsec) to Gaia at the plate's year."""
    ref = cKDTree(xy)
    q = G[(G.g > 13) & (G.g < 17)]
    p = q[["xi", "eta"]].values * 3600
    d, i = ref.query(p, distance_upper_bound=20)
    k = np.isfinite(d)
    off = np.median(xy[i[k]] - p[k], 0)
    basis = lambda v: np.stack([(v[:, 0] / 1e4) ** a * (v[:, 1] / 1e4) ** b for a in range(5) for b in range(5 - a)], 1)
    c = None
    for r in (6, 4, 3):
        pred = p + off if c is None else p + basis(p) @ c
        d, i = ref.query(pred)
        k = d < r
        c = np.linalg.lstsq(basis(p[k]), xy[i[k]] - p[k], rcond=None)[0]
    res = xy[i[k]] - p[k] - basis(p[k]) @ c
    return xy - basis(xy) @ c, float(np.sqrt((res ** 2).sum(1).mean()))


def main():
    P, cat, rows, info = data.load_plates(), data.load_catalog(), [], {}
    for n in FIELDS:
        red, path = "XE" + n, next(SCANS.glob(f"xo{n}_*.fits"))
        h = fits.getheader(path)
        with ProcessPoolExecutor(8) as ex:
            B = np.vstack(list(ex.map(strip, [(path, y) for y in range(0, h["NAXIS2"], BLOCK)])))
        ra0, dec0 = P.ra_c[red], P.dec_c[red]
        x, e = standard_coords(h, B[:, 0] + 1, B[:, 1] + 1)
        x, e, _ = data.gnomonic(*sky(x, e, *header_centre(h)), ra0, dec0)
        G = gaia(red)
        dt = P.mid_hill[red].year + .5 - 2016
        G["xi"], G["eta"], _ = data.gnomonic((G.ra + G.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(G.dec))).values,
                                             (G.dec + G.pmdec.fillna(0) * dt / 3.6e6).values, ra0, dec0)
        blue, rms = align(np.c_[x, e] * 3600, G, dt)
        tree = cKDTree(blue)
        hr = fits.getheader(next(SCANS.glob(red.lower() + "_*_00_00.fits")))
        info[red] = dict(blue_date=h.get("DATE-OBS"), blue_exposure_min=h.get("EXPOSURE"), blue_emulsion=h.get("EMULSION"),
                         red_date=hr.get("DATE-OBS"), arcsec_per_px=h["XPIXELSZ"] / 1000 * h["PLTSCALE"], blue_detections=len(B), alignment_rms_arcsec=rms)
        ours = pd.read_parquet(DIR / f"{red}_list.parquet")
        c = cat[(cat.plate == red) & cat.on_plate]
        rs = pd.read_parquet(data.ROOT / "data" / "interim" / "stars" / f"{red}.parquet")
        rxy, rms_r = align(rs[["xi", "eta"]].values.astype(float) * 3600, G, dt)
        info[red]["red_alignment_rms_arcsec"] = rms_r
        rt = cKDTree(rs[["xi", "eta"]].values.astype(float) * 3600)
        # stars of candidate-like brightness show how often a real sky source is recovered
        s = G[(G.rp > 15.5) & (G.rp < 17.5) & (G.xi.abs() < 3) & (G.eta.abs() < 3)]
        s = s.sample(min(len(s), 5000), random_state=1)
        sets = {"our list": ours, "our list, points": ours[ours.group == "point"], "our list, trails": ours[ours.group == "short trail"],
                "VASCO": c, "Gaia stars, RP 15.5-17.5": s}
        for k, d in sets.items():
            q = d[["xi", "eta"]].values.astype(float) * 3600
            if "Gaia" not in k:
                q = rxy[rt.query(q)[1]]
            hit = tree.query(q)[0] < RADIUS
            a = np.radians(np.arange(0, 360, 45))
            ch = np.mean([(tree.query(q + 40 * np.r_[np.cos(t), np.sin(t)])[0] < RADIUS).mean() for t in a])
            left = d[~hit]
            rows.append(dict(plate=red, sample=k, n=len(d), with_blue=hit.mean(), chance=ch, true_blue=(hit.mean() - ch) / (1 - ch), left=len(left),
                             noise=np.sqrt(len(left) * max(overdispersion(left.xi, left.eta), 1)) if len(left) else np.nan))
            if k == "our list":
                left.to_parquet(DIR / f"{red}_no_blue.parquet")
    t = pd.DataFrame(rows)
    ok = {}
    for r in info:
        z = t[t.plate == r].set_index("sample")
        v = cat[(cat.plate == r) & cat.on_plate]
        nv = np.sqrt(len(v) * max(overdispersion(v.xi, v.eta), 1))
        ok[r] = dict(our_left=int(z.left["our list"]), vasco_list=len(v), our_noise=float(z.noise["our list"]), vasco_noise=float(nv),
                     passed=bool(z.left["our list"] <= len(v) and z.noise["our list"] <= nv))
    t.to_csv(data.ROOT / "results" / "blue_check.csv", index=False, float_format="%.4f")
    (data.ROOT / "results" / "blue_check.json").write_text(json.dumps(dict(plates=info, criterion=ok), indent=2, default=str) + "\n")
    print(t.round(3).to_string(index=False)); print(json.dumps(dict(plates=info, criterion=ok), indent=1, default=str))


if __name__ == "__main__":
    main()
