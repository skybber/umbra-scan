"""Phase 5 stage A: build and test the detection on plates no tested shadow touches.

Reads plate centres and the epoch year (for proper motions) only; no shadow geometry.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from . import data, detector as D, gaia_deep
from .scan_stars import SCANS, header_centre, standard_coords

MAGS, LENGTHS, N_EACH = np.arange(15, 19.1, .5), (0, 7, 14, 25), 100
HALF = 12                    # half-size of the star template, px
THRESHOLD = 6.0
W = {}


def open_scan(plate):
    f = fits.open(next(SCANS.glob(plate.lower() + "_*_00_00.fits")), memmap=True, do_not_scale_image_data=True)
    return f[0].header, f[0].data, float(f[0].header.get("BZERO", 0))


def star_radius(rp):
    """Exclusion radius (px) around a star of magnitude RP."""
    return np.clip(6 * 10 ** (.12 * (15 - rp)), 3.2, 200)


def plate_stars(plate, h):
    """Gaia stars on the plate in pixels, from a cubic fit to the brighter detections."""
    p = data.load_plates().loc[plate]
    G = gaia_deep.load(plate)
    dt = p.mid_hill.year + .5 - 2016
    ra = G.ra + G.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(G.dec))
    rc, dc = header_centre(h)
    xi, eta, _ = data.gnomonic(ra.values, (G.dec + G.pmdec.fillna(0) * dt / 3.6e6).values, rc, dc)
    k = (abs(xi) < 3.5) & (abs(eta) < 3.5)
    G, xi, eta = G[k], xi[k], eta[k]
    s = pd.read_parquet(data.ROOT / "data" / "interim" / "stars" / f"{plate}.parquet")
    tree = cKDTree(np.c_[s.xi, s.eta].astype(float) * 3600)
    b = ((G.g > 13) & (G.g < 16.5)).values
    basis = lambda a, c: np.stack([a ** i * c ** j for i in range(4) for j in range(4 - i)], 1)
    off = np.zeros(2)
    for r in (15, 5, 3):
        q = np.c_[xi, eta][b] * 3600 + (off if np.ndim(off) == 1 else 0)
        if r == 15:
            d, i = tree.query(q)
            off = np.median((tree.data[i] - q)[d < r], 0)
        else:
            d, i = tree.query(np.c_[xi, eta][b] * 3600 + off)
            m = d < r
            A = basis(xi[b][m], eta[b][m])
            cx = np.linalg.lstsq(A, s.x.values[i[m]].astype(float) - 1, rcond=None)[0]
            cy = np.linalg.lstsq(A, s.y.values[i[m]].astype(float) - 1, rcond=None)[0]
    A = basis(xi, eta)
    rp = G.rp.fillna(G.g - .6).values
    return pd.DataFrame(dict(x=A @ cx, y=A @ cy, rp=rp, g=G.g.values))


def star_profiles(im, off, st, rng):
    """Median star image per magnitude: a normalised template and peak height against magnitude."""
    inside = (st.x > 300) & (st.x < im.shape[1] - 300) & (st.y > 300) & (st.y < im.shape[0] - 300)
    st = st[inside]
    d = cKDTree(st[["x", "y"]]).query(st[["x", "y"]].values, k=2)[0][:, 1]
    iso = st[d > 9]
    v, u = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    peaks, template = [], None
    grid = np.arange(12, 19.6, .5)
    for m in grid:
        c = iso[(iso.rp > m - .2) & (iso.rp < m + .2)]
        c = c.sample(min(len(c), 300), random_state=int(rng.integers(1 << 30)))
        cut = []
        for x, y in zip(c.x, c.y):
            xi, yi = int(round(x)), int(round(y))
            a = im[yi - HALF - 2:yi + HALF + 3, xi - HALF - 2:xi + HALF + 3].astype(float) + off
            a -= np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]])
            w = np.clip(a[HALF - 1:HALF + 6, HALF - 1:HALF + 6], 0, None)
            yy, xx = np.mgrid[-3:4, -3:4]
            t = max(w.sum(), 1)
            cut.append(map_coordinates(a, [v + HALF + 2 + (w * yy).sum() / t, u + HALF + 2 + (w * xx).sum() / t], order=1))
        z = np.median(cut, 0) if len(cut) >= 15 else np.full(v.shape, np.nan)
        peaks.append(z[HALF, HALF])
        if m == 17:
            template = np.where(np.hypot(u, v) <= HALF - 1, np.clip(z, 0, None), 0) / z[HALF, HALF]
    ok = np.isfinite(peaks)
    peaks = np.maximum.accumulate(np.array(peaks)[ok][::-1])[::-1]
    return template, grid[ok], peaks


def flash_image(template, grid, peaks, mag, length, angle, fx, fy):
    """Densities for a flash: linear exposure along the trail, then the plate's own
    exposure-to-density curve, taken from star peaks against magnitude."""
    n = HALF + length // 2 + 2
    lin = np.zeros((2 * n + 1, 2 * n + 1))
    pos = np.linspace(-length / 2, length / 2, max(2 * length, 1)) if length else np.zeros(1)
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(float)
    for t in pos:
        lin += map_coordinates(template, [yy - fy - t * np.sin(angle) + HALF, xx - fx - t * np.cos(angle) + HALF], order=1) / len(pos)
    e = 10 ** (-.4 * mag) * lin
    E = 10 ** (-.4 * grid)[::-1]
    pk = peaks[::-1]
    return n, np.where(e < E[0], pk[0] * e / E[0], np.interp(np.log(np.maximum(e, 1e-30)), np.log(E), pk))


def injections(plate, shape, template, grid, peaks, rng):
    k = np.array([(m, L) for m in MAGS for L in LENGTHS for _ in range(N_EACH)])
    k = np.vstack([k, np.tile([17.0, 0], (2000, 1)), np.tile([17.0, 7], (1000, 1))])   # for the evenness check
    q = pd.DataFrame(k, columns=["mag", "length"])
    q["x"], q["y"] = rng.uniform(700, shape[1] - 700, len(q)), rng.uniform(700, shape[0] - 700, len(q))
    q["angle"] = rng.uniform(0, 180, len(q))
    return q


def _strip(y0):
    plate, inj = W["plate"], W["inj"]
    h, im, off = open_scan(plate)
    tpl, sky = W["profile"], None

    def read(ya, yb, xa, xb):
        b = im[ya:yb, xa:xb].astype(np.float32) + off
        if inj is not None:
            for r in inj[(inj.y > ya - 40) & (inj.y < yb + 40) & (inj.x > xa - 40) & (inj.x < xb + 40)].itertuples():
                xi, yi = int(r.x), int(r.y)
                n, f = flash_image(*tpl, r.mag, int(r.length), np.radians(r.angle), r.x - xi, r.y - yi)
                y1, y2, x1, x2 = max(yi - n, ya), min(yi + n + 1, yb), max(xi - n, xa), min(xi + n + 1, xb)
                if y1 < y2 and x1 < x2:
                    b[y1 - ya:y2 - ya, x1 - xa:x2 - xa] += f[y1 - yi + n:y2 - yi + n, x1 - xi + n:x2 - xi + n].astype(np.float32)
        return b
    return D.detect(read, im.shape, THRESHOLD, [y0])


COLS = ["y", "x", "snr", "length", "angle", "point_snr", "peak", "noise"]


def _on_footprint(dx, dy, length, angle_deg, across, extra):
    """Whether offsets fall on a detection's own footprint (a disc or a strip)."""
    t = np.radians(angle_deg)
    al, ac = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    return np.hypot(np.maximum(abs(al) - length / 2, 0), ac) < across + extra


def equivalent_mag(det, grid, peaks):
    """Star-equivalent magnitude from peak height; for trails, summed over the length."""
    m = np.interp(-det.peak.values.clip(1), -peaks, grid)
    return m - 2.5 * np.log10(1 + det.length.values / 3.5)


def clean(det, stars, prof):
    """Remove duplicates of stronger detections and everything a known star explains."""
    det = det.sort_values("snr", ascending=False).reset_index(drop=True)
    det["mag"] = equivalent_mag(det, prof[1], prof[2])
    xy = det[["x", "y"]].values
    drop = np.zeros(len(det), bool)
    L, ang = det.length.values, det.angle.values
    for i, near in enumerate(cKDTree(xy).query_ball_point(xy, L / 2 + 6)):
        if not drop[i]:
            j = np.array(near)
            j = j[j > i]
            drop[j[_on_footprint(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1], L[i], ang[i], 4, 0)]] = True
    det = det[~drop].reset_index(drop=True)
    xy, L, ang, mag = det[["x", "y"]].values, det.length.values, det.angle.values, det.mag.values
    r, sxy, rp = star_radius(stars.rp.values), stars[["x", "y"]].values, stars.rp.values
    on = np.zeros(len(det), bool)
    for lo, hi in ((0, 5), (5, 8), (8, 15), (15, 40), (40, 201)):
        k = np.flatnonzero((r >= lo) & (r < hi))
        if not len(k):
            continue
        near = cKDTree(sxy[k]).query_ball_point(xy, L / 2 + hi)
        i = np.repeat(np.arange(len(xy)), [len(n) for n in near])
        j = k[np.concatenate([np.asarray(n, int) for n in near])] if len(i) else np.empty(0, int)
        hit = _on_footprint(sxy[j, 0] - xy[i, 0], sxy[j, 1] - xy[i, 1], L[i], ang[i], 0, r[j]) \
            & ((rp[j] < mag[i] + 1) | (rp[j] < 15))      # peaks saturate, so magnitudes of bright stars are unreliable
        on[i[hit]] = True
    det["on_star"] = on
    return det


def shapes(read, det):
    """Width along and across (px) and concentration, from moments in the raw pixels."""
    out = np.full((len(det), 3), np.nan)
    v, u = np.mgrid[-7:8, -7:8]
    for i, (x, y) in enumerate(zip(det.x.astype(int), det.y.astype(int))):
        if min(x, y) < 8:
            continue
        c = read(y - 7, y + 8, x - 7, x + 8).astype(float)
        if c.shape != (15, 15):
            continue
        e = np.r_[c[0], c[-1], c[:, 0], c[:, -1]]
        sky = np.median(e)
        w = np.clip(c - sky - 1.5 * 1.4826 * np.median(abs(e - sky)), 0, None) * (u * u + v * v <= 30)
        t = w.sum()
        if t <= 0:
            continue
        mx, my = (w * u).sum() / t, (w * v).sum() / t
        xx, yy, xy = (w * (u - mx) ** 2).sum() / t, (w * (v - my) ** 2).sum() / t, (w * (u - mx) * (v - my)).sum() / t
        q = np.hypot((xx - yy) / 2, xy)
        out[i] = np.sqrt((xx + yy) / 2 + q), np.sqrt(max((xx + yy) / 2 - q, 0)), w[6:9, 6:9].sum() / t
    return out


def run_plate(plate, pool_size=12):
    rng = np.random.default_rng([20261231, int(plate[2:])])
    h, im, off = open_scan(plate)
    st = plate_stars(plate, h)
    prof = star_profiles(im, off, st, rng)
    inj = injections(plate, im.shape, *prof, rng)
    res = []
    for q in (None, inj):
        W.update(plate=plate, inj=q, profile=prof)
        with mp.get_context("fork").Pool(pool_size) as pool:
            r = np.vstack(pool.map(_strip, range(0, im.shape[0], D.BLOCK), chunksize=1))
        res.append(clean(pd.DataFrame(r, columns=COLS), st, prof))
    base, withinj = res
    good = withinj[~withinj.on_star]
    d, i = cKDTree(good[["x", "y"]]).query(inj[["x", "y"]].values)
    ok = d < 4 + inj.length.values / 4
    # a detection already present without injections does not count
    d0, _ = cKDTree(base[["x", "y"]]).query(good[["x", "y"]].values[i])
    inj["found"] = ok & (d0 > 3)
    for c in ("snr", "point_snr", "length", "peak", "angle"):
        inj["det_" + c] = np.where(inj.found, good[c].values[i], np.nan)
    real = base[~base.on_star].copy()
    for f in (inj, real):
        f["xi"], f["eta"] = standard_coords(h, f.x.values + 1, f.y.values + 1)
    raw = lambda ya, yb, xa, xb: im[ya:yb, xa:xb].astype(np.float32) + off
    real[["major", "minor", "conc"]] = shapes(raw, real)
    # injected flashes are measured with the same code, on scan plus flash
    v = np.full((len(inj), 3), np.nan)
    for n_, r in enumerate(inj.itertuples()):
        if r.found and r.length <= 7:
            xi_, yi_ = int(r.x), int(r.y)
            n, f_ = flash_image(*prof, r.mag, int(r.length), np.radians(r.angle), r.x - xi_, r.y - yi_)
            b = raw(yi_ - 20, yi_ + 21, xi_ - 20, xi_ + 21)
            b[20 - n:21 + n, 20 - n:21 + n] += f_.astype(np.float32)
            yx = np.argwhere(b[17:24, 17:24] == b[17:24, 17:24].max())[0] + 17
            v[n_] = shapes(lambda ya, yb, xa, xb: b[ya:yb, xa:xb], pd.DataFrame(dict(x=[yx[1]], y=[yx[0]])))[0]
    inj[["major", "minor", "conc"]] = v
    inj["det_mag"] = np.where(inj.found, good.mag.values[i], np.nan)
    out = data.ROOT / "data" / "interim" / "stage_a"
    out.mkdir(parents=True, exist_ok=True)
    inj.to_parquet(out / f"{plate}_injected.parquet")
    real.to_parquet(out / f"{plate}_detections.parquet")
    return dict(plate=plate, stars=len(st), detections=len(base), on_star=int(base.on_star.sum()), left=len(real),
                noise=float(base.noise.median()), peak17=float(np.interp(17, prof[1], prof[2])))


def main():
    plates = sys.argv[1:] or [p for p in gaia_deep.DEV_PLATES]
    for p in plates:
        print(json.dumps(run_plate(p)), flush=True)
    import glob
    if len(sys.argv) > 1:
        return
    q = pd.concat([pd.read_parquet(f).assign(plate=f[-22 - 0:].split("/")[-1][:5]) for f in
                   sorted(glob.glob(str(data.ROOT / "data/interim/stage_a/*_injected.parquet")))])
    print(q.pivot_table(index=["plate", "length"], columns="mag", values="found").round(2).to_string())


if __name__ == "__main__":
    main()
