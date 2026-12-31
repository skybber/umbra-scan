"""Phase 5, EXPLORATORY: detect sources on plate scans, blind to the shadow.

Works in blocks: robust background and noise, matched Gaussian filter, local maxima.
Positions use the scan header's DSS plate solution. Output: data/interim/stars/*.parquet
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter, maximum_filter

from . import data

SCANS, OUT = data.RAW / "scans", data.ROOT / "data" / "interim" / "stars"
BLOCK, PAD, SIGMA_PX, THRESH = 500, 16, 1.2, 5.0


def standard_coords(h, X, Y):
    """DSS plate solution: 1-based pixels to standard coordinates (deg) about the header centre."""
    x = (h["PPO3"] - h["XPIXELSZ"] * (X + h.get("CNPIX1", 0) - 0.5)) / 1000
    y = (h["YPIXELSZ"] * (Y + h.get("CNPIX2", 0) - 0.5) - h["PPO6"]) / 1000
    r2 = x * x + y * y

    def poly(c, u, v):
        return (c[1] * u + c[2] * v + c[3] + c[4] * u * u + c[5] * u * v + c[6] * v * v + c[7] * r2 + c[8] * u ** 3
                + c[9] * u * u * v + c[10] * u * v * v + c[11] * v ** 3 + c[12] * u * r2 + c[13] * u * r2 * r2)
    a, b = ({i: float(h.get(f"AMD{k}{i}", 0)) for i in range(1, 14)} for k in "XY")
    return poly(a, x, y) / 3600, poly(b, y, x) / 3600


def header_centre(h):
    ra = 15 * (h["PLTRAH"] + h["PLTRAM"] / 60 + h["PLTRAS"] / 3600)
    de = h["PLTDECD"] + h["PLTDECM"] / 60 + h["PLTDECS"] / 3600
    return ra, -de if str(h.get("PLTDECSN", "+")).strip() == "-" else de


def detect(path):
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as f:
        h, im = f[0].header, f[0].data
        off = float(h.get("BZERO", 0))
        rows = []
        for y0 in range(0, im.shape[0], BLOCK):
            for x0 in range(0, im.shape[1], BLOCK):
                ya, xa = max(y0 - PAD, 0), max(x0 - PAD, 0)
                b = im[ya:y0 + BLOCK + PAD, xa:x0 + BLOCK + PAD].astype(np.float32) + off
                bg = np.median(b)
                s = 1.4826 * np.median(np.abs(b - bg))
                if s <= 0:
                    continue
                m = gaussian_filter(b - bg, SIGMA_PX) - gaussian_filter(b - bg, 6.0)
                sm = 1.4826 * np.median(np.abs(m - np.median(m)))
                k = (m == maximum_filter(m, 5)) & (m > THRESH * sm)
                yy, xx = np.nonzero(k)
                Y, X = yy + ya, xx + xa
                ok = (Y >= y0) & (Y < y0 + BLOCK) & (X >= x0) & (X < x0 + BLOCK)
                rows.append(np.c_[X[ok] + 1, Y[ok] + 1, m[yy[ok], xx[ok]] / sm, m[yy[ok], xx[ok]],
                                  np.full(ok.sum(), bg), np.full(ok.sum(), s)])
        d = pd.DataFrame(np.vstack(rows), columns=["x", "y", "snr", "peak", "background", "noise"])
        d["xi"], d["eta"] = standard_coords(h, d.x.values, d.y.values)
        d.attrs = {}
        plate = path.name[:5].upper()
        OUT.mkdir(parents=True, exist_ok=True)
        d.astype(np.float32).to_parquet(OUT / f"{plate}.parquet")
        ra, de = header_centre(h)
        return dict(plate=plate, date=h.get("DATE-OBS", "")[:16], ra=ra, dec=de, sources=len(d),
                    xi_min=d.xi.min(), xi_max=d.xi.max(), eta_min=d.eta.min(), eta_max=d.eta.max())


def main():
    paths = [p for p in sorted(SCANS.glob("*.fits")) if not (OUT / f"{p.name[:5].upper()}.parquet").exists()]
    with ProcessPoolExecutor(6) as ex:
        r = pd.DataFrame(ex.map(detect, paths))
    p = data.load_plates()
    r["d_ra"], r["d_dec"] = r.ra - p.ra_c[r.plate].values, r.dec - p.dec_c[r.plate].values
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
