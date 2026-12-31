"""Phase 5, EXPLORATORY: order-of-magnitude brightness, mirror size and trail length of a flash.

Assumes a flat mirror (reflectivity 0.9), a circular orbit, a source near the zenith
moving east, and no reciprocity failure. Star magnitudes are Gaia RP.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import data, geometry as g
from .scan_completeness import gaia
from .scan_stars import OUT as STARS

SUN_MAG, MU = -27.1, 398600.4


def candidate_magnitudes(plate):
    p = data.load_plates().loc[plate]
    G = gaia(plate, p.ra_c, p.dec_c)
    dt = p.mid_hill.year + p.mid_hill.dayofyear / 365.25 - 2016
    ra = G.ra + G.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(G.dec))
    x, e, _ = data.gnomonic(ra.values, (G.dec + G.pmdec.fillna(0) * dt / 3.6e6).values, p.ra_c, p.dec_c)
    s = pd.read_parquet(STARS / f"{plate}.parquet")
    tree = cKDTree(s[["xi", "eta"]].values.astype(float) * 3600)
    k = (abs(x) < 3) & (abs(e) < 3) & G.rp.notna().values
    d, i = tree.query(np.c_[x, e][k] * 3600)
    rp, peak = G.rp.values[k][d < 3], s.peak.values[i[d < 3]]
    b = np.arange(12, 18.6, .5)
    med = np.array([np.median(peak[(rp >= a) & (rp < a + .5)]) for a in b])
    c = data.load_catalog().query("plate == @plate and on_plate")
    d, i = tree.query(c[["xi", "eta"]].values * 3600)
    return np.interp(-s.peak.values[i[d < 6]], -med, b + .25), p.exp * 60


def main():
    m, exp_s = candidate_magnitudes("XE415")
    omega = np.pi * (g.R_SUN_KM / g.AU_KM) ** 2
    rows = []
    for name, mag in (("5th percentile", np.percentile(m, 5)), ("median", np.median(m)), ("plate limit, assumed", 19.0)):
        for h in (20_000, g.GEO_ALTITUDE_KM):
            rate = np.degrees((np.sqrt(MU / (g.R_EARTH_KM + h)) - 0.465 * np.cos(np.radians(g.SITE_LAT_DEG))) / h) * 3600
            for t in (.05, .32, 1.0):
                flash = mag - 2.5 * np.log10(exp_s / t)
                area = 10 ** (-.4 * (flash - SUN_MAG)) * omega * (h * 1e3) ** 2 / .9
                rows.append((name, mag, h, t, flash, 100 * np.sqrt(area), rate * t, rate * t / 1.699))
    d = pd.DataFrame(rows, columns="source star_equivalent_mag altitude_km duration_s flash_mag mirror_side_cm trail_arcsec trail_px".split())
    d.to_csv(data.ROOT / "results" / "flash_model.csv", index=False, float_format="%.3g")
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
