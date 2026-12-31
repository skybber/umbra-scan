"""Phase 5, EXPLORATORY: share of Gaia stars found on a scan, inside and outside a shadow.

The geosynchronous shadow of XE415 is laid, in plate coordinates, on every scan.
"""
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import analysis as A, compare_hill as H, data, geometry as g

TAP = "https://gea.esac.esa.int/tap-server/tap/async"
CACHE, STARS = data.ROOT / "data" / "interim" / "gaia_full", data.ROOT / "data" / "interim" / "stars"
BINS = [(12, 15), (15, 16), (16, 17), (17, 18), (18, 19), (19, 19.5)]
MATCH_ARCSEC = 4.0


def tap(q, name):
    """Run one asynchronous Gaia query and return the table."""
    body = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", PHASE="RUN", MAXREC=3_000_000, QUERY=q)).encode()
    job = urllib.request.urlopen(TAP, body, timeout=60).geturl()
    for _ in range(100):
        phase = urllib.request.urlopen(job + "/phase", timeout=60).read().decode()
        if phase in ("COMPLETED", "ERROR", "ABORTED"):
            break
        time.sleep(2)
    if phase != "COMPLETED":
        raise RuntimeError(f"{name}: Gaia job {phase}")
    return pd.read_csv(job + "/results/result")


def gaia(plate, ra, dec):
    """All Gaia stars brighter than G = 19.5 on a plate; the row count is checked
    against a separate COUNT query, because the archive truncates silently."""
    path = CACHE / f"{plate}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    where = (f"FROM gaiadr3.gaia_source WHERE phot_g_mean_mag < 19.5 AND "
             f"1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.4f}, {dec:.4f}, 4.4))")
    n = int(tap("SELECT COUNT(*) AS n " + where, plate).n[0])
    d = tap("SELECT ra, dec, pmra, pmdec, phot_g_mean_mag AS g, phot_rp_mean_mag AS rp " + where, plate)
    if len(d) != n:
        raise RuntimeError(f"{plate}: {len(d)} of {n} Gaia rows received")
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path)
    return d


def matched(plate, p):
    """Gaia stars in plate coordinates at the plate's epoch, with a found flag."""
    G = gaia(plate, p.ra_c, p.dec_c)
    dt = (p.mid_hill.year + p.mid_hill.dayofyear / 365.25) - 2016.0
    ra = G.ra + G.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(G.dec))
    G["xi"], G["eta"], _ = data.gnomonic(ra.values, (G.dec + G.pmdec.fillna(0) * dt / 3.6e6).values, p.ra_c, p.dec_c)
    G = G[(G.xi.abs() < 3) & (G.eta.abs() < 3)].copy()
    s = pd.read_parquet(STARS / f"{plate}.parquet")
    tree = cKDTree(s[["xi", "eta"]].values.astype(float) * 3600)
    # remove a smooth residual offset per 0.5 deg tile, measured on bright stars
    pos = G[["xi", "eta"]].values * 3600
    b = (G.g > 13) & (G.g < 16.5)
    d, i = tree.query(pos[b], distance_upper_bound=15)
    k = np.isfinite(d)
    res = tree.data[i[k]] - pos[b][k]
    tile = lambda q: (np.floor((q[:, 0] / 3600 + 3) / .5) * 12 + np.floor((q[:, 1] / 3600 + 3) / .5)).astype(int)
    m = pd.DataFrame(res).groupby(tile(pos[b][k])).median().reindex(range(144)).fillna(pd.Series(np.median(res, 0)))
    pos = pos + m.values[tile(pos)]
    G["found"] = tree.query(pos)[0] < MATCH_ARCSEC
    # chance matches: the same stars displaced by 30 arcsec
    G["chance"] = tree.query(pos + [30, 0])[0] < MATCH_ARCSEC
    return G, float(np.hypot(*np.median(res, 0)))


def main():
    P = data.load_plates()
    xi, eta = A.cell_grid()
    ref = P.loc["XE415"]
    F = H.disc_fraction(g.sky_from_tangent(xi, eta, ref.ra_c, ref.dec_c), ref.mid_hill.to_datetime64(), ref.exp)
    # the Gaia archive aborted the queries for these two star-rich fields
    names = sorted(x.stem for x in STARS.glob("*.parquet") if x.stem not in ("XE395", "XE508"))
    with ThreadPoolExecutor(3) as ex:
        jobs = {n: ex.submit(gaia, n, P.ra_c[n], P.dec_c[n]) for n in names}
    for n, j in jobs.items():
        if j.exception():
            print("left out:", n, j.exception())
    names = [n for n in names if not jobs[n].exception()]
    rows = []
    for n in names:
        G, shift = matched(n, P.loc[n])
        c = (((G.eta + 3) / .1).astype(int).clip(0, 59) * 60 + ((G.xi + 3) / .1).astype(int).clip(0, 59)).values
        f = F[c]
        for lo, hi in BINS:
            k = ((G.g >= lo) & (G.g < hi)).values
            a, b = k & (f > .9), k & (f < .1)
            t = lambda s: (G.found[s].mean() - G.chance[s].mean()) / (1 - G.chance[s].mean())
            rows.append((n, f"{lo}-{hi}", a.sum(), b.sum(), t(a), t(b), t(a) / t(b), G.chance[k].mean(), shift))
    d = pd.DataFrame(rows, columns="plate G stars_in stars_out found_in found_out ratio chance offset_arcsec".split())
    d.to_csv(data.ROOT / "results" / "scan_completeness.csv", index=False, float_format="%.4f")
    for v in ("found_in", "found_out", "ratio"):
        print(v); print(d.pivot(index="plate", columns="G", values=v).round(3).to_string())
    print(d.groupby("plate")[["chance", "offset_arcsec"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
