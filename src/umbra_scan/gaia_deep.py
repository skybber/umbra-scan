"""Gaia stars to G = 20.7 on the development plates, fetched in sky tiles with row-count checks."""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import data, geometry as g
from .scan_completeness import tap

DEV_PLATES = ("XE359", "XE395", "XE474", "XE477", "XE487", "XE508")
CACHE = data.ROOT / "data" / "interim" / "gaia_deep"
EDGES = np.linspace(-3.45, 3.45, 5)          # 4 x 4 tangent-plane tiles, deg


def fetch(job):
    plate, i, j = job
    path = CACHE / f"{plate}_{i}{j}.parquet"
    if path.exists():
        return plate, f"{i}{j}", len(pd.read_parquet(path, columns=["ra"])), None
    p = data.load_plates().loc[plate]
    # circles covering each tile: the archive handles circles quickly, polygons not
    mid = (EDGES[:-1] + EDGES[1:]) / 2
    v = g.sky_from_tangent(mid[[i]], mid[[j]], p.ra_c, p.dec_c)[0]
    ra, dec = np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))
    where = (f"FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.5f}, {dec:.5f}, 1.25)) "
             "AND phot_g_mean_mag < 20.7")
    err = None
    for _ in range(2):
        try:
            n = int(tap("SELECT COUNT(*) AS n " + where, plate).n[0])
            d = tap("SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag AS g, phot_rp_mean_mag AS rp " + where, plate)
            if len(d) != n:
                raise RuntimeError(f"{len(d)} of {n} rows")
            CACHE.mkdir(parents=True, exist_ok=True)
            d.astype({c: "float32" for c in ("pmra", "pmdec", "g", "rp")}).to_parquet(path)
            return plate, f"{i}{j}", n, None
        except Exception as e:
            err = str(e)
    return plate, f"{i}{j}", 0, err


def load(plate):
    parts = [pd.read_parquet(CACHE / f"{plate}_{i}{j}.parquet") for i in range(4) for j in range(4)]
    return pd.concat(parts, ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)


if __name__ == "__main__":
    plates = sys.argv[1:] or DEV_PLATES
    jobs = [(p, i, j) for p in plates for i in range(4) for j in range(4)]
    with ThreadPoolExecutor(6) as ex:
        r = pd.DataFrame(ex.map(fetch, jobs), columns=["plate", "tile", "rows", "error"])
    print(r.groupby("plate").rows.agg(["sum", "min", "max"]).to_string())
    print(r[r.error.notna()].to_string())
