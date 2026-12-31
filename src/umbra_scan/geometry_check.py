"""Phase 0 plate counts. Uses plate centres and times only, never candidates."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import data, geometry as g

ALTS = [5000, 10000, 15000, 20000, 22500, 25000, 30000, 35793, 50000]
BRIEF = {5000: (157, 20), 10000: (74, 15), 15000: (51, 19), 20000: (33, 18), 22500: (26, 15),
         25000: (24, 9), 30000: (14, 7), 35793: (9, 4), 50000: (5, 2)}


def _one(args):
    ra, dec, mid, exp, n_inst, endpoints = args
    xi, eta = g.plate_grid()
    f = g.shadow_fraction(g.sky_from_tangent(xi, eta, ra, dec), mid, exp, ALTS, n_inst, endpoints)
    return (f > 0).any(1), ((f > 0.5).mean(1) > 0.05) & ((f < 0.5).mean(1) > 0.05)


def counts(plates, source, n_inst, endpoints, pool):
    args = [(p.ra_c, p.dec_c, getattr(p, f"mid_{source}").to_datetime64(), p.exp, n_inst, endpoints)
            for p in plates.itertuples()]
    r = list(pool.map(_one, args, chunksize=16))
    return np.array([x[0] for x in r]), np.array([x[1] for x in r])


def main():
    plates = data.load_plates()
    rows = []
    with ProcessPoolExecutor(12) as pool:
        for source in data.TIME_SOURCES:
            for n_inst, ends in ((11, True), (45, False)):
                t, u = counts(plates, source, n_inst, ends, pool)
                for i, a in enumerate(ALTS):
                    rows.append((source, n_inst, a, t[:, i].sum(), u[:, i].sum(), *BRIEF[a],
                                 " ".join(plates.index[u[:, i]])))
    df = pd.DataFrame(rows, columns=["time_source", "n_instants", "altitude_km", "touched", "usable",
                                     "brief_touched", "brief_usable", "usable_plates"])
    df.to_csv(data.ROOT / "results" / "geometry_check.csv", index=False)
    print(df.drop(columns="usable_plates").to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
