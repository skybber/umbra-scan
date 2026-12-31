"""Phase 5 planning: smallest flash fraction a new detection could find (geometry only, no candidates).

First-order score-test approximation, phi = 2.49 / sqrt(sum of s N / (D + K N)), i.e. one-sided 5% test, 80% power,
at one fixed altitude, with N candidates per plate and Var(U) = s N (D + K N).
"""
import numpy as np
import pandas as pd

from . import analysis as A, data


def main():
    p = data.load_plates()
    t = A.ever_touched(p)
    F, names = A.shapes(p[t], p.mid_hill[t].values), p.index[t]
    s = np.asarray(F).var(2)
    f = np.asarray(F)
    use = ((f > .5).mean(2) > .05) & ((f < .5).mean(2) > .05)
    rows, sets = [], {}
    for h in (20_000, 22_500, 25_000, 30_000, 35_793):
        j = int(np.argmin(abs(A.ALTITUDES - h)))
        sets[h] = list(names[use[:, j]])
        for label, sel in (("XE415 only", names == "XE415"), ("usable plates", use[:, j]), ("all touched", s[:, j] > 0)):
            for noise, D, K in (("as now", 2.96, .0409), ("half the clustering", 1.98, .0204), ("none (ideal)", 1.0, 0.0)):
                phi = [2.49 / np.sqrt(max((s[sel, j] * N / (D + K * N)).sum(), 1e-9)) for N in (50, 130, 300)]
                rows.append((h, label, int(np.sum(sel)), noise, *[x if x < 1 else np.nan for x in phi]))
    d = pd.DataFrame(rows, columns="altitude_km plates_used n_plates clustering phi80_N50 phi80_N130 phi80_N300".split())
    d.to_csv(data.ROOT / "results" / "design_power.csv", index=False, float_format="%.3f")
    print(d.round(2).to_string(index=False))
    sz = pd.read_csv(data.ROOT / "results" / "scan_sizes.csv")
    b = sz[(sz.bytes > 3.9e8) & (sz.bytes < 4e8)].groupby("plate").bytes.min()
    have = {x.name[:5].upper() for x in (data.RAW / "scans").glob("*.fits")}
    band = sorted(set().union(*sets.values()))
    for k, v in {**sets, "union 20,000-35,793": band}.items():
        print(k, len(v), "plates, have", sorted(set(v) & have), f"to get {b.reindex(sorted(set(v) - have)).sum() / 1e9:.1f} GB", "" if k in sets else v)


if __name__ == "__main__":
    main()
