"""Phase 5, step 1: sizes of the STScI plate scans (HEAD requests only) and a proposed first set."""
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import analysis as A, data, geometry as g

BASE = "https://archive.stsci.edu/missions/dss/FitsArchive/Palomar_Observatory/XEsurvey/"
DISPUTED = ["XE176", "XE217", "XE274", "XE284", "XE313", "XE484", "XE515", "XE574", "XE587"]


def head(name):
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + name, method="HEAD"), timeout=60) as r:
                n = r.headers.get("Content-Length")
                return name, int(n) if n else None
        except OSError as e:
            err = e
    print("failed:", name, err, file=sys.stderr)
    return name, None


def main():
    html = urllib.request.urlopen(BASE, timeout=90).read().decode("latin-1")
    names = sorted(set(re.findall(r'href="([^"/?]+\.fits[^"/?]*)"', html, re.I)))
    with ThreadPoolExecutor(6) as ex:
        s = pd.DataFrame(ex.map(head, names), columns=["file", "bytes"])
    s["plate"] = s.file.str[:5].str.upper()
    s["extension"] = s.file.str.extract(r"_(\d\d_\d\d)\.fits")[0]
    s.to_csv(data.ROOT / "results" / "scan_sizes.csv", index=False)
    p = data.load_plates()
    s["in_catalogue"] = s.plate.isin(p.index)
    print(s.groupby(["extension", "in_catalogue"]).bytes.agg(["count", "min", "median", "max", "sum"]).to_string())
    print("no size:", s.bytes.isna().sum(), " catalogue plates without a main scan:",
          sorted(set(p.index) - set(s.plate[s.extension == "00_00"])))
    main_ = s[s.extension == "00_00"].drop_duplicates("plate").set_index("plate").bytes
    u = g.unit_vectors(p.ra_c.values, p.dec_c.values)
    i = p.index.get_loc("XE415")
    sep = pd.Series(np.degrees(np.arccos(np.clip(u @ u[i], -1, 1))), p.index).drop("XE415")
    near = sep[sep < 9.5].sort_values()
    t = A.ever_touched(p)
    cov = A.covariates(p)
    like = p.index[~t][A.donor_lists(cov[[i]], cov[~t], 12)[0]].difference(near.index, sort=False)[:4]
    print("neighbours (deg):", near.round(1).to_dict(), "\nuntouched, similar:", list(like))
    sets = {"XE415": ["XE415"], "neighbours": list(near.index), "similar untouched": list(like), "disputed times": DISPUTED}
    for k, v in sets.items():
        print(f"{k}: {len(v)} plates, {main_.reindex(v).sum() / 1e9:.2f} GB, missing {[x for x in v if x not in main_.index]}")


if __name__ == "__main__":
    main()
