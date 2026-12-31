"""Download the pinned inputs into data/raw, verify checksums, write the manifest.

Existing files are verified, never overwritten.
"""
import csv
import os
import urllib.request

from .data import RAW, ROOT, sha256

V = ("dca-doherty/VASCO-ML", "da491087de97de4e024bb6ba4f7dbe850118e64a", "vasco", "MIT")
H = ("donalhill/poss-transients", "8f2fde1fa7f5f69d32e1e3f348ae59f247ae9d48", "hill",
     "CC BY 4.0 (tables, credit Donal Hill); MIT (code); VizieR VI/25 and header data keep their own terms")
FILES = [
    (V, "vasco_catalog_v2.0.0.csv", "1bcc450108aaad1a50776e3852ccef2b40235dfcc648ba3a35713e5e6f852b2d", "publisher"),
    (V, "alina_control_sample_v2.0.0.csv", "3cc879af1edd8d0a401663bd00505dcc8b93785d676deab0c81b09f79bfdf8ea", "publisher"),
    (V, "scored_catalog.zip", "47ed006dcb5c337659507e5ebed3295d3bd047d66a112ddf5d035ad1003a14df", "first download"),
    (H, "plate_times_all.csv", "f19d7e2aff817becebbdab105d5df30f2403ebf5a1aa7ec91911f06449965e15", "first download"),
    (H, "plate_times_nominal.csv", "96d6cfbcedf6b88119538b4b2f7f626d4181afe42137a5b53c822405ccd18831", "first download"),
    (H, "plate_time_posterior.csv", "d1cb0b615492f4a519028b64187feb96c502b8d8718100e7841d9ad8c9a70bf8", "first download"),
    (H, "xe_headers.parquet", "2350cf76407b8b0c72caed74009e5b632565b2a53189d43c744aa0b202694dcf", "first download"),
    (H, "palomar_log_vi25.csv", "a4832d6286efede337c0b63f73250f9d5514a08ef79437d77e82299cdb106374", "first download"),
]


def main():
    rows = []
    for (repo, commit, sub, lic), name, digest, origin in FILES:
        path = RAW / sub / name
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/data/{name}"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            if sha256(tmp) != digest:
                raise SystemExit(f"checksum mismatch for {url}; left at {tmp}")
            os.replace(tmp, path)
        elif sha256(path) != digest:
            raise SystemExit(f"checksum mismatch for existing file {path}")
        rows.append([f"data/raw/{sub}/{name}", f"github.com/{repo}", commit, digest, origin,
                     path.stat().st_size, lic, url])
    with open(ROOT / "data" / "MANIFEST.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("path repository commit sha256 checksum_origin bytes licence url".split())
        w.writerows(rows)
    print(f"{len(rows)} files verified")


if __name__ == "__main__":
    main()
