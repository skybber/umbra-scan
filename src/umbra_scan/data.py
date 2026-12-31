"""Loading and validation of the pinned input files.

Nothing in this module knows about the Earth's shadow.
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
VASCO, HILL = RAW / "vasco", RAW / "hill"

#: Plates whose NEW_UT differs from Hill's nominal start by more than a minute.
DISPUTED_PLATES = ("XE098", "XE176", "XE217", "XE274", "XE284", "XE342",
                   "XE389", "XE400", "XE484", "XE498", "XE515", "XE574")
TIME_SOURCES = ("vasco", "hill")
HALF_FIELD_DEG = 3.0


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_time(s: pd.Series) -> pd.Series:
    """Parse UT strings; the catalogue mixes HH:MM and HH:MM:SS."""
    return pd.to_datetime(s, format="ISO8601").astype("datetime64[ns]")


def gnomonic(ra, dec, ra_c, dec_c):
    """Tangent-plane offsets (xi east, eta north) in degrees and the angular
    distance from the plate centre in degrees."""
    ra, dec, ra_c, dec_c = map(np.radians, (ra, dec, ra_c, dec_c))
    dra = ra - ra_c
    cosc = np.sin(dec_c) * np.sin(dec) + np.cos(dec_c) * np.cos(dec) * np.cos(dra)
    xi = np.cos(dec) * np.sin(dra) / cosc
    eta = (np.cos(dec_c) * np.sin(dec) - np.sin(dec_c) * np.cos(dec) * np.cos(dra)) / cosc
    return np.degrees(xi), np.degrees(eta), np.degrees(np.arccos(np.clip(cosc, -1, 1)))


def load_catalog() -> pd.DataFrame:
    """VASCO v2.0.0 candidates with plate-frame coordinates.

    ``on_plate`` marks candidates inside the central 6 x 6 degree square.
    """
    cat = pd.read_csv(VASCO / "vasco_catalog_v2.0.0.csv").rename(
        columns={"RA": "ra", "Dec": "dec", "Name": "plate"})
    c = pd.read_csv(HILL / "plate_times_all.csv").set_index("plate").loc[cat.plate]
    cat["xi"], cat["eta"], cat["r_deg"] = gnomonic(
        cat.ra.values, cat.dec.values, c.ra_c.values, c.dec_c.values)
    cat["on_plate"] = ((cat.r_deg < 90) & (cat.xi.abs() <= HALF_FIELD_DEG)
                       & (cat.eta.abs() <= HALF_FIELD_DEG))
    return cat


def load_plates() -> pd.DataFrame:
    """One row per plate: centre, exposure and exposure midpoints.

    ``mid_vasco`` = NEW_UT (a start time) + exposure / 2;
    ``mid_hill``  = Hill's ``ut`` (already a midpoint).
    """
    a = pd.read_csv(HILL / "plate_times_all.csv").set_index("plate")
    n = pd.read_csv(HILL / "plate_times_nominal.csv").set_index("plate")
    post = pd.read_csv(HILL / "plate_time_posterior.csv").set_index("plate")
    cat = pd.read_csv(VASCO / "vasco_catalog_v2.0.0.csv", usecols=["Name", "NEW_UT"])
    p = a[["ra_c", "dec_c", "exp"]].copy()
    p["start_vasco"] = parse_time(cat.groupby("Name").NEW_UT.first())
    p["start_hill_nominal"] = parse_time(n.start)
    p["mid_hill"] = parse_time(a.ut)
    p["mid_vasco"] = p.start_vasco + pd.to_timedelta(p.exp / 2, unit="min")
    p["tau_sigma_min"] = (post.tau_q84 - post.tau_q16) / 2
    return p.sort_index()


def _keys(ra, dec, step=0):
    """Integer micro-degree key for coordinates rounded to 6 decimals."""
    return np.rint(np.asarray(ra) * 1e6).astype(np.int64), np.rint(np.asarray(dec) * 1e6).astype(np.int64)


def load_scored() -> pd.DataFrame:
    with zipfile.ZipFile(VASCO / "scored_catalog.zip") as z, z.open("scored_catalog.csv") as f:
        return pd.read_csv(f, usecols=["ra", "dec", "prob"]).rename(columns={"prob": "prob_scored"})


def join_scored(cat: pd.DataFrame) -> pd.Series:
    """Old ML score aligned to the catalogue; NaN where there is no match.

    Coordinates rounded to 6 decimals can differ by one unit in the last place
    because the files were rounded from different binary values, so a tolerance
    of 1.5e-6 deg is used. Matches are required to be one-to-one.
    """
    s = load_scored()
    lookup = {}
    for i, k in enumerate(zip(*_keys(s.ra, s.dec))):
        lookup.setdefault(k, []).append(i)
    idx = np.full(len(cat), -1)
    for j, (a, d) in enumerate(zip(*_keys(cat.ra, cat.dec))):
        hits = lookup.get((a, d)) or [i for da in (-1, 0, 1) for dd in (-1, 0, 1)
                                      for i in lookup.get((a + da, d + dd), [])]
        if len(hits) == 1:
            idx[j] = hits[0]
        elif len(hits) > 1:
            raise ValueError(f"ambiguous match for catalogue row {j}")
    used = idx[idx >= 0]
    if len(np.unique(used)) != len(used):
        raise ValueError("scored rows matched more than once")
    out = np.where(idx >= 0, s.prob_scored.values[idx], np.nan)
    return pd.Series(out, index=cat.index, name="prob_scored")
