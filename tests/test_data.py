"""One test (at least) per known pitfall in PROMPT.md."""
import inspect
import zipfile

import numpy as np
import pandas as pd
import pytest

from umbra_scan import data, download


@pytest.fixture(scope="module")
def cat():
    return data.load_catalog()


@pytest.fixture(scope="module")
def plates():
    return data.load_plates()


def minutes(x):
    return x.dt.total_seconds() / 60


def test_checksums():
    for (_, _, sub, _), name, digest, _ in download.FILES:
        assert data.sha256(data.RAW / sub / name) == digest


def test_p1_old_times_unused(plates):
    """The scored file still carries superseded dates; our loader must not expose them.

    The brief's '592 of 635 corrected' needs an older catalogue that is not a
    pinned input, so it is not verified here.
    """
    assert set(data.load_scored().columns) == {"ra", "dec", "prob_scored"}
    raw = pd.read_csv(data.VASCO / "vasco_catalog_v2.0.0.csv", usecols=["Name", "NEW_UT"])
    assert raw.groupby("Name").NEW_UT.nunique().max() == 1
    assert (plates.start_vasco == data.parse_time(raw.groupby("Name").NEW_UT.first())).all()


def test_p2_start_versus_midpoint(plates):
    d = minutes(plates.start_vasco - plates.start_hill_nominal).abs()
    assert (d <= 1).sum() == 623
    mid_minus_start = minutes(plates.mid_hill - plates.start_hill_nominal)
    assert mid_minus_start.median() == pytest.approx(plates.exp.median() / 2, abs=2)
    assert (minutes(plates.mid_vasco - plates.start_vasco) == plates.exp / 2).all()


def test_p3_disputed_plates(plates):
    d = minutes(plates.start_vasco - plates.start_hill_nominal).abs()
    assert tuple(d.index[d > 1]) == data.DISPUTED_PLATES
    assert 23 < d[d > 1].min() and d.max() == pytest.approx(240, abs=1)
    # Hill's *final* midpoints side with VASCO for five of the twelve, and
    # differ by more than 5 min on two others.
    f = minutes(plates.mid_vasco - plates.mid_hill).abs()
    assert set(f.index[f > 5]) == (set(data.DISPUTED_PLATES)
        - {"XE098", "XE342", "XE389", "XE400", "XE498"}) | {"XE313", "XE587"}


def test_p4_two_score_versions(cat):
    j = data.join_scored(cat)
    assert j.corr(cat.prob, method="spearman") == pytest.approx(0.90, abs=0.01)
    assert not np.allclose(j.fillna(0), cat.prob, atol=1e-3)


def test_p5_join_and_row_order(cat):
    s = data.load_scored()
    assert not np.allclose(s.ra, cat.ra)
    j = data.join_scored(cat)
    assert len(cat) == 107_875 and j.notna().sum() == 107_874
    bad = cat[j.isna()].iloc[0]
    # The single failure is a corrupted RA in v2.0.0: 10.36 instead of 310.36.
    assert bad.plate == "XE340"
    assert ((s.ra - bad.ra - 300).abs() < 2e-6).sum() == 1


def test_p6_off_plate(cat):
    assert (cat.r_deg > 4.7).sum() == 9
    assert (~cat.on_plate).sum() == 1964


def test_p7_uneven_plates(cat):
    n = cat.groupby("plate").size()
    assert (len(n), n.min(), n.max(), n.median()) == (635, 1, 4166, 131)
    c = cat[cat.on_plate]
    m = np.maximum(c.xi.abs(), c.eta.abs())
    inner = (m < 1.5).sum() / 9
    outer = ((m > 2.5) & (m < 3)).sum() / 11
    assert outer > 1.5 * inner


def test_raw_files_are_pinned_in_manifest():
    m = pd.read_csv(data.ROOT / "data" / "MANIFEST.csv")
    assert len(m) == 8 and m.sha256.str.len().eq(64).all()
