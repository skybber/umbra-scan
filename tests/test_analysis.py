import inspect

import numpy as np
import pandas as pd
import pytest

from umbra_scan import analysis as A, data, geometry as g, run, sensitivity as S


@pytest.fixture(scope="module")
def s():
    x = S.setup()
    S.prepare_injections(x, 4000)
    return x


def test_altitude_grid():
    a = A.ALTITUDES
    assert a[0] == 5000 and a[-1] == 35_793 and len(a) == 81
    assert set(np.diff(a[(a >= 18_000) & (a <= 27_000)])) == {250}


def test_touched_plates_are_sealed(s):
    names = s["plates"].index
    with pytest.raises(A.BlindingError):
        A.cell_counts(data.load_catalog(), names, names[s["t"]])
    default = inspect.signature(A.cell_counts).parameters["unblind"].default
    assert default is False


def test_donors_never_touched(s):
    """No donor has any shadow at any altitude with either time source."""
    pl = s["plates"][~s["t"]]
    for src in data.TIME_SOURCES:
        assert not (A.shapes(s["plates"], s["plates"][f"mid_{src}"].values)[~s["t"]] > 0).any()
    assert len(pl) == 474


def test_p8_primary_does_not_need_ml_score(s):
    cat = data.load_catalog()
    tn, dn = s["plates"].index[s["t"]], s["plates"].index[~s["t"]]
    assert (A.cell_counts(cat.drop(columns="prob"), dn, tn) == s["C"]).all()
    assert "prob" not in inspect.getsource(A)


def test_skipping_far_plates_is_exact():
    """Brute-force 3-D points must agree with the shortcut formula."""
    xi, eta = g.plate_grid(12)
    pl = data.load_plates().iloc[::9]
    for p in pl.itertuples():
        u = g.sky_from_tangent(xi, eta, p.ra_c, p.dec_c)
        fast = g.shadow_fraction(u, p.mid_hill, p.exp, [5000, 20_000, 35_793], 5)
        slow = np.zeros_like(fast)
        for t in g.exposure_instants(p.mid_hill, p.exp, 5):
            o, sun = g.site_position(t), g.sun_position(t)
            for i, h in enumerate((5000, 20_000, 35_793)):
                r, b = g.altitude_to_radius(h), u @ o
                sl = -b + np.sqrt(b * b - o @ o + r * r)
                slow[i] += g.shadow_depth(o + sl[:, None] * u, sun) / 5
        assert np.allclose(fast, slow, atol=1e-7)


def test_full_mask_gives_deficit_and_sign(s):
    sh = s["sh"]
    N = np.full(sh.P, 200.0)
    O = N[:, None] * sh.e
    z, r = A.statistic(O, N[:, None], sh.e, sh.s, s["DK"])
    assert np.allclose(z, 0, atol=1e-3) and np.nanmax(abs(r - 1)) < 1e-5
    z, r = A.statistic(O * .5, N[:, None], sh.e, sh.s, s["DK"])
    assert (z <= 0).all() and np.allclose(r[np.isfinite(r)], .5)


def test_replicas_match_direct_sum(s):
    rep = A.Replicas(s["sh"], s["O"], s["N"], s["L"], s["DK"], 5, 3)
    p = np.arange(s["sh"].P)
    d = rep.flat[2] - p * len(s["N"])
    z, _ = A.statistic(s["O"][p, :, d], s["N"][d][:, None], s["sh"].e, s["sh"].s, s["DK"])
    assert np.allclose(rep.Z()[2], z, atol=1e-3)
    k = p != 7
    z, _ = A.statistic(s["O"][p, :, d][k], s["N"][d][k][:, None], s["sh"].e[k], s["sh"].s[k], s["DK"])
    assert np.allclose(rep.Z_without(7)[2], z, atol=1e-3)


def test_null_pvalues_uniform_by_construction(s):
    n = s["null"]
    p = n.global_p(n.Z)
    assert abs((p < .05).mean() - .05) < .01


def test_injection_masks_shadow(s):
    Fc = np.ascontiguousarray(np.asarray(s["F"]).transpose(0, 2, 1))
    N = np.full(len(Fc), 5000)
    h = int(np.argmin(abs(A.ALTITUDES - 22_500)))
    dO, dN = S.inject(np.random.default_rng(1), Fc, N, .5, 22_500, s["cdf"])
    f, q = np.asarray(s["F"][:, h], float), s["q"]
    assert dN.sum() == pytest.approx((5000 * ((1 - f) @ q)).sum(), rel=.01)
    assert dO[:, h].sum() == pytest.approx((5000 * ((1 - f) * f) @ q).sum(), rel=.05)


def test_upper_limit_covers_injected_fraction(s):
    """A 95% limit must lie below the true fraction in about 5% of trials."""
    h = int(np.argmin(abs(A.ALTITUDES - 22_500)))
    x = S.limit_samples(s, h, 2000)
    y = S.limit_samples(dict(s, L=s["L"][:, ::-1]), h, 300)
    i = int(np.argmin(abs(S.UL_PHIS - .3)))
    ul = np.array([S.upper_limit(x, z) for z in y[i]])
    assert (ul < .3).mean() < .09


def test_unblinding_needs_tag_and_clean_code(monkeypatch):
    monkeypatch.setattr(run, "git", lambda *a: "")
    with pytest.raises(SystemExit):
        run.check_unblinding_allowed()
    monkeypatch.setattr(run, "git", lambda *a: "prereg-v1" if a[0] == "tag" else "changed")
    with pytest.raises(SystemExit):
        run.check_unblinding_allowed()


def test_hill_headline_is_reproduced():
    import json
    r = json.loads((data.ROOT / "results" / "hill_comparison.json").read_text())
    assert r["reproduced"]["observed"] == pytest.approx(73.47, abs=.5)
    assert r["reproduced"]["expected"] == pytest.approx(86.83, abs=.5)
    p = pd.read_csv(data.ROOT / "results" / "hill_per_plate.csv")
    assert (p.n == p.hill_n).all() and len(p) == 6


def test_hour_angle_is_zero_on_the_meridian():
    from umbra_scan.check_times import hour_angle
    t = np.array(["1953-04-16T05:41:35"], "datetime64[ns]")
    o = g.site_position(t)[0]                  # the zenith, in J2000 axes
    ra, dec = np.degrees(np.arctan2(o[1], o[0])), np.degrees(np.arcsin(o[2] / np.linalg.norm(o)))
    assert abs(hour_angle(t, np.array([ra]), np.array([dec]))[0]) < 0.002
    later = hour_angle(t + np.timedelta64(60, "m"), np.array([ra]), np.array([dec]))[0]
    assert later == pytest.approx(1.0027, abs=0.002)
