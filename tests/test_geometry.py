import astropy.units as u
import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import EarthLocation, get_sun
from astropy.time import Time

from umbra_scan import data, geometry as g

T0 = np.datetime64("1953-04-16T05:41:35")


def angle(a, b):
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def test_altitude_is_not_radius():
    assert g.altitude_to_radius(g.GEO_ALTITUDE_KM) == 42_164


def test_site_and_sun_against_astropy():
    jd = Time("1953-04-16T05:41:35", scale="ut1")
    jd.delta_ut1_utc = 0
    loc = EarthLocation(lon=g.SITE_LON_DEG * u.deg, lat=g.SITE_LAT_DEG * u.deg, height=g.SITE_HEIGHT_M * u.m)
    mine = g.site_position(T0)
    lst = Time("1953-04-16T05:41:35", scale="ut1").sidereal_time("mean", longitude=loc.lon, model="IAU2006")
    ra = np.degrees(np.arctan2(mine[1], mine[0])) % 360
    # precession since J2000 moves RA by about 0.6 deg
    assert abs((lst.deg - ra + 180) % 360 - 180) < 0.75
    assert np.linalg.norm(mine) == pytest.approx(np.linalg.norm([loc.x.to_value("km"), loc.y.to_value("km"), loc.z.to_value("km")]), abs=0.01)
    sun = get_sun(Time("1953-04-16T05:42:06", scale="tt")).cartesian.xyz.to_value("km")
    assert angle(g.sun_position(T0), sun) < 0.01


def test_geocentric_shadow_radius_and_centre():
    """Edge radii must match the textbook cone from the Earth's centre."""
    sun = g.sun_position(T0)
    D = np.linalg.norm(sun)
    r = 42_164.0
    # Solve rho = Re -/+ x tan-like slope on the sphere of radius r
    th = np.radians(np.linspace(0, 12, 24001))
    axis = -sun / D
    perp = np.cross(axis, [0, 0, 1.0]); perp /= np.linalg.norm(perp)
    pts = r * (np.cos(th)[:, None] * axis + np.sin(th)[:, None] * perp)
    d = g.shadow_depth(pts, sun)
    umbra, pen = np.degrees(th[d >= 1].max()), np.degrees(th[d > 0].max())
    assert umbra == pytest.approx(8.69 - 0.27, abs=0.03)
    assert pen == pytest.approx(8.69 + 0.27, abs=0.03)
    assert g.shadow_depth(-pts[:1], sun)[0] == 0


@pytest.mark.parametrize("alt", [5_000, 20_000, 35_793])
def test_line_of_sight_lands_on_sphere(alt):
    site = g.site_position(T0)
    dirs = g.unit_vectors(np.array([10.0, 200.0]), np.array([20.0, 40.0]))
    r = g.altitude_to_radius(alt)
    b = dirs @ site
    s = -b + np.sqrt(b * b - site @ site + r * r)
    assert np.all(s > 0)
    assert np.linalg.norm(site + s[:, None] * dirs, axis=1) == pytest.approx(r)


def test_tangent_round_trip_near_pole():
    xi, eta = g.plate_grid(7, 2.9)
    v = g.sky_from_tangent(xi, eta, 2.0, 84.8)
    ra, dec = np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arcsin(v[:, 2]))
    x2, e2, _ = data.gnomonic(ra, dec, 2.0, 84.8)
    assert np.allclose(x2, xi) and np.allclose(e2, eta)


def test_exposure_motion_and_parallax_matter():
    """The shadow drifts with the Sun-fixed frame while the site rotates."""
    sun = g.sun_position(T0)
    ra = np.degrees(np.arctan2(-sun[1], -sun[0])); dec = np.degrees(np.arcsin(-sun[2] / np.linalg.norm(sun)))
    xi, eta = g.plate_grid(30)
    dirs = g.sky_from_tangent(xi, eta, ra + 6, dec + 6)
    topo = g.shadow_fraction(dirs, T0, 45, 35_793, 21)[0]
    geo = g.shadow_fraction(dirs, T0, 45, 35_793, 21, topocentric=False)[0]
    assert abs(topo - geo).max() > 0.2
    short = g.shadow_fraction(dirs, T0, 0.01, 35_793, 3)[0]
    assert ((topo > 0.05) & (topo < 0.95)).sum() > ((short > 0.05) & (short < 0.95)).sum()


def test_plate_counts_match_brief():
    f = data.ROOT / "results" / "geometry_check.csv"
    d = pd.read_csv(f)
    assert (d.touched - d.brief_touched).abs().max() <= 2
    h = d[d.time_source == "hill"]
    assert (h.touched - h.brief_touched).abs().max() <= 1
    assert (h.usable - h.brief_usable).abs().max() <= 1
