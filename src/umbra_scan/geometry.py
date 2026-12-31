"""Topocentric Earth-shadow geometry.

Conventions, used everywhere in this package:

* ``altitude_km`` is height above the surface of a spherical Earth, R_EARTH_KM;
* ``radius_km``  is distance from the Earth's centre = R_EARTH_KM + altitude_km.

Geosynchronous: altitude 35,793 km, radius 42,164 km.

Approximations: the plate times are treated as UT1; TT - UT = 31 s (1950s
value, varies by about 2 s); polar motion and annual aberration (20 arcsec) are
ignored; the shadow body is a sphere without atmosphere; penumbral depth is
linear between the umbral and penumbral edges.
"""
from __future__ import annotations

import erfa
import numpy as np

R_EARTH_KM = 6371.0
R_SUN_KM = 695_700.0
AU_KM = 149_597_870.7
GEO_ALTITUDE_KM = 35_793.0
SITE_LON_DEG, SITE_LAT_DEG, SITE_HEIGHT_M = -116.865, 33.3563, 1706.0
DELTA_T_S = 31.0


def altitude_to_radius(altitude_km):
    return R_EARTH_KM + np.asarray(altitude_km, dtype=float)


def _jd(times):
    t = np.asarray(times, dtype="datetime64[ns]")
    days = (t - np.datetime64("1950-01-01", "ns")) / np.timedelta64(1, "D")
    return np.full(t.shape, 2433282.5), days


def site_position(times):
    """Observatory position in GCRS axes, km. Shape (..., 3)."""
    u1, u2 = _jd(times)
    itrs = erfa.gd2gc(1, np.radians(SITE_LON_DEG), np.radians(SITE_LAT_DEG), SITE_HEIGHT_M) / 1e3
    c2t = erfa.c2t06a(u1, u2 + DELTA_T_S / 86400, u1, u2, 0.0, 0.0)
    return np.einsum("...ji,j->...i", c2t, itrs)


def sun_position(times):
    """Geocentric Sun in GCRS axes, km. Shape (..., 3)."""
    u1, u2 = _jd(times)
    pvh, _ = erfa.epv00(u1, u2 + DELTA_T_S / 86400)
    return -pvh["p"] * AU_KM


def unit_vectors(ra_deg, dec_deg):
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=-1)


def sky_from_tangent(xi_deg, eta_deg, ra_c, dec_c):
    """Unit vectors for tangent-plane offsets around a plate centre."""
    a, d = np.radians(ra_c), np.radians(dec_c)
    c = unit_vectors(ra_c, dec_c)
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    v = (c + np.radians(xi_deg)[..., None] * east + np.radians(eta_deg)[..., None] * north)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _depth(x, rho, dist):
    """Shadow depth from distance along (x) and from (rho) the shadow axis."""
    umbra = R_EARTH_KM - x * (R_SUN_KM - R_EARTH_KM) / dist
    penumbra = R_EARTH_KM + x * (R_SUN_KM + R_EARTH_KM) / dist
    depth = np.clip((penumbra - rho) / np.where(x > 0, penumbra - umbra, 1.0), 0.0, 1.0)
    return np.where(x > 0, depth, 0.0)


def shadow_depth(points_km, sun_km):
    """1 in the umbra, 0 in full sunlight, linear in between."""
    dist = np.linalg.norm(sun_km)
    x = points_km @ (-sun_km / dist)
    rho = np.sqrt(np.maximum(np.einsum("...i,...i", points_km, points_km) - x * x, 0.0))
    return _depth(x, rho, dist)


def exposure_instants(mid, exp_min, n, endpoints=False):
    """Instants spanning the exposure: bin centres, or linspace with both ends."""
    f = np.linspace(-0.5, 0.5, n) if endpoints else (np.arange(n) + 0.5) / n - 0.5
    ns = np.rint(f * exp_min * 60e9).astype("timedelta64[ns]")
    return np.datetime64(mid, "ns") + ns


def _may_reach(u, site, sun_km, radii):
    """Conservative test, per radius, whether any point could be in penumbra.

    Uses the slant ranges at the directions' extreme elevations, so the bound
    holds for any bundle narrower than a hemisphere.
    """
    c = u.mean(0)
    c /= np.linalg.norm(c)
    cos_w = np.clip((u @ c).min(), -1, 1)
    b, cc = u @ site, site @ site
    smax = -b.min() + np.sqrt(b.min() ** 2 - cc + radii ** 2)
    smin = -b.max() + np.sqrt(b.max() ** 2 - cc + radii ** 2)
    bc = c @ site
    sc = -bc + np.sqrt(bc * bc - cc + radii ** 2)
    # farthest any point can be from the central point
    reach = np.maximum(smax - sc, sc - smin) + smax * np.sqrt(2 * (1 - cos_w))
    dist = np.linalg.norm(sun_km)
    axis = -sun_km / dist
    pts = site + sc[:, None] * c
    x = pts @ axis
    rho = np.sqrt(np.maximum((pts * pts).sum(1) - x * x, 0))
    pen = R_EARTH_KM + (x + reach) * (R_SUN_KM + R_EARTH_KM) / dist
    return (x + reach > 0) & (rho - reach <= pen)


def shadow_fraction(u, mid, exp_min, altitudes_km, n_instants=45, endpoints=False,
                    topocentric=True, sun_transform=None):
    """Fraction of the exposure each direction spends in shadow.

    ``u``: unit vectors (N, 3). Returns (n_altitudes, N). ``sun_transform`` is
    an optional 3x3 rotation of the Sun vector, used for false shadows.
    """
    times = exposure_instants(mid, exp_min, n_instants, endpoints)
    sites, suns = site_position(times), sun_position(times)
    if sun_transform is not None:
        suns = suns @ np.asarray(sun_transform).T
    if not topocentric:
        sites = np.zeros_like(sites)
    radii = altitude_to_radius(np.atleast_1d(altitudes_km))
    out = np.zeros((len(radii), len(u)))
    for site, sun in zip(sites, suns):
        b = u @ site
        c = site @ site
        # Skip altitudes whose shadow cannot reach any direction. For the rest,
        # points site + s u lie on a sphere of radius r, so only their distance
        # x along the shadow axis is needed: rho^2 = r^2 - x^2.
        near = np.flatnonzero(_may_reach(u, site, sun, radii))
        if not len(near):
            continue
        dist = np.linalg.norm(sun)
        axis = -sun / dist
        disc, ua, xs = b * b - c, u @ axis, site @ axis
        ku, kp = (R_SUN_KM - R_EARTH_KM) / dist, (R_SUN_KM + R_EARTH_KM) / dist
        for i in near:                      # small arrays stay in the CPU cache
            r2 = radii[i] ** 2
            x = xs + (np.sqrt(disc + r2) - b) * ua
            if x.max() <= 0:
                continue
            rho = np.sqrt(np.maximum(r2 - x * x, 0.0))
            pos = np.maximum(x, 0.0)
            depth = (R_EARTH_KM + pos * kp - rho) / np.maximum(pos * (ku + kp), 1e-9)
            out[i] += np.minimum(np.maximum(depth, 0.0), 1.0) * (x > 0)
    return out / n_instants


def plate_grid(n=60, half=2.95):
    g = np.linspace(-half, half, n)
    xi, eta = np.meshgrid(g, g)
    return xi.ravel(), eta.ravel()
