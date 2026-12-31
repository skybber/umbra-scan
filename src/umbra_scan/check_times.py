"""EXPLORATORY, added after unblinding: corrected plate times against Palomar's log.

The log (VizieR VI/25) gives the telescope's hour angle at the start of each red
exposure. It depends on date, clock time and pointing, so a wrong time shows up.
The log gives no east/west sign, so only magnitudes are compared. Not fully
independent: both time sources partly derive from the same log.
"""
import json

import erfa
import numpy as np
import pandas as pd

from . import data, geometry as g


def sexagesimal(s):
    q = s.astype(str).str.extract(r"([+-]?)(\d+)[: ](\d+)(?:[: ]([\d.]+))?")
    v = q[1].astype(float) + q[2].astype(float) / 60 + q[3].astype(float).fillna(0) / 3600
    return v * np.where(q[0] == "-", -1, 1)


def hour_angle(times, ra, dec):
    """Hour angle in hours, -12 to 12, for J2000 pointings."""
    u1, u2 = g._jd(times)
    tt = u2 + g.DELTA_T_S / 86400
    lst = np.degrees(erfa.gst06a(u1, u2, u1, tt)) + g.SITE_LON_DEG
    v = np.einsum("nij,nj->ni", erfa.pnm06a(u1, tt), g.unit_vectors(ra, dec))
    return ((lst - np.degrees(np.arctan2(v[:, 1], v[:, 0])) + 180) % 360 - 180) / 15


def sun_altitude(times):
    s, o = g.sun_position(times), g.site_position(times)
    c = (s * o).sum(1) / np.linalg.norm(s, axis=1) / np.linalg.norm(o, axis=1)
    return np.degrees(np.arcsin(c))


def main():
    p = data.load_plates()
    p["label"] = pd.read_csv(data.HILL / "plate_times_nominal.csv").set_index("plate").label
    log = pd.read_csv(data.HILL / "palomar_log_vi25.csv")
    log["label"] = pd.to_numeric(log.plate_number, errors="coerce")
    log["ha_log"] = sexagesimal(log.red_start_ha)
    log["ra"], log["dec"] = sexagesimal(log.ra_j2000) * 15, sexagesimal(log.dec_j2000)
    for k in data.TIME_SOURCES:
        start = p[f"mid_{k}"] - pd.to_timedelta(p.exp / 2, unit="min")
        p[f"ha_{k}"] = hour_angle(start.values, p.ra_c.values, p.dec_c.values)
        p[f"sun_alt_{k}"] = sun_altitude(p[f"mid_{k}"].values)
    m = p.dropna(subset=["label"]).reset_index().merge(log.dropna(subset=["label"]), on="label")
    sep = np.degrees(np.arccos(np.clip((g.unit_vectors(m.ra_c, m.dec_c) * g.unit_vectors(m.ra, m.dec)).sum(1), -1, 1)))
    m = m[sep < 1.5].drop_duplicates("plate").set_index("plate")
    out = dict(label="exploratory, not preregistered", plates_matched_to_log=len(m))
    for k in data.TIME_SOURCES:
        r = m[f"residual_min_{k}"] = (m[f"ha_{k}"].abs() - m.ha_log.abs()) * 60
        out[k] = dict(median_min=round(float(r.median()), 2), within_5_min=int((r.abs() <= 5).sum()),
                      within_10_min=int((r.abs() <= 10).sum()), highest_sun_altitude_deg=round(float(p[f"sun_alt_{k}"].max()), 1))
    m["source_difference_min"] = (m.mid_vasco - m.mid_hill).dt.total_seconds() / 60
    m[["ha_log", "ha_vasco", "ha_hill", "residual_min_vasco", "residual_min_hill", "source_difference_min",
       "sun_alt_vasco", "sun_alt_hill"]].sort_index().to_csv(data.ROOT / "results" / "time_check.csv", float_format="%.3f")
    out["disputed_plates_not_in_log"] = sorted(set(data.DISPUTED_PLATES) - set(m.index))
    (data.ROOT / "results" / "time_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
