"""The preregistered analysis in one command.

    python -m umbra_scan.run              dry run: donor plates stand in for the shadowed ones
    python -m umbra_scan.run --unblind    the real thing; needs the tag prereg-v1
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import analysis as A, data, sensitivity as S

SEED = S.SEED
N_TIME_DRAWS = 200
W = {}


def git(*a):
    return subprocess.run(["git", *a], cwd=data.ROOT, capture_output=True, text=True).stdout.strip()


def check_unblinding_allowed():
    if not git("tag", "-l", "prereg-v1"):
        raise SystemExit("refusing to unblind: tag prereg-v1 does not exist")
    if git("diff", "prereg-v1", "--", "PREREGISTRATION.md", "src", "results/calibration_pvalues.csv", "uv.lock"):
        raise SystemExit("refusing to unblind: plan, code or calibration differ from prereg-v1")


class Analysis:
    """One complete analysis for given shadow midpoints and candidate selection."""

    def __init__(self, base, mids, cat, unblind, n_rep, seed, stand_in, with_ratio=False):
        self.base, pl, t = base, base["plates"], base["t"]
        tn, dn = pl.index[t], pl.index[~t]
        C = A.cell_counts(cat, dn, tn)
        self.C, self.N, self.q = C, C.sum(1), A.density_map(C)
        self.F = A.shapes(pl[t], mids, cache=False)
        self.sh = A.ShapeSet(self.F, self.q)
        self.O = self.sh.observed(C)
        self.DK = A.fit_overdispersion(self.sh, C, self.O)
        self.L = A.donor_lists(base["cov"][t], base["cov"][~t])
        self.rep = A.Replicas(self.sh, self.O, self.N, self.L, self.DK, n_rep, seed)
        self.null = A.Null(self.rep.Z())
        self.Ct = A.cell_counts(cat, tn, tn, unblind=True) if unblind else C[stand_in]
        self.No, self.Oo = self.Ct.sum(1), self.sh.observed_own(self.Ct)
        self.z, self.r = A.statistic(self.Oo, self.No[:, None], self.sh.e, self.sh.s, self.DK)
        self.p_local = self.null.local_p(self.z)[0]
        self.p_global = float(self.null.global_p(self.z)[0])


def headline(a, cal):
    out = dict(global_p_nominal=a.p_global, global_p=float(cal(a.p_global)),
               best_altitude_km=float(A.ALTITUDES[a.p_local.argmin()]))
    for x, c in ((22_500, "p_22500"), (35_793, "p_35793")):
        h = int(np.argmin(abs(A.ALTITUDES - x)))
        out[f"ratio_{x}"], out[c] = float(a.r[h]), float(cal(a.p_local[h], c))
    return out


def _limit(h):
    s, a = W["s"], W["a"]
    x = S.limit_samples(s, h, 4000)
    # Power-constrained: a lucky excess may not push the limit below what a
    # one-sigma excess would give.
    lims = [S.upper_limit(x, a.z[h]), S.upper_limit(x, np.quantile(x[0], 0.84))]
    return np.nan if np.isnan(lims[0]) else np.nanmax(lims)


def _time_draw(i):
    pl, t = W["base"]["plates"], W["base"]["t"]
    rng = np.random.default_rng([SEED, 21, i])
    shift = rng.normal(0, pl.tau_sigma_min[t].values)
    mids = (pl.mid_hill[t] + pd.to_timedelta(shift, unit="min")).values
    a = Analysis(W["base"], mids, W["cat"], W["unblind"], 5000, [SEED, 22, i], W["stand_in"])
    return headline(a, W["cal"])


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_scan(scan, band, figs):
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 9), sharex=True)
    x = scan.altitude_km / 1000
    ax[0].fill_between(x, band[0], band[4], color="#d5dde6", label="null 95%")
    ax[0].fill_between(x, band[1], band[3], color="#a9b8c8", label="null 68%")
    ax[0].plot(x, scan.ratio, color="#b3392f", label="observed / expected")
    ax[0].axhline(1, color="k", lw=.6); ax[0].set_ylabel("R(h)"); ax[0].legend(frameon=False)
    ax[1].semilogy(x, scan.p_local, color="#2b5c8a"); ax[1].axhline(.01, color="k", lw=.6, ls="--")
    ax[1].set_ylabel("local p (nominal)")
    ax[2].plot(x, scan.upper_limit_95, color="#2b5c8a"); ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("95% upper limit on\nflash fraction"); ax[2].set_xlabel("altitude above surface (1000 km)")
    save(fig, figs, "altitude_scan")


def plot_maps(a, names, figs, alt, stand_in):
    h = int(np.argmin(abs(A.ALTITUDES - alt)))
    f = a.F[:, h]
    use = np.flatnonzero(((f > .5).mean(1) > .05) & ((f < .5).mean(1) > .05))
    n = int(np.ceil(len(use) / 5))
    fig, axes = plt.subplots(n, 5, figsize=(13, 2.7 * n), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    c = (np.arange(60) + .5) * .1 - 3
    for ax, p in zip(axes.flat, use):
        ax.axis("on"); ax.set_aspect("equal"); ax.set_title(f"{names[p]}{' shadow, stand-in data' if stand_in else ''} (N = {int(a.No[p])})", fontsize=8)
        img = f[p].reshape(60, 60)
        ax.contourf(c, c, img, levels=[.05, .5, .95, 1.01], colors=["#e4e9ef", "#c0ccd9", "#8fa3b8"])
        ax.contour(c, c, img, levels=[.5], colors="k", linewidths=.8)
        k = np.flatnonzero(a.Ct[p]); ax.plot(c[k % 60], c[k // 60], ".", ms=2, color="#b3392f")
        ax.set_xlim(3, -3); ax.set_ylim(-3, 3); ax.tick_params(labelsize=6)
    save(fig, figs, f"plates_{alt}km")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unblind", action="store_true")
    ap.add_argument("--replicas", type=int, default=100_000)
    o = ap.parse_args()
    if o.unblind:
        check_unblinding_allowed()
    out = data.ROOT / "results" if o.unblind else data.ROOT / "data" / "interim" / "dryrun"
    figs = data.ROOT / "figures" if o.unblind else out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plates, cat = data.load_plates(), data.load_catalog()
    t = A.ever_touched(plates)
    base = dict(plates=plates, t=t, cov=A.covariates(plates))
    L = A.donor_lists(base["cov"][t], base["cov"][~t])
    stand_in = L[np.arange(t.sum()), np.random.default_rng([SEED, 99]).integers(L.shape[1], size=t.sum())]
    cal, names = A.Calibration(), plates.index[t]
    primary = cat.drop(columns="prob")                 # the primary test never sees an ML score

    def run(mids, c, tag, n):
        return Analysis(base, mids, c, o.unblind, n, [SEED, 10, tag], stand_in)

    a = run(plates.mid_hill[t].values, primary, 0, o.replicas)
    head = headline(a, cal)
    with np.errstate(invalid="ignore"):
        band = np.nanquantile(a.rep.R()[:20_000], [.025, .16, .5, .84, .975], axis=0)
    s = dict(sh=a.sh, q=a.q, F=a.F, L=a.L, N=a.N, O=a.O, DK=a.DK)
    W.update(s=s, a=a, base=base, cat=primary, unblind=o.unblind, stand_in=stand_in, cal=cal)
    with mp.get_context("fork").Pool(12) as pool:
        ul = pool.map_async(_limit, range(len(A.ALTITUDES)), chunksize=1)
        draws = pd.DataFrame(pool.map(_time_draw, range(N_TIME_DRAWS), chunksize=2))
        ul = ul.get()
    f = a.F
    scan = pd.DataFrame(dict(
        altitude_km=A.ALTITUDES, plates_touched=(f > 0).any(2).sum(0),
        plates_usable=(((f > .5).mean(2) > .05) & ((f < .5).mean(2) > .05)).sum(0),
        observed=a.Oo.sum(0), expected=(a.No[:, None] * a.sh.e).sum(0), ratio=a.r, z=a.z,
        p_local=a.p_local, upper_limit_95=ul, null_ratio_lo95=band[0], null_ratio_hi95=band[4]))
    scan.to_csv(out / "altitude_scan.csv", index=False, float_format="%.6g")

    loo = S.loo_global(a.sh, S.loo_nulls(a.sh, a.rep, 20_000), a.DK, a.Oo, a.No)
    h = [int(np.argmin(abs(A.ALTITUDES - x))) for x in (22_500, 35_793)]
    rows = []
    for p, pg in loo.items():
        k = np.arange(a.sh.P) != p
        _, r = A.statistic(a.Oo[k], a.No[k][:, None], a.sh.e[k], a.sh.s[k], a.DK)
        rows.append((names[p], a.No[p], pg, float(cal(pg)), r[h[0]], r[h[1]]))
    lo = pd.DataFrame(rows, columns="plate candidates global_p_nominal global_p ratio_22500 ratio_35793".split())
    lo.to_csv(out / "leave_one_out.csv", index=False, float_format="%.6g")

    cat["prob_scored"] = data.join_scored(cat)
    rob = [dict(variant="Hill midpoints (primary)", kind="time", **head)]
    v = run(plates.mid_vasco[t].values, primary, 1, 50_000)
    vh = headline(v, cal)
    rob.append(dict(variant="VASCO v2.0.0 start + exposure/2", kind="time", **vh))
    for q in (.16, .5, .84):
        rob.append(dict(variant=f"random time draws, quantile {q}", kind="time", **draws.quantile(q).to_dict()))
    for col, name in (("prob", "v2.0.0 score"), ("prob_scored", "scored_catalog score")):
        x = run(plates.mid_hill[t].values, cat[cat[col] >= .5], 2 if col == "prob" else 3, 50_000)
        rob.append(dict(variant=f"{name} >= 0.5", kind="ML (secondary)", **headline(x, cal)))
    pd.DataFrame(rob).to_csv(out / "robustness.csv", index=False, float_format="%.6g")

    fs = pd.read_csv(data.ROOT / "results" / "false_shadows.csv")
    checks = {"global_p_below_0.01": head["global_p"] < .01,
              "survives_every_single_plate_removal": bool(lo.global_p.max() < S.LOO_P),
              "holds_with_vasco_times": vh["global_p"] < .01,
              "stronger_than_every_false_shadow": bool(a.p_global < fs.p_global.min())}
    summary = dict(mode="unblinded" if o.unblind else "DRY RUN, stand-in plates", primary=head,
                   checks=checks, signal_of_interest=all(checks.values()),
                   worst_leave_one_out=lo.loc[lo.global_p.idxmax(), ["plate", "global_p"]].to_dict(),
                   without_XE415=lo[lo.plate == "XE415"].iloc[0].to_dict() if (lo.plate == "XE415").any() else None,
                   dispersion_D_K=a.DK, replicas=o.replicas, seed=SEED, touched_plates=int(t.sum()),
                   donor_plates=int((~t).sum()), code_version=git("rev-parse", "HEAD"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    plot_scan(scan, band, figs)
    for alt in (22_500, 35_793):
        plot_maps(a, names, figs, alt, not o.unblind)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
