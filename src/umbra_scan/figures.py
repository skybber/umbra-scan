"""Phase 1 figure: detection rate and expected limits (signal-free plates only)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import ROOT


def main():
    d = pd.read_csv(ROOT / "results" / "injections.csv")
    e = pd.read_csv(ROOT / "results" / "expected_limits.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    sel = [("10000", "#7a8fa6"), ("20000", "#2b5c8a"), ("22500", "#3a9188"), ("35793", "#c98a1b"), ("mix", "#b3392f")]
    for a, c in sel:
        x = d[d.true_altitude.astype(str) == a]
        lab = "mix 20,000-35,000 km" if a == "mix" else f"{int(a):,} km"
        ax[0].plot(x.flash_fraction * 100, x.power_full_rule * 100, "o-", color=c, label=lab, ms=4)
    ax[0].axhline(80, color="k", lw=.6, ls="--")
    ax[0].set(xlabel="flashes as % of candidates before masking", ylabel="detected by the decision rule (%)", ylim=(0, 102))
    ax[0].legend(frameon=False, title="true altitude")
    x = e.altitude_km / 1000
    ax[1].fill_between(x, e.limit_if_1sigma_excess * 100, e.limit_if_1sigma_deficit * 100, color="#d5dde6", label="±1σ")
    ax[1].plot(x, e.expected_limit_95 * 100, color="#2b5c8a", label="median")
    ax[1].set(xlabel="altitude above surface (1000 km)", ylabel="expected 95% upper limit (%)", ylim=(0, 100))
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(ROOT / "figures" / f"sensitivity.{ext}", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
