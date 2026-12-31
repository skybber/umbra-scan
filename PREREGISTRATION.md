# Analysis plan, version 1

Fixed under the git tag `prereg-v1`. Unblinding happens only after the user's approval.

## Blinding status

No code run so far has computed, printed or plotted the in-shadow count of a real shadow-touched plate; `cell_counts` refuses those plates
without `--unblind`, and the final script refuses to unblind unless the code, this plan and the calibration match the tag.
Blinding is only partial: the geosynchronous result (ratio 0.85, driven by plate XE415) and the suggested 20,000-25,000 km band
are published and were in the brief. Total candidate numbers over all plates were also seen during data checks.

## Question and data

Are there fewer candidates inside Earth's shadow than expected at some altitude from 5,000 to 35,793 km?

- Candidates: VASCO v2.0.0, inside the central 6 x 6 deg of their plate (1,964 of 107,875 are excluded).
- Times: Hill's midpoints (`plate_times_all.csv`) are primary. VASCO's `NEW_UT` plus half the exposure is the required cross-check.
- Shadow: topocentric, 45 instants per exposure, linear penumbra, Earth radius 6,371 km, on 0.1 deg cells.
- Shadowed plates: all 161 that any tested shadow touches with either time source, allowing +/- 5 min. The other 474 are donors.
  Plates carry weight according to how much the shadow varies across them, so no separate cut on "usable" plates is made.
- Altitudes: 5,000-35,500 km in 500 km steps, 250 km steps from 18,000 to 27,000 km, and 35,793 km: 81 in total.
- The primary test uses no ML score.

## Statistic

For plate *p* and altitude *h*, let *f* be the fraction of the exposure a cell spends in shadow and *q* the normal candidate
distribution. *q* comes from donor plates only, each capped at the weight of 200 candidates, smoothed by 0.3 deg.

- Observed O = sum of *f* over the plate's candidates; expected E = N × mean of *f* under *q*; *s* = variance of *f* under *q*.
- Plate score z = (O − E) / sqrt(s N (D + K N)), clipped to ±1.5. D and K describe clustering and are fitted on donors (2.96, 0.041).
- Combined score Z(h) = Σ a z / sqrt(Σ a²), with a = sqrt(s N / (D + K N)). Negative Z means a deficit.
- R(h) = ΣO / ΣE is reported as a description and for comparison with Hill. It is **not** tested, because its false-alarm rate was
  22.8% at a nominal 1% (`docs/SENSITIVITY.md`). This departs from the brief; the user approved it before unblinding.

E is scaled to each plate's own total, which missing flashes also lower, so 1 − R understates the flash fraction. Upper limits come from injections instead.

## Null distribution and p-values

- In each of 100,000 replicas every real shadow is laid on a donor plate drawn from its 60 nearest in declination, absolute galactic latitude,
  exposure length and epoch. One donor serves all altitudes. Candidate counts are not used for matching. Seed 20261231.
- Local p: rank of Z(h) among replicas. Nominal global p: rank of the smallest local p over all altitudes in the same replicas.
- Reported p-values are calibrated with the fixed table `results/calibration_pvalues.csv` and are never smaller than nominal.

## Tests and decision rule

- **Primary:** calibrated global p over all altitudes.
- **Secondary:** fixed 22,500 km and fixed 35,793 km. They cannot by themselves produce a "signal of interest".

**"Signal of interest"** requires all four:

1. calibrated global p < 0.01 with Hill's times;
2. calibrated global p < 0.05 after removing each single plate in turn;
3. calibrated global p < 0.01 with VASCO's times;
4. nominal global p below that of every one of the 23 false shadows (smallest: 0.018). The first condition nearly guarantees this one.

**Otherwise** the result is null, reported with a 95% upper limit on the flash fraction at each altitude.
A limit is never quoted below the value a one-sigma chance excess would give, so luck cannot pass for precision. The rule reaches
80% detection only near 50% flashes at one altitude up to 22,500 km, near 70% at 35,793 km, and above 70% for mixed altitudes. For smaller
fractions not excluded by the limits, the conclusion is "the data cannot decide", not "there are no flashes".

A signal near 20,000-25,000 km would not be independent confirmation, since that estimate came from the same plates. A deficit would
also not identify its cause: plate defects and sensitivity need the scans of Phase 5.

## Also reported, without affecting the decision

Leave-one-out table with XE415 shown separately; 200 draws of plate times from their stated uncertainties; both ML score versions with a
cut at 0.5; maps of usable plates. Anything else added after unblinding is labelled exploratory.

## Command

```sh
uv run python -m umbra_scan.run --unblind --replicas 100000
```

Without `--unblind` the same code runs on stand-in donor plates and writes to `data/interim/dryrun/`.
