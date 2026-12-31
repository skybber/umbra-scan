# Sensitivity and controls (Phase 1, blinded)

All numbers come from the 474 plates no tested shadow touches. No in-shadow count of a real shadowed plate was computed.
Sources: `results/calibration.csv`, `false_shadows.csv`, `injections.csv`, `expected_limits.csv`.

## Bottom line

The full decision rule reaches about 80% detection only when **roughly half** of all candidates are flashes at one altitude up to
22,500 km, about **70%** at geosynchronous altitude, and **more than 70%** if altitudes are mixed between 20,000 and 35,000 km.
At 30% flashes it detects at most 1 case in 10. A null result therefore cannot exclude a modest flash population.

![Sensitivity](../figures/sensitivity.png)

| Flashes before masking | 10,000 km | 15,000 | 20,000 | 22,500 | 25,000 | 30,000 | 35,793 | mix 20,000-35,000 |
|---|---|---|---|---|---|---|---|---|
| 5% | 0.7% | 0.4% | 0.8% | 0.4% | 0.2% | 0.7% | 0.3% | 0.8% |
| 10% | 0.6% | 0.8% | 1.0% | 0.8% | 0.8% | 0.3% | 0.5% | 0.5% |
| 20% | 2.1% | 1.8% | 2.0% | 1.7% | 0.6% | 0.4% | 0.4% | 0.3% |
| 30% | 10% | 9.7% | 9.2% | 7.3% | 3.2% | 2.0% | 0.5% | 0.6% |
| 50% | 89% | 90% | 84% | 79% | 46% | 27% | 16% | 6.0% |
| 70% | 100% | 100% | 100% | 100% | 99.7% | 94% | 81% | 62% |

Detection means calibrated global p < 0.01 and < 0.05 after removing any one plate; 1,000 trials per cell. The requirement that both
time sources agree is not simulated, so true rates are slightly lower. With no flashes the rule fires in 0.7% of trials.

## Why the primary statistic is not the plain ratio

On signal-free data the plain observed/expected ratio gave a global p < 0.01 in **22.8%** of trials instead of 1%: a few rich,
strongly clustered plates dominate it, and it detected 70% flashes at 22,500 km only 10.5% of the time. An unclipped weighted score
still gave 4-5%. The robust score (each plate limited to 1.5 sigma) gave 1.7%. The user approved the robust score plus calibration
on 2026-12-31, before any unblinding. The clip, chosen from {none, 3, 2, 1.5}, and the donor number were set on signal-free data.

## Calibration

The untouched plates were split in half 40 times. One half supplied pseudo-data, the other the map, dispersion and null.

| Test | p < 0.01 | p < 0.05 | p < 0.5 |
|---|---|---|---|
| Global, robust score | 1.7% | 6.9% | 53% |
| Fixed 22,500 km | 1.2% | 5.5% | 49% |
| Fixed 35,793 km | 1.1% | 5.2% | 49% |
| Global, plain ratio | 22.8% | 25.7% | 42% |

The global p-value is not uniform as it stands, so it is mapped to the false-alarm rate measured here, and never made smaller. A calibrated
p of 0.01 corresponds to a nominal value of about 0.004-0.005. Two limits: the same 474 plates are reused in every split, so the
1% point is itself uncertain; and it was measured with half-size donor pools. A later check with 70% and 85% pools moved the main p from 0.070 to 0.074 and 0.083,
so the earlier claim here that the mapping is probably conservative was wrong (`docs/REVIEW.md`).

## False shadows

The antisolar point was displaced in 23 ways, along and across the ecliptic, and each false shadow was tested on untouched plates.

- None gave p < 0.01. The smallest nominal global p was 0.018 (calibrated 0.029), for a 40 deg shift west along the ecliptic.
- Nominal p-values lean slightly low (3 of 23 below 0.05; KS p = 0.048). After calibration 2 of 23 are below 0.05.
  The 23 tests overlap and are not independent.
- That 40 deg shift has ratios of 0.74 at 22,500 km and 0.68 at 35,793 km with no real shadow present.
  **Plain ratios well below 1 are therefore ordinary here.**

## Upper limits to expect

If there is no signal, the median 95% upper limit on the flash fraction is about 20-35%, depending on altitude, with a one-sigma
range of roughly 7-47%. These limits hold for one altitude at a time and assume all flashes share it. They do not apply to a mix.
Limits can be lower than the 80% detection point because they test one altitude at 95%, not 81 altitudes at 99%.

## Limitations

- Untouched plates lie farther from the antisolar point. Matching on declination, galactic latitude, exposure and epoch reduces, but
  cannot rule out, a systematic difference.
- Injected flashes follow the average plate map and are independent of each other. Clustered flashes would be harder to detect.
- An object below the assumed altitude can be sunlit inside that altitude's shadow, which weakens a deficit.
