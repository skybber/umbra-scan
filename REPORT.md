# Do POSS-I transients avoid Earth's shadow at some altitude?

**We found no significant deficit of transients in Earth's shadow at any altitude from 5,000 to 35,793 km.** The preregistered global
p-value is 0.067, against a threshold of 0.01, and none of the four conditions for a "signal of interest" is met. The data are weak,
however: the test reliably detects flashes only if they make up roughly half or more of all candidates. The 95% upper limits are 11-46%,
depending on altitude, if all flashes share one altitude. Smaller flash populations are neither shown nor excluded: for them,
**the data cannot decide**.

**The main result is an analysis of VASCO's published catalogue, not of images.** The candidates are taken as VASCO selected them, so it describes that
catalogue and does not establish what the candidates are. Twelve plate scans were examined afterwards, as an exploratory check only (see below).

## Background

Villarroel and colleagues report a strong shadow deficit. Watters et al. [1] dispute it, and Villarroel et al. reply [2]. A modelling paper puts the
characteristic altitude at about 20,000-25,000 km, or more broadly 20,000-35,000 km [3]. Hill [4] corrected the plate times and found a
ratio of 0.85 at geosynchronous altitude, which chance matches about 1 time in 7. Davis [5] also found no plate-by-plate deficit, but
reported the test as underpowered. We scanned altitude, with the plan fixed in advance (`PREREGISTRATION.md`, tag `prereg-v1`).

## Method

- **Data.** VASCO's v2.0.0 catalogue: 107,875 candidates on 635 plates, of which 105,911 lie in the central 6 x 6 degrees. Plate times are Hill's.
- **Shadow.** For each point on a plate we computed the share of the exposure it spent in shadow, as seen from Palomar.
- **Statistic.** On each of the 161 plates some shadow touches, the shadow-weighted count is compared with the count expected from that plate's own total.
  Plates are combined in a weighted score that limits the influence of any one plate. No machine-learning (ML) score is used.
- **Null.** In 100,000 replicas the real shadows were laid on plates the shadow never touches (474 of them), which preserves clustering. The
  global p-value covers all 81 altitudes and is calibrated on signal-free data.

The plain observed/expected ratio is only descriptive. As a test it gave false alarms in 23% of signal-free trials at a nominal 1%, so it was
replaced, with approval, before unblinding (`docs/SENSITIVITY.md`).

## Preregistered results

![Altitude scan](figures/altitude_scan.png)

| Condition for a signal | Result | Met? |
|---|---|---|
| Global p < 0.01, Hill's times | 0.067 | no |
| p < 0.05 after removing any single plate | up to 0.103 (without XE303) | no |
| Global p < 0.01, VASCO's times | 0.094 | no |
| Stronger than all 23 false shadows | nominal 0.049; strongest false shadow 0.018 | no |

| Altitude (km) | Touched plates | Observed | Expected | Ratio | Local p | 95% upper limit on flashes |
|---|---|---|---|---|---|---|
| 10,000 | 74 | 8,671.7 | 8,888.2 | 0.976 | 0.12 | 35% |
| 20,000 | 33 | 2,086.7 | 2,144.2 | 0.973 | 0.49 | 24% |
| 22,500 | 26 | 1,515.8 | 1,549.9 | 0.978 | 0.86 | 11% |
| 25,000 | 24 | 1,099.9 | 1,096.3 | 1.003 | 0.68 | 22% |
| 30,000 | 15 | 633.1 | 577.4 | 1.096 | 0.74 | 22% |
| 35,793 | 9 | 335.7 | 341.7 | 0.982 | 0.30 | 41% |

- **The suggested 20,000-25,000 km band shows nothing.** Local p-values there are 0.49 or higher.
- **The strongest dips are elsewhere,** at 7,000 km (local p 0.0025) and 11,000 km (0.0046). With 81 altitudes tried, dips this deep are
  not rare enough to count.
- **The low limit at 22,500 km is partly luck:** a chance fluctuation toward more candidates pushed it below the 24% expected in advance.
- **XE415** does not drive our result. Without it the global p is unchanged (0.067), and the ratio at 35,793 km moves from 0.98 to 1.03.
- **Plate-time uncertainty** hardly matters: over 200 random draws the central 68% of global p-values is 0.055-0.081.
- **ML scores (secondary).** Keeping only candidates scored 0.5 or higher gives global p = 0.19 with v2.0.0 scores and 0.20 with the older ones.

## Comparison with Hill

We reproduced Hill's headline with our own code, written from his definitions; his code was read but not run. We get 73.4 observed and 86.6
expected, ratio **0.847**, against his 73.5, 86.8 and 0.846. Candidate counts agree exactly on all six plates. With his way of choosing comparison
plates, chance gives so low a ratio 14% of the time, as he found.

| Cumulative change, from our analysis to his (35,793 km) | Ratio | Without XE415 |
|---|---|---|
| Our analysis, 9 plates | 0.982 | 1.029 |
| His selection of 6 plates | 0.962 | 1.048 |
| His treatment of the Sun's disc | 0.961 | 1.047 |
| His map of normal plate density | 0.952 | 1.057 |
| Candidates weighted by ML score | 0.911 | 0.966 |
| His plate centres | 0.847 | 0.984 |
| His assignment of candidates to plates | 0.847 | 0.984 |

Two choices account for most of the gap: **ML weights** and **plate centres**. Hill takes each centre from VASCO's random control points, while we use the archive header.
They differ by a median 0.22 degrees, and by about 0.4 on XE415. This moves both the 6 x 6 degree field and the
expected density. Without ML weights, his method gives 0.885. Both analyses reach the same verdict: no significant deficit.

## Exploratory checks (not preregistered)

**Plate centres.** Because centres mattered, we repeated our whole analysis with the control-point centres. The nominal global p falls from 0.049 to 0.008, again at
7,000 km; at 22,500 km the local p is 0.76. Calibrated with tables built for these centres it is 0.019-0.029. (An earlier version of this report gave 0.013, which
wrongly used the header-centre calibration.) This misses the 0.01 threshold, but it is clearly lower than our main result, and we cannot say which centres are
better. Header centres keep more candidates in the field (105,911 against 100,619).

**Other choices.** After an external review we varied centres, the clip on each plate's score and the number of comparison plates. Over nine combinations the calibrated
global p ranges from 0.02 to 0.09, always with the strongest dip at 6,500-7,000 km. None reaches 0.01 (`results/review_variants.csv`, `docs/REVIEW.md`).

**Plate times.** We compared the corrected times with the telescope's hour angle in Palomar's log, which depends on date, clock time and
pointing. Of 627 plates matched to the log, VASCO's v2.0.0 times agree within 5 minutes on 612 and Hill's on 615, with median differences of 0.1 minutes or less.
Among plates where the two sources differ, the log favours Hill on XE176, XE274, XE484 and XE587, and VASCO on XE217; XE313 is unclear.
On XE200, XE342 and XE400 the sources agree with each other but differ from the log's hour angle by about an hour. XE284, XE515 and XE574 could not be matched.
This is not fully independent: both sources draw partly on the same log, and the log does not say on which side of the meridian the telescope pointed.

**Plate scans.** We downloaded 12 scans: XE415, its seven neighbours, and four similar plates.

- *XE415 records ordinary stars almost equally well in and out of the shadowed area.* This does not test VASCO's candidate selection. Of Gaia stars at G = 17-18 the plate shows 96.2% in the shadowed area and 96.8% outside; at G = 18-19, 81.7% and 84.1%.
  Only at G = 19-19.5 is there a clear difference, 17% against 23%. The same area on nine other plates gives in/out ratios of 0.55-1.12 there, against 0.73 on XE415.
  XE395 and XE508 are not in this comparison, because the Gaia archive aborted our first queries for those star-rich fields.
- *Candidates on XE415 do not visibly avoid the shadow.* Where the shadow lasted the whole exposure there are 93 candidates against 98 expected. Of the
  untouched plates with at least 50 candidates, 32% show a shift at least as large with the same shadow shape.
- *Candidates look alike in and out of shadow.* Brightness, width and elongation do not differ significantly (p = 0.56, 0.20 and 0.10).
- *Some candidates are unusually sharp.* On XE415 27% are narrower than the narrowest tenth of comparable sources. Both a brief flash and an emulsion flaw could cause this.

- *Our own detection did not give a cleaner list.* On six untouched plates it found 81-92% of artificial 17 mag point flashes on four plates and 29% and 76% on the two
  crowded ones, but left 7 to 79 times more candidates than VASCO's list. A simple count-noise estimate suggests it would lower sensitivity, so it was not applied to shadowed plates (`docs/STAGE_A.md`).
- *Blue plates of two fields did not solve this.* They were exposed minutes after the red ones. Removing sources also seen in blue still left 2,403 and 4,810 candidates, against
  418 and 628 in VASCO's list. Only 1-3% of VASCO's candidates have a blue counterpart, which fits brief flashes and red-plate flaws equally well.

These checks do not show whether the candidates are real.

## Limitations

- **Catalogue only.** Uneven detection by VASCO on a particular plate would look like a deficit here, and we could not tell the two apart.
- **Low sensitivity.** The decision rule detects 50% flashes 79-90% of the time up to 22,500 km, but only 16% of the time at 35,793 km. At 30% flashes it
  succeeds at most 1 time in 10. For flashes spread over 20,000-35,000 km it detects even 70% only 62% of the time.
- **Limits depend on the model.** In simulations at four altitudes with flashes added one by one they covered the true fraction in 94-100% of trials
  (`results/review_coverage.csv`), but only for flashes that follow the assumed spatial pattern.
- **Limits apply to one altitude at a time** and not to a mix of altitudes. They assume flashes are independent of each other.
- **Blinding was partial.** Hill's result and the suggested altitude band were known beforehand.
- **Same plates.** All the studies here use the same survey, so they are not independent of each other.
- **Plate defects** and sensitivity variations within a plate were examined only on 12 scans, not on the 161 plates the shadow touches.
- **Not checked:** the statement that v2.0.0 corrected the times of 592 plates needs an older file we did not use. One catalogue row on plate
  XE340 has a right ascension of 10.36 instead of 310.36 degrees and falls outside the field.

## What would settle it

More analysis of this catalogue is unlikely to: only 4 plates are well placed for a geosynchronous test and 15 at 22,500 km. Useful steps are:

1. **Do not expect a microscope alone to settle it.** Hambly and Blair [6] inspected glass copies and judged nine candidates likely to be emulsion
   artefacts. Yang and Villarroel [7] report that the same nine are visible on the original plate, sharper than stars, and conclude that the appearance of a single
   point cannot separate a brief flash from a plate defect. A blind comparison of many candidates with known defects would still be informative.
2. **Use other plates** from before 1957 with many exposures near the antisolar point, which would give an independent test.

## Sources and licences

1. Watters et al., arXiv:2601.21946. 2. Villarroel et al., arXiv:2602.15171. 3. Villarroel et al., arXiv:2609.05105.
4. Hill, Zenodo 10.5281/zenodo.23549537 and github.com/donalhill/poss-transients. 5. Davis, Zenodo record 24840753 (preprint, not refereed).
6. Hambly and Blair 2024, RASTI 3, 73, arXiv:2402.00497. 7. Yang and Villarroel 2026, arXiv:2608.26371 (preprint).
Sources 1-3 and 5 were checked at the level of their abstracts or record descriptions; source 4 in its repository and page.

Data: VASCO-ML catalogue (github.com/dca-doherty/VASCO-ML, MIT). Hill's plate-time tables (CC BY 4.0, credit Donal Hill). Palomar log from VizieR VI/25.
Commits and checksums are in `data/MANIFEST.csv`. Plate scans: Digitized Sky Survey, STScI (twelve red and two blue; checksums in `data/scans_sha256.txt`).
Star positions and magnitudes: ESA Gaia DR3.

Numbers come from `results/summary.json`, `altitude_scan.csv`, `leave_one_out.csv`, `robustness.csv`, `injections.csv`,
`hill_comparison.csv`, `hill_comparison.json`, `hill_per_plate.csv`, `exploratory_centres.json`, `time_check.csv`, `time_check.json`,
`scan_completeness.csv`, `scan_candidates.csv`, `scan_candidates.json`, `stage_a_criteria.csv`, `stage_a_lists.csv`,
`blue_check.csv` and `blue_check.json`.
