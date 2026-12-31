# Independent analysis of POSS-I transients: does the Earth-shadow deficit depend on assumed altitude?

## Task

Carry out an independent statistical analysis of 107,875 candidate short flashes ("transients") on the red plates of the first Palomar Observatory Sky Survey (POSS-I, 1949–1957). The main question:

> Are there fewer transients inside Earth's shadow than chance allows, for some altitude between 5,000 and 35,793 km, once clustering of candidates, plate-to-plate sensitivity and the number of altitudes tried are accounted for?

The goal is an honest answer, not to confirm or debunk artificial objects. A null result with well-measured sensitivity is a full result.

**Language:** everything the project produces is in English: code, comments, documents, figure and table labels, logs, commit messages and file names. When you talk to me in the terminal, use the language I write in.

## Background

- **VASCO** (Villarroel, Bruehl, Doherty et al.) reports a strong shadow deficit at geosynchronous altitude, 7.6 to 22 sigma.
- **Watters et al.** (arXiv:2601.21946) dispute this. VASCO's response: arXiv:2602.15171.
- **Donal Hill** (October 2026, Zenodo 10.5281/zenodo.23549537) corrected the plate times and the geometry. Comparing within plates, he found a ratio of 0.85 on six plates, which chance produces about 1 time in 7. Nearly all of the shortfall rests on plate XE415; without it the ratio is 0.99. **He tested geosynchronous altitude only.**
- **Villarroel et al.** (arXiv:2609.05105) estimate an altitude of 20,000–25,000 km, with a broader range of 20,000–35,000 km. The estimate comes from the same plates, so a signal in this band is **not independent confirmation**.
- **Joshua Davis** (Zenodo record 24840753) also found no plate-by-plate deficit, but his power control failed. We must therefore measure sensitivity before looking at the result.

This is a literature summary, not verified truth. Check any of it against the source before using it in the report.

## Environment

Linux, Ryzen 9 7900 (12 cores), RX 9070 XT. Find out the RAM, free disk space and Python version yourself. Phases 0–4 do not need the GPU.

## Data

Download into `data/raw/`, pin to these commits, record SHA-256 checksums, and never modify the files:

| Repository | Commit | Files to use |
|---|---|---|
| `github.com/dca-doherty/VASCO-ML` | `da491087de97de4e024bb6ba4f7dbe850118e64a` | `data/vasco_catalog_v2.0.0.csv`, `data/alina_control_sample_v2.0.0.csv`, `data/scored_catalog.zip` |
| `github.com/donalhill/poss-transients` | `8f2fde1fa7f5f69d32e1e3f348ae59f247ae9d48` | only `data/plate_times_all.csv`, `plate_times_nominal.csv`, `plate_time_posterior.csv`, `xe_headers.parquet`, `palomar_log_vi25.csv` |

Checksums published by VASCO:
- `vasco_catalog_v2.0.0.csv`: `1bcc450108aaad1a50776e3852ccef2b40235dfcc648ba3a35713e5e6f852b2d`
- `alina_control_sample_v2.0.0.csv`: `3cc879af1edd8d0a401663bd00505dcc8b93785d676deab0c81b09f79bfdf8ea`

### Known pitfalls (cover each with a test)

1. **Older VASCO times are wrong.** Version 2.0.0 (10 December 2026) corrected the times of 592 of 635 plates. Do not use the `obs_date` or `UTobservation` columns from older files.
2. **`NEW_UT` is the start of the exposure; `ut` in Hill's `plate_times_all.csv` is the midpoint.** For 623 of 635 plates, `NEW_UT` matches the start in Hill's `plate_times_nominal.csv` to within a minute.
3. **For 12 plates the two time sources differ by 24 minutes to 4 hours:** XE098, XE176, XE217, XE274, XE284, XE342, XE389, XE400, XE484, XE498, XE515, XE574. Do not settle this by eye; run both variants.
4. **There are two different versions of the ML score.** `prob` in the v2.0.0 catalogue and `prob` in `scored_catalog.csv` are not identical (Spearman about 0.90), although the README says scores are unchanged since v1.2.0. `ml_probability` in the older `SUPERVIKTIG_HELAVASCO_validated_v4.csv` does not correlate with either.
5. **Row order differs between files.** Join on RA and Dec rounded to 6 decimal places. This matches 107,874 of 107,875 rows.
6. **Nine candidates lie more than 4.7° from the centre of their stated plate**, i.e. off the plate. In total 1,964 lie outside the central 6° × 6° square.
7. **Plates are very uneven:** 1 to 4,166 candidates, median 131. Candidates are denser near plate edges.
8. **The ML model was trained on Villarroel's labels**, and according to Hill some examples were selected by nuclear-test date. The ML score must not enter the primary test.

## Rules

1. **Independence.** Until your own implementation and results are complete, do not read the code in Hill's `analysis/`, his `docs/`, or VASCO's analysis scripts. The data files listed above are allowed. Open Hill's code only in Phase 4, for comparison.
2. **Blinding.** Until I approve the plan, do not print, plot or save anything that reveals how many real candidates fall inside versus outside the shadow. This includes maps of individual shadowed plates. Develop on synthetic data and on plates the shadow does not touch at any tested altitude. Unblinding must require an explicit `--unblind` flag. The geosynchronous result is already published, so full blinding is impossible there; say so in the plan.
3. **Do not change the test in response to the result.** Label anything added after unblinding as exploratory, and do not base the main conclusion on it.
4. **Do not make things up.** If data are missing or a test fails, say so. Every number in the report must come from a file produced by the code.
5. **Reproducibility.** Fixed seeds, locked dependencies, one command for the full run, regular commits.

## Phase 0: data and geometry

- Set up the repository, download the data, and write tests for all pitfalls above.
- Write your own **topocentric** shadow calculation: intersect the line of sight from Palomar (116.865° W, 33.3563° N, 1,706 m) with a sphere of radius R_Earth + h. Include the observatory's motion during the exposure, the umbra and the penumbra. The output, for each point on a plate, is the fraction of the exposure spent in shadow.
- Always distinguish altitude above the surface from distance to Earth's centre in the code. Geosynchronous orbit has an altitude of 35,793 km for R_Earth = 6,371 km, and a radius of 42,164 km.

**Geometry check.** A separate trial implementation using Hill's times gave the plate counts below (6° × 6° field, 60 × 60 grid within ±2.95°, 11 instants, linear penumbra). A *touched* plate has a non-zero shadow fraction somewhere. A *usable* plate has a fraction above 0.5 over more than 5% of its area and below 0.5 over more than 5% of its area.

| Altitude (km) | Touched | Usable |
|---|---|---|
| 5,000 | 157 | 20 |
| 10,000 | 74 | 15 |
| 15,000 | 51 | 19 |
| 20,000 | 33 | 18 |
| 22,500 | 26 | 15 |
| 25,000 | 24 | 9 |
| 30,000 | 14 | 7 |
| 35,793 | 9 | 4 |
| 50,000 | 5 | 2 |

A difference of one plate is fine. Explain anything larger, and do not treat the table as infallible.

## Phase 1: method and sensitivity (blinded)

**Primary statistic.** For each plate and altitude, compare the count in shadow with the count expected from **that same plate's total** and a map of how candidates are normally distributed across a plate. Build the map only from plates the shadow does not touch at any tested altitude. Then combine plates into an observed / expected ratio, R(h). The primary test uses **no ML weights**.

**Null distribution.** Candidates are not independent, so a binomial or Poisson test is not enough. Lay the real shadow shapes on untouched plates to preserve clustering. Do not choose donor plates by the candidate count of the shadowed plate, because the shadow may already have reduced it. Choose them by properties the shadow cannot affect (declination, galactic latitude, exposure length, epoch), and use count-matching only as a check.

**Multiple altitudes.** Scan 5,000–35,793 km in 500 km steps, with 250 km steps between 18,000 and 27,000 km. Take the global p-value from the distribution of the strongest deficit over all altitudes, computed in the same replicas. This also accounts for correlation between altitudes.

**Controls**
- False shadows displaced from the true antisolar point. They must show no deficit.
- Calibration: on signal-free data, p-values must be uniform.
- Injected flashes: add 5, 10, 20, 30, 50 and 70% flashes to untouched plates, mask them with the shadow, and measure how often the test detects them. Do this for a single altitude and for a mix of altitudes between 20,000 and 35,000 km.

## Phase 2: analysis plan, then stop

Write `PREREGISTRATION.md`: the exact definition of the statistic, altitudes, plate selection, seeds, number of replicas, controls and decision rule. Default proposal for the rule:

- **Primary test:** the global p-value over all altitudes.
- **Secondary tests:** fixed 22,500 km, and fixed 35,793 km (comparison with Hill).
- **"Signal of interest"** only if the global p < 0.01, the result survives removing any single plate, it holds with both time sources, and false shadows show nothing similar.
- **Otherwise:** a null result with an upper limit on the flash fraction at each altitude. If sensitivity is low, the conclusion is "the data cannot decide", not "there are no flashes".

Commit it with the tag `prereg-v1`. **Then stop**, show me the sensitivity and the plan, and wait for my approval. Do not unblind without it.

## Phase 3: unblinding and results

Once I approve the plan, run everything with one command and at least 100,000 replicas. Produce:

- R(h) with the null band, and local and global p-values
- the upper limit on the flash fraction versus altitude
- leave-one-plate-out results, with the influence of XE415 shown separately
- results with VASCO v2.0.0 times, with Hill's times, and with times drawn at random from their uncertainty
- both ML score versions, as a secondary check
- maps of the usable plates with the shadow boundary

## Phase 4: comparison and report

Now read Hill's code and reproduce his headline number (73.5 observed, 86.8 expected, ratio 0.85). Explain every difference from your method.

Write `REPORT.md`, about 4 pages at most: conclusion in the first paragraph, then method, results, limitations, and what would actually settle the question. Clearly separate preregistered from exploratory results. Cite sources and data licences.

## Phase 5: plate scans (do not start yet)

This follows even if Phase 3 finds nothing. When I tell you to:

1. Check the file sizes at `https://archive.stsci.edu/missions/dss/FitsArchive/Palomar_Observatory/XEsurvey/` and work out how much disk space is needed. Do not start a bulk download without my approval.
2. Start with plate XE415, its neighbours and a few similar untouched plates. Check whether the deficit follows the curved shadow boundary, or whether faint stars are missing there too (which would point to a defect or lower plate sensitivity).
3. Propose your own source detection, blind to the shadow position: Gaia calibration, a PSF model and injected artificial flashes.

## Deliverables

| File | Phase | Content |
|---|---|---|
| `README.md` | 0 | what the project is, how to install and run it |
| `src/`, `tests/` | 0–1 | implementation and tests |
| `data/MANIFEST.csv` | 0 | sources, commits, checksums, licences |
| `docs/SENSITIVITY.md` | 1 | calibration, false shadows, detection rate for injected flashes |
| `PREREGISTRATION.md` | 2 | the fixed analysis plan |
| `results/altitude_scan.csv` | 3 | for each altitude: plates, observed, expected, ratio, p-value, upper limit |
| `results/leave_one_out.csv` | 3 | the result without each plate |
| `results/robustness.csv` | 3 | time sources and ML score versions |
| `results/summary.json` | 3 | headline numbers, seeds, code version |
| `figures/` | 1–4 | all figures as PNG and SVG |
| `REPORT.md` | 4 | the final report |

## Start here

Read this whole brief, create tasks for Phases 0–2, and tell me in a few sentences what you find unclear or methodologically wrong in it. Then go straight on to Phase 0. Stop only at the end of Phase 2, or earlier if you find something that would change the primary test.
