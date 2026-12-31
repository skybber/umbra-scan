# Proposal: our own source detection on the plate scans

**Status: stage A was approved, run and did not pass** (`docs/STAGE_A.md`). Stages B and C have not started. Everything here is exploratory with respect to `prereg-v1`.

## What it can achieve

The aim is a cleaner candidate list than VASCO's, because clustered false candidates are what limit sensitivity. The main facts are:

- **XE415 alone cannot answer the question.** At 20,000-25,000 km it could not reveal even 100% flashes, however good the detection. At
  35,793 km an ideal detection would still need about 50% flashes with 130 candidates.
- **About 25 plates are needed.** These have both shadow and sunlight on them at one or more of five altitudes from 20,000 to 35,793 km. We have five.
- **Better detection helps only if it removes clustering.** Smallest flash fraction found 80% of the time, with 130 candidates per plate:

| Fixed altitude | Usable plates | Clustering as now | Clustering halved | No clustering (ideal) |
|---|---|---|---|---|
| 20,000 km | 18 | 46% | 34% | 16% |
| 22,500 km | 15 | 49% | 37% | 17% |
| 25,000 km | 9 | 56% | 42% | 20% |
| 35,793 km | 4 | 73% | 55% | 26% |

These are first-order estimates for one altitude and a one-sided 5% test (`results/design_power.csv`). Scanning many altitudes needs more.

## Detection

1. **Two searches.** Point sources, and short straight trails 2-25 pixels (3-42 arcsec) long in any direction. At 20,000 km an object moves about 36
   arcsec per second against the stars, so a 0.3 s flash leaves a 7-pixel dash (`results/flash_model.csv`). A search for points alone would miss it.
2. **Remove known sources.** Gaia stars moved to the plate's date, their halos and diffraction spikes, known asteroids and bright galaxies.
3. **Measure, do not judge.** Width, elongation, trail angle and brightness relative to stars at the same place on the plate. Angles aligned with the
   scan axes suggest an artefact. Orbits can have any inclination, so direction alone cannot prove a satellite.
4. **Reject defects** with cuts fixed on untouched plates only: too sharp for the local star image, too elongated without being a clean trail,
   or in a dense clump. Clump removal uses a fixed rule applied equally to every plate.
5. **No machine-learning score** and no VASCO labels.

A compact candidate narrower than the stars may be a flash or an emulsion flaw. One scan of one plate cannot always tell them apart, so
the new list will be cleaner, not pure.

## Artificial flashes

Add points and trails to the scan pixels, with star-equivalent magnitudes 15-19.5, lengths 0-25 pixels and random positions and angles, using each plate's local
star image. Report the recovered share by brightness, length and position. This also shows whether detection is uneven across a plate,
which could imitate a shadow.

## Keeping it blind

- The detection code never reads plate times or shadow positions.
- It is developed only on plates no tested shadow touches. We have six: XE359, XE395, XE474, XE477, XE487 and XE508.
- Settings are then frozen under a git tag. Candidate lists for all plates are written and their checksums committed **before** they are
  joined with the shadow.
- Blinding remains partial: shadow positions and VASCO's candidates on these plates have already been seen.

## Evaluation

The preregistered statistic, null and calibration are reused, rebuilt for the new lists. The primary altitudes are fixed at 22,500 and 35,793 km, with a
threshold of 0.01 split between the two tests. A new plan with exact numbers will be written and approved before the lists meet the shadow.

## Stages, with a stop after each

| Stage | Work | New downloads | Continue only if |
|---|---|---|---|
| A | Build and test on the six untouched plates | none | at least 80% of artificial flashes of 17 mag are found, evenly across the plate to within 10% |
| B | Measure clustering on 20 more untouched plates | 20 scans, 7.8 GB | clustering is at most half of today's |
| C | The 20 missing shadowed plates and about 34 more untouched ones for the null | 54 scans, about 21 GB | the new plan is approved |

If stage A or B fails, we stop and report that these plates cannot settle the question. Each round of downloads from STScI needs separate
approval, because the archive's `robots.txt` excludes automated clients from that folder. With only about 60 untouched plates the null would be coarser
than today's 474, so stage B will also check whether that is enough.
