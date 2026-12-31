# Stage A result: our own detection on six untouched plates

**Stage A did not pass.** Finding brief flashes works well on four of six plates, but the resulting candidate lists are 7 to 79 times longer than
VASCO's, and noisier. By a simple count-noise estimate they would make the shadow test less sensitive, not more; a full power calculation was not done. Following the plan, stages B and C have not started.

Exploratory. Only the six plates no tested shadow touches were used, and no shadow position was computed. The code reads one time-related value, the
year of each plate, to move Gaia stars to the right date.

## Criterion: at least 80% of 17 mag flashes found, even to within 10 percentage points

| Plate | Points found | Largest local departure | Short trails (7 px) found | Largest local departure | Points pass |
|---|---|---|---|---|---|
| XE359 | 82% | 7 | 68% | 13 | yes |
| XE474 | 91% | 2 | 86% | 6 | yes |
| XE477 | 81% | 6 | 62% | 27 | yes |
| XE487 | 92% | 3 | 81% | 18 | yes |
| XE395 | 29% | 22 | 0.4% | 1 | no |
| XE508 | 76% | 10 | 32% | 42 | no |

XE395 and XE508 are crowded with stars. Short trails pass both limits only on XE474. Each point figure uses about 2,000 artificial flashes, each trail
figure about 1,100. The magnitude is that of a star leaving the same total light.

## What is left on the plates

| Plate | Our list | VASCO's list | Share of VASCO's candidates in ours | Count noise, ours / VASCO's |
|---|---|---|---|---|
| XE359 | 1,931 | 200 | 66% | 12 |
| XE474 | 3,110 | 418 | 52% | 3 |
| XE477 | 2,567 | 72 | 81% | 9 |
| XE487 | 9,176 | 628 | 85% | 2 |
| XE395 | 2,375 | 30 | 93% | 134 |
| XE508 | 3,107 | 131 | 61% | 18 |

"Count noise" is the scatter of the number of candidates in half a plate, estimated from each plate's own clustering. It sets how many flashes would be needed to
stand out: 2 to 18 times more than with VASCO's list, leaving XE395 aside. It is a rough, one-plate-at-a-time estimate.

What the remaining sources are was not established. They have shapes like stars or short trails and no Gaia star that explains them.
Grain clumps, dust, faint galaxies, asteroids and halo artefacts are all possible. Shape on one scan does not separate them from flashes.

## How the settings were reached

The detector was revised three times on these same plates: trail filters reacted near bright stars and hid real sources; bright saturated stars were not recognised; and
the class rule rejected some points as trails. Completeness is therefore slightly optimistic, because it was tuned and measured on the same plates.

Artificial flashes assume that the emulsion responds to a brief flash as it does to starlight.

## Consequence

A single red scan is not enough to produce a cleaner list. What could help is a second, independent view of the same field:

- **The blue plate** taken in the same survey shortly before or after. A real flash appears on only one of the two; a galaxy or faint star usually
  appears on both. This removes real sky objects, but not dust or grain defects.
- **A second scan of the same red plate**, for example from another scanner. This removes dust and scanning faults, but not flaws in the emulsion.

Neither removes emulsion flaws, so an inspection of the original plates would still be needed for those.

Files: `results/stage_a_criteria.csv`, `stage_a_completeness.csv`, `stage_a_lists.csv`.

## Follow-up: the blue plates of XE474 and XE487

**The blue plates do not rescue our list.** The method and criterion were committed before the blue scans were opened (`e1eeef7`). To go on, our list
without blue counterparts had to be no longer and no noisier than VASCO's on both plates. It failed both conditions on both plates.

Both blue exposures began on the same night, about 5 minutes after the red one ended, and lasted 12 and 8 minutes.

| | XE474 | XE487 |
|---|---|---|
| Our list | 3,110 | 9,176 |
| ... with a blue counterpart, chance matches removed | 22% | 47% |
| ... left without one | 2,403 | 4,810 |
| VASCO's list | 418 | 628 |
| ... with a blue counterpart, chance matches removed | 1.4% | 2.6% |
| Count noise, ours after the cut / VASCO's | 140 / 72 | 211 / 91 |
| Gaia stars of similar red brightness seen in blue | 73% | 86% |

- **Part of our list was real sky objects** missing from Gaia or not matched to it. The blue plate finds them.
- **Most of the rest is unexplained.** The blue plate misses 14-27% of comparable stars, mostly red ones presumably, so some real objects remain too.
- **VASCO's candidates almost never appear in blue.** This agrees with their being absent from the sky minutes later, but it is equally what dust and
  emulsion flaws on the red plate would give. It does not show that they are flashes.

Files: `results/blue_check.csv`, `results/blue_check.json`.
