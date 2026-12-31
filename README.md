# umbra-scan

An independent, blinded test of whether short flashes ("transients") on the POSS-I red plates
(1949-1957) are missing from Earth's shadow, for assumed altitudes from 5,000 to 35,793 km.
The brief is in `PROMPT.md`.

**Status:** Phases 0-4 are done. No significant deficit was found, and sensitivity is low: see `REPORT.md`.
The plan is in `PREREGISTRATION.md` (tag `prereg-v1`). Controls and detection rates are in `docs/SENSITIVITY.md`.

## Install and run

Needs Linux and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                       # locked environment
uv run python -m umbra_scan.download          # fetch and verify pinned inputs, write data/MANIFEST.csv
uv run python -m umbra_scan.geometry_check    # plate counts against the brief
export OPENBLAS_NUM_THREADS=1                 # the scripts use 12 processes
uv run python -m umbra_scan.sensitivity calibration      # also: false_shadows, injections, limits
uv run python -m umbra_scan.figures
uv run python -m umbra_scan.run --unblind     # full preregistered analysis (about 3 min); omit --unblind for a dry run
uv run python -m umbra_scan.compare_hill      # reproduce Hill's ratio
uv run python -m umbra_scan.exploratory       # post-unblinding check of plate centres
uv run python -m umbra_scan.check_times       # post-unblinding check of plate times against Palomar's log
uv run pytest -n 6                            # tests
```

## Layout

- `src/umbra_scan/data.py`: input files, plate frame, joins. Knows nothing about the shadow.
- `src/umbra_scan/geometry.py`: topocentric shadow. `altitude_km` is above the surface, `radius_km` from the centre.
- `data/raw/`: pinned downloads, not committed; checksums are in `data/MANIFEST.csv`.
- `src/umbra_scan/analysis.py`: statistic, null replicas, blinding guard. `sensitivity.py`: controls. `run.py`: final analysis.
- `review/`: independent check written by an external AI reviewer, kept unchanged; our answers are in `docs/REVIEW.md`.
