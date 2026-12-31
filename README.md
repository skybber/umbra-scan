# umbra-scan

An independent, blinded test of whether short flashes ("transients") on the POSS-I red plates
(1949-1957) are missing from Earth's shadow, for assumed altitudes from 5,000 to 35,793 km.
The brief is in `PROMPT.md`.

**Status:** Phases 0-2 are done. Real in-shadow counts stay sealed until the plan in `PREREGISTRATION.md` is approved.
Controls and detection rates are in `docs/SENSITIVITY.md`.

## Install and run

Needs Linux and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                       # locked environment
uv run python -m umbra_scan.download          # fetch and verify pinned inputs, write data/MANIFEST.csv
uv run python -m umbra_scan.geometry_check    # plate counts against the brief
export OPENBLAS_NUM_THREADS=1                 # the scripts use 12 processes
uv run python -m umbra_scan.sensitivity calibration      # also: false_shadows, injections, limits
uv run python -m umbra_scan.figures
uv run python -m umbra_scan.run               # dry run on stand-in plates; --unblind only after approval
uv run pytest -n 6                            # tests
```

## Layout

- `src/umbra_scan/data.py`: input files, plate frame, joins. Knows nothing about the shadow.
- `src/umbra_scan/geometry.py`: topocentric shadow. `altitude_km` is above the surface, `radius_km` from the centre.
- `data/raw/`: pinned downloads, not committed; checksums are in `data/MANIFEST.csv`.
- `src/umbra_scan/analysis.py`: statistic, null replicas, blinding guard. `sensitivity.py`: controls. `run.py`: final analysis.
