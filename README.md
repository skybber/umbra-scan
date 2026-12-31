# umbra-scan

An independent, blinded test of whether short flashes ("transients") on the POSS-I red plates
(1949-1957) are missing from Earth's shadow, for assumed altitudes from 5,000 to 35,793 km.
The brief is in `PROMPT.md`.

**Status:** see `PREREGISTRATION.md` once it exists. Real in-shadow counts stay sealed until the plan is approved.

## Install and run

Needs Linux and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                       # locked environment
uv run python -m umbra_scan.download          # fetch and verify pinned inputs, write data/MANIFEST.csv
uv run python -m umbra_scan.geometry_check    # plate counts against the brief
uv run pytest -n 8                            # tests
```

## Layout

- `src/umbra_scan/data.py`: input files, plate frame, joins. Knows nothing about the shadow.
- `src/umbra_scan/geometry.py`: topocentric shadow. `altitude_km` is above the surface, `radius_km` from the centre.
- `data/raw/`: pinned downloads, not committed; checksums are in `data/MANIFEST.csv`.
