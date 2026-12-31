"""EXPLORATORY, added after unblinding: the preregistered analysis repeated with plate
centres taken from VASCO's control points instead of the archive headers."""
import json

import numpy as np

from . import analysis as A, compare_hill as H, data, run


def main():
    head = data.load_plates()
    cat0 = data.load_catalog().drop(columns="prob")
    plates = H.control_centres(head)
    cat = H.recentre(cat0, plates)
    t = A.ever_touched(plates)
    base = dict(plates=plates, t=t, cov=A.covariates(plates))
    a = run.Analysis(base, plates.mid_hill[t].values, cat, True, 100_000, [run.SEED, 50], None)
    out = dict(label="exploratory, not preregistered", touched_plates=int(t.sum()),
               candidates_in_field_header_centres=int(cat0.on_plate.sum()),
               candidates_in_field_control_centres=int(cat.on_plate.sum()),
               result=run.headline(a, A.Calibration()))
    (data.ROOT / "results" / "exploratory_centres.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
