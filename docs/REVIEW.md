# External review: objections and checks

The reviewer's own script and results are kept unchanged in `review/`.

An independent AI review recomputed geometry and counts from the raw data and agreed closely with ours (for example 7,279.8 against 7,280.1 observed at 11,000 km).
Its p-values differ because its test differs. Every objection was checked by running code (`src/umbra_scan/review_checks.py`). All of this is exploratory.

| Objection | Verdict | What we found |
|---|---|---|
| Calibration was made with half-size donor pools | **Valid, small effect** | Main p is 0.070, 0.074 and 0.083 with 50%, 70% and 85% pools (standard errors 0.007-0.013). Calling the calibration "probably conservative" was wrong. |
| The control-centre p used the wrong calibration | **Valid** | Properly calibrated it is 0.019-0.029, not 0.013. |
| Clip and donor choice matter | **Valid** | Calibrated p ranges from 0.02 to 0.09 over nine combinations. None is below 0.01. |
| The dips at 7,000 and 11,000 km come from different plates | **Confirmed** | Led by XE637, XE558 and XE436 at 7,000 km, and XE159, XE555 and XE491 at 11,000 km. No plate dominates. |
| 17 of 161 plates were missing from leave-one-out | **Valid deviation from the plan** | With all 161 plates the largest p is still 0.103 (`results/review_leave_one_out_all.csv`). |
| Coverage of the 95% limits was not shown | **Valid, now checked** | 94-100% in simulations at four altitudes, within the same flash model. |
| Star completeness does not test VASCO's selection | **Valid** | Wording corrected. |
| Loss of sensitivity from our own lists was not shown by a power calculation | **Valid** | Wording corrected. |

**The main conclusion stands, stated narrowly:** the preregistered test did not find a signal. This is not evidence that modest flash populations are absent. The calibrated
p-values are fairly low in every variant, always near 7,000 km. That is far from the suggested 20,000-25,000 km band and does not pass the threshold, but only new data could show
whether it is chance.
