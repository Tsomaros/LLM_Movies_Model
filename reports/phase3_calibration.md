# Phase 3 calibration

Model `final@step615`, alpha 0.2 (target coverage 80%), widths fitted on the calibration split.

| target | width | calibration films |
|---|---|---|
| revenue | 0.1449 | 1520 |
| score | 0.0778 | 2511 |

The revenue width is in natural-log dollars, the score width in score points.

## Check on the 5144 validation films

Films with a known value: revenue 2474, score 4238.

| target | coverage before | coverage after | median width before | median width after |
|---|---|---|---|---|
| revenue | 77.6% | 80.8% | 71.33x | 95.31x |
| score | 76.3% | 80.4% | 1.54 | 1.70 |

Median width is the ratio p90 / p10 for revenue and the difference p90 - p10 for score.
