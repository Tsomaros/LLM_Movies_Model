# Phase 2 results: the full training run (Task 13)

Run `final` (`configs/train/final.yaml`), from the Task 12 decisions (`reports/experiments.md`):
- **Model:** Qwen3-1.7B-Base with LoRA (r 16) and the quantile head.
- **Data:** all training films (≤ 2013).
- **Prompt:** without synopsis, tagline and source strength.
- **Validation:** every early-stopping check scored all 5,144 validation films (2016–18, films with a revenue or score
  target).
- **Checkpoint:** `runs/final/best` in `Tsomaros/llm-movies-runs`. Metrics are from its `best/state.json`.

## Validation metrics of `runs/final/best`

These are uncalibrated. The 80% ranges come straight from the quantile head, so coverage isn't expected to hit 80%
yet. Calibration is Phase 3.

| | `final` | `e1_large` (reference experiment) |
|---|---|---|
| val pinball (scaled, both targets) | **0.1749** | 0.1836 |
| revenue `mae_log` | **1.407** | 1.579 |
| revenue within 2× | **34.1%** | 26.6% |
| revenue 80% coverage | 77.6% | 67.2% |
| revenue range width (p90 / p10) | 71.3× | 57.3× |
| revenue pinball | **0.451** | 0.507 |
| score `mae` | 0.532 | **0.529** |
| score 80% coverage | 76.3% | 76.3% |
| score range width | 1.54 pts | 1.56 pts |
| score pinball | 0.170 | **0.168** |

- **Pinball is 4.7% lower than `e1_large`,** well outside the ±1.8% seed noise seen in Task 12.
  - All of the gain is on revenue: `mae_log` is 0.172 better, and within 2× rose from 26.6% to 34.1%.
  - Score is unchanged.
  - `final` changed three things at once against `e1_large`: all training films instead of 30%, no text, and no source
    strength. This run can't split the gain between them.
- **The best check came early,** at step 615, about 0.75 of an epoch (about 820 steps per epoch). Training stopped on
  **patience** at step 1230 (1.5 epochs), after three checks without improvement.
  - At the last check, the ranges had narrowed (revenue width 43.6×) and coverage had fallen (revenue 71.0%, score
    69.5%). The model was becoming overconfident, the same pattern the experiments showed after their best check.

## Training

- **Stopped:** patience, at step 1230 of a 5-epoch budget of about 4,100 steps.
- **Sessions:** 5 Colab T4 sessions from 2026-12-05 to 2026-12-10, resumed from the Hub `last` checkpoint each time.
- **Time:** about 9 GPU hours, estimated from the checkpoint commit times, not timed directly.
  - about 0.35 min per optimizer step;
  - about 17–20 min per check on all 5,144 films;
  - 6 checks in all.
- **W&B:** project `llm-movies`, run id `final`. The run's link needs the W&B account name, which this repo doesn't
  record.

## The app's LightGBM, for context only

The Movie Prediction App's tuned, calibrated LightGBM on its own validation years, 2016–18, from its
`reports/metrics.md`. It was fitted on ≤ 2015 data.

| | LightGBM (app) | `final` (this project) |
|---|---|---|
| revenue `mae_log` | 1.093 (886 films) | 1.407 |
| revenue within 2× | 46.8% | 34.1% |
| revenue 80% coverage | 83.6% (calibrated) | 77.6% (uncalibrated) |
| revenue range width | 36.2× | 71.3× |
| score `mae` | 0.496 (3,600 films) | 0.532 |
| score 80% coverage | 81.0% (calibrated) | 76.3% (uncalibrated) |
| score range width | 1.68 pts | 1.54 pts |

**This is not a fair comparison, and nothing is decided from it.**
- **Films:** the app scores its own filtered sets (886 revenue films, 3,600 score films). This project scores 5,144
  validation films that have either target.
- **Training data:** the app trained on two more years (≤ 2015 against ≤ 2013).
- **Calibration:** the app's ranges are calibrated, and these aren't yet.
- **Takeaway:** as it stands, LightGBM is clearly ahead on revenue, and somewhat ahead on score. Phase 4 runs the fair
  head-to-head on the same films.
