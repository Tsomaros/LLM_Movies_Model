# Phase 2 experiments (Task 12)

Every run: 30% of the training films (`sample_frac: 0.3`), seed 42, up to 5 epochs, patience 3. Early stopping
checks a fixed sample of 2,000 validation films, drawn so the share with revenue is kept. When a run ends, its best
checkpoint is scored once on the whole validation split (5,144 films with a target). Those full-split numbers are the
ones compared below.

Table produced by `python -m llm_movies.eval.compare_runs --runs e1_small,e1_large,e2_anon,e3_notext,e4_noleak,e4_norelease,e4_nodistributor,e4_nothemes,e5_nosource`. Metric columns are on the full split. "check pinball" is the early-stopping metric on the 2,000-film sample:

| run | best step | stopped | val pinball | revenue mae_log | revenue within_2x | revenue coverage_80 | score mae | score coverage_80 | check pinball |
|---|---|---|---|---|---|---|---|---|---|
| e1_small | 558 | patience | 0.1911 | 1.567 | 0.302 | 0.724 | 0.567 | 0.698 | 0.1931 |
| e1_large | 372 | patience | 0.1836 | 1.579 | 0.266 | 0.672 | 0.529 | 0.763 | 0.1848 |
| e2_anon | 372 | patience | 0.1855 | 1.565 | 0.290 | 0.756 | 0.547 | 0.740 | 0.1856 |
| e3_notext | 558 | patience | 0.1825 | 1.461 | 0.333 | 0.688 | 0.539 | 0.694 | 0.1833 |
| e4_noleak | 620 | patience | 0.1875 | 1.507 | 0.329 | 0.589 | 0.529 | 0.637 | 0.1911 |
| e4_norelease | 372 | patience | 0.1828 | 1.562 | 0.287 | 0.696 | 0.532 | 0.749 | 0.1856 |
| e4_nodistributor | 372 | patience | 0.1810 | 1.539 | 0.289 | 0.724 | 0.531 | 0.755 | 0.1817 |
| e4_nothemes | 186 | patience | 0.1834 | 1.529 | 0.309 | 0.755 | 0.541 | 0.771 | 0.1862 |
| e5_nosource | 372 | patience | 0.1849 | 1.549 | 0.281 | 0.679 | 0.546 | 0.734 | 0.1854 |

## E1: model size (Qwen3-0.6B-Base vs Qwen3-1.7B-Base)

**Rule (fixed before the runs):** keep the larger model only if it improves revenue `mae_log` by ≥ 0.03 **or** score
`mae` by ≥ 0.02, **and** it runs batch 13 at max_len 768 in ≤ 300 s on CPU.

| Test | 0.6B | 1.7B | 1.7B minus 0.6B | Threshold | Met |
|---|---|---|---|---|---|
| revenue `mae_log` | 1.567 | 1.579 | +0.012 (worse) | ≤ −0.03 | no |
| score `mae` | 0.567 | 0.529 | −0.039 (better) | ≤ −0.02 | **yes** |
| CPU, batch 13 at 768 (Task 10) | 100.5 s | 249.3 s | | ≤ 300 s | **yes** |

**Result under the rule: keep the larger model, Qwen3-1.7B-Base**, because the score target improved enough and it passes
the CPU limit.

What the rule does not weigh:
- **The two targets move in opposite directions.**
  - The 1.7B model is better on score: `mae` −0.039, and 80% coverage 0.763 against 0.698.
  - It is worse on revenue: within 2× 0.266 against 0.302, and 80% coverage 0.672 against 0.724.
  - Its revenue `mae_log` is 0.012 worse, which is small next to the 0.03 threshold.
  - Overall validation pinball improves by 3.9% relative (0.1836 against 0.1911).
- **Coverage here is before calibration** (calibration is Phase 3). The coverage gaps show how wide each model's raw
  ranges are, not how good the final product will be.
- **Single seed, 30% of the films.** A score `mae` difference of 0.039 clears the threshold by about twice. This
  comparison can't show how much of it is noise.
- **Cost:**
  - The 1.7B model stopped earlier (best at step 372 of about 1,240, against 558), but took about 3 Colab sessions
    against 1.
  - Serving on CPU should take about 270 s at 832 tokens, against about 110 s.
  - E2–E5 on 1.7B cost about 4 × 3 sessions.

## E2–E5 (all on Qwen3-1.7B-Base, against `e1_large`)

Each run is `e1_large` with one change, on the same seed and data. Changes are relative to `e1_large`'s full-split
pinball, 0.18358. A positive change means worse without the inputs.

| Run | Without | val pinball | relative change | revenue `mae_log` | score `mae` |
|---|---|---|---|---|---|
| e2_anon | names (anonymized) | 0.18553 | +1.06% | −0.014 | +0.018 |
| e3_notext | synopsis, tagline | 0.18246 | **−0.61%** | **−0.118** | +0.011 |
| e4_noleak | release type, distributor, themes | 0.18747 | **+2.12%** | −0.072 | +0.000 |
| e5_nosource | source strength | 0.18488 | +0.71% | −0.030 | +0.018 |

**Noise:** each comparison is one run per arm, with no repeat seed.
- Every ablation lowers revenue `mae_log` compared with `e1_large`, and `e1_large` is also worse on revenue than
  `e1_small`. So `e1_large`'s revenue number is probably on the unlucky side of run-to-run noise.
- Changes of about 1% in pinball and about 0.03 in `mae_log` are within what one seed can't separate.

**E2, names (rule: analysis only; names stay unless removing them improves pinball).**
- Anonymized names make pinball 1.06% worse.
- Score `mae` gets worse by 0.018, and revenue barely moves.
- **Names stay.** Recorded gap: +1.06% pinball, which is the value of real names over placeholders.

**E3, free text (rule: analysis only; text stays unless removing it improves pinball).**
- Without synopsis and tagline, pinball is 0.61% better.
- Revenue `mae_log` is 0.118 better, the largest effect in the set, and within 2× rises from 0.266 to 0.333.
- Score `mae` is 0.011 worse.
- **By the rule as written, text goes, because removing it improved pinball.** The rule sets no minimum, and 0.61% is
  inside single-seed noise.
- The revenue gain is large, though, and dropping the synopsis also cuts most of the prompt length, so CPU serving
  time drops a lot.
- **Decision (owner, 2026-11-27): follow the rule, text goes.** `synopsis` and `tagline` go into `drop_groups` in
  `final.yaml`.

**E4, fields that may carry late knowledge (rule: if removing them worsens pinball by more than 2% relative, find which
group and whether that gain is plausible before release; decide to keep, fix or drop).**
- Without release type, distributor and themes, pinball is **2.12% worse**, so the rule triggers.
- The loss comes from the ranges, not the medians:
  - revenue `mae_log` is 0.072 better and score `mae` is unchanged;
  - 80% coverage falls (revenue 0.672 to 0.589, score 0.763 to 0.637);
  - both pinballs are worse (revenue +0.003, score +0.006).
- So these fields mainly help the model judge how uncertain a film is.
- One run can't tell which of the three groups carries it.
- **Next step (owner, 2026-11-27): three single-group runs** on `e1_large`, each without one group:
  `e4_norelease`, `e4_nodistributor`, `e4_nothemes`. Then judge whether the group that carries the gain is plausible
  before release, and keep, fix or drop it.

### E4 follow-up: one group at a time

| Run | Without | val pinball | relative change | revenue pinball | score pinball | revenue coverage_80 |
|---|---|---|---|---|---|---|
| e1_large | nothing | 0.18358 | 0 | 0.5070 | 0.1681 | 0.672 |
| e4_noleak | all three | 0.18747 | +2.12% | 0.5099 | 0.1741 | 0.589 |
| e4_norelease | release type | 0.18283 | −0.41% | 0.5002 | 0.1689 | 0.696 |
| e4_nodistributor | distributor | 0.18104 | −1.39% | 0.4914 | 0.1684 | 0.724 |
| e4_nothemes | themes | 0.18342 | −0.09% | 0.4934 | 0.1720 | 0.755 |

- **No single group carries the E4 loss.** Removing any one of them matches `e1_large` or slightly improves on it.
  - Only removing all three was worse.
  - That run is unusual: its best came at step 620 against 372 for the others, and its ranges are much narrower
    (revenue median width 21.9× against 57-77×), so coverage falls.
- **No sign of a leak.** A field carrying late knowledge would help validation, so removing it would hurt. None of the
  three does that alone.
- **Noise:** across the eight 1.7B runs with one change each, pinball spans 0.1810 to 0.1875, about ±1.8% around
  `e1_large`.
  - `e1_large` ranks 1st of 8 on score pinball but 7th of 8 on revenue pinball.
  - So differences under about 2% here, E3's and E5's included, can't be told apart from seed noise.
- **Recommendation: keep all three groups.**
  - The only direct test of dropping them together came out worse.
  - Dropping one alone brings nothing beyond noise.
  - Distributor's −1.39% is the largest change, and it is still inside the noise band.
- **Decision (owner, 2026-12-04): keep all three groups.**
- **Untested:** `final.yaml` will drop text and `source_strength` together, a combination no run has tested. The Task 13
  run shows how it does, against `e1_large`.

**E5, source strength (rule: keep only if it improves pinball by at least 1% relative, otherwise drop permanently).**
- With `source_strength`, pinball is 0.70% better than without it (0.18358 against 0.18488).
- That is under 1%, so **`source_strength` is dropped permanently** (`drop_groups` in `final.yaml`).

## Decisions and `final.yaml`

| Experiment | Decision |
|---|---|
| E1 | Qwen3-1.7B-Base |
| E2 | names stay (`anonymize: false`) |
| E3 | `synopsis` and `tagline` dropped |
| E4 | `release_type`, `distributor` and `themes` stay |
| E5 | `source_strength` dropped |

`configs/train/final.yaml` extends `e1_large.yaml`:
- `sample_frac: 1.0`;
- `val_sample: null`, so every check scores the whole validation split;
- `drop_groups: [synopsis, tagline, source_strength]`.
