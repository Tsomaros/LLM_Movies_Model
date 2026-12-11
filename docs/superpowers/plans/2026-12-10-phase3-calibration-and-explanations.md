# Phase 3: Calibration and Explanations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the trained `final` predictor into calibrated ranges plus a faithful English explanation: one inference entry point, conformal calibration, measured per-group effects against neutral inputs, template and writer-adapter paragraphs, and a faithfulness guard.

**Architecture:** `llm_movies/inference/` loads a run (config, weights, scaler, calibration) and predicts in original units with the run's own `drop_groups`. `llm_movies/calibrate/` fits conformalized-quantile widths on the calibration split. `llm_movies/explain/` neutralizes one input group at a time, measures the change in the median in one batch, writes a paragraph (template, or a second LoRA "writer" adapter on the same base) and checks it against the measured effects.

**Tech Stack:** PyTorch, Transformers, PEFT (two adapters on one base), huggingface_hub, Colab/Kaggle T4.

**Spec:** `docs/superpowers/specs/2026-11-05-llm-movie-predictor-design.md` section 9. State: `PROGRESS.md`, `reports/phase2_results.md` (run `final`: Qwen3-1.7B-Base, `drop_groups` [synopsis, tagline, source_strength], best at step 615).

## Global Constraints

- Phase 1 and 2 Global Constraints still hold. `locked.parquet` is never read in this phase.
- **Data use by split:** neutral values are fitted on **train** only; calibration widths on **calibration (2014–2015)** only; every check of coverage, effects and paragraphs runs on **validation (2016–2018)**.
- Inference always renders with the loaded run's `drop_groups` and `anonymize`, never random hiding. The `final` run never sees synopsis, tagline or source strength, so no explanation may mention them.
- Calibration (spec section 9): split-conformal CQR with `alpha = 0.2`, one width per target, applied as `q10 − w`, `q90 + w`; the median is never moved. Score ranges are clipped to `[0, 10]`; quantiles stay ordered.
- Effect of a group = actual minus neutral, on the median: `revenue_x = exp(p50_actual − p50_neutral)` (log revenue), `score_delta = p50_actual − p50_neutral`. Negligible below `|ln revenue_x| < 0.05` or `|score_delta| < 0.02`. Report the top 3 raising and top 3 lowering per target.
- Paragraphs: English, 80–120 words. The writer's output is shown only when the faithfulness check passes; otherwise the template paragraph is returned, and the response says which one (`explanation_source`).
- Response shape (spec 9): `{revenue: {p10,p50,p90} (USD), score: {p10,p50,p90}, effects: [{group, revenue_x, score_delta}], explanation, explanation_source, model_version}`.
- Hub layout: calibration at `runs/<run>/calibration.json`, neutral values at `runs/<run>/neutral.json`, writer adapter at `runs/writer/{best,last}/`, writer dataset at `writer/writer.parquet` in `Tsomaros/llm-movies-data`. All repos private.
- `CLAUDE.md` hard rules: code-reviewer after each task's code, test-auditor on each new test file.

## Review Focus

1. A negative calibration width (the raw ranges were too wide) → the ends move inwards but never past the median (Task 2 test `test_negative_width_keeps_order`).
2. A score range pushed below 0 or above 10 by calibration → clipped (Task 2 test `test_score_clipped_to_0_10`).
3. A group the film doesn't have (no writers, no distributor) → neutral equals actual, so the effect is exactly ×1 / 0 and is never reported (Task 4 test `test_absent_group_has_no_effect`).
4. A training film with no director or fewer than 5 actors → neutralizing works; no director or cast means no effect, a short cast prints typical records (Task 3 test `test_neutralize_missing_people`).
5. Writer text with numbers in other shapes ("1.8x", "80% more", "three-tenths of a point") or naming a dropped field ("the synopsis") → the checker fails it cleanly and the template is used, never a crash (Task 6 test `test_checker_odd_shapes_fail_safely`).

---

## File Structure

```
llm_movies/inference/__init__.py, predictor.py     Predictor.from_hub / predict / predict_frame      (Task 1)
llm_movies/calibrate/__init__.py, cqr.py           fit_width, Calibration, apply + CLI                (Task 2)
llm_movies/explain/__init__.py
llm_movies/explain/neutral.py                      GROUPS, NeutralValues, neutralize, active_groups   (Task 3)
llm_movies/explain/effects.py                      Effect, measure_effects, measure_many, top          (Task 4)
llm_movies/explain/templates.py                    GROUP_PHRASES, template_paragraph                   (Task 5)
llm_movies/explain/faithfulness.py                 GROUP_KEYWORDS, check                               (Task 6)
llm_movies/explain/writer_data.py                  writer_prompt, build_writer_dataset + CLI           (Task 7)
llm_movies/explain/writer_train.py                 train_writer + CLI                                  (Task 8)
llm_movies/explain/explain.py                      Explainer                                           (Task 9)
llm_movies/eval/explain_eval.py                    evaluate_explanations + CLI                         (Task 10)
configs/writer/writer.yaml
notebooks/13_calibrate.ipynb, 14_writer.ipynb, 15_explain_eval.ipynb
reports/phase3_calibration.md, reports/phase3_explanations.md, reports/phase3_samples.md
tests/inference/, tests/calibrate/, tests/explain/, tests/eval/test_explain_eval.py
```

---

### Task 1: One inference entry point

**Files:** Create `llm_movies/inference/__init__.py`, `llm_movies/inference/predictor.py`; Test `tests/inference/test_predictor.py`

**Interfaces:**
- Consumes: `load_checkpoint`, `read_state` (Phase 2 Task 7), `TrainConfig`, `TargetScaler`, `Collator`, `render`, `ResolvedFilm`.
- Produces: `Predictor` with `cfg: TrainConfig`, `model`, `scaler`, `tokenizer`, `calibration: Calibration | None`, `model_version: str` (`"<run_name>@step<best_step>"`), and
  - `Predictor.from_hub(run_name: str = "final", kind: str = "best", *, api=None, device=None, lm=None, tokenizer=None) -> Predictor` (reads the run's saved `train_config.yaml` from the checkpoint, not the repo's config file; loads `calibration.json` when present).
  - `predict(films: list[ResolvedFilm], *, hidden: frozenset[str] = frozenset(), calibrated: bool = True, batch_size: int = 16) -> np.ndarray` of shape `(N, 2, 3)` in original units (log revenue, score), rendering with `cfg.drop_groups | hidden` and `cfg.anonymize`.
  - `predict_texts(texts: list[str], batch_size=16) -> np.ndarray` (uncalibrated; used by effects so every variant goes through one batch).
  - `predict_frame(df: pd.DataFrame, **kw) -> np.ndarray` (reads `resolved_json`).
- [x] **Step 1: Failing tests** (tiny model, fake Hub from `tests/hub_fakes.py`): `test_matches_training_evaluate` (same predictions as `train.evaluate` on a small frame, atol 1e-5), `test_drop_groups_applied` (changing a dropped field's value leaves the output unchanged), `test_order_and_batch_invariant`, `test_config_comes_from_checkpoint` (a different local `final.yaml` is ignored), `test_uncalibrated_when_no_calibration_file`.
- [x] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `feat(inference): one predictor entry point`.

### Task 2: Conformal calibration

**Files:** Create `llm_movies/calibrate/__init__.py`, `llm_movies/calibrate/cqr.py`, `notebooks/13_calibrate.ipynb`, `reports/phase3_calibration.md`; Test `tests/calibrate/test_cqr.py`

**Interfaces:**
- `fit_width(pred: ndarray[N,3], true: ndarray[N], alpha: float = 0.2) -> float`: scores `E_i = max(q10_i − y_i, y_i − q90_i)`; width = the `ceil((n + 1)(1 − alpha))`-th smallest score (the largest score when that rank exceeds n).
- `Calibration` (frozen dataclass: `revenue_width, score_width, n_revenue, n_score, alpha, run_name, fitted_split="calibration"`), `to_json()/from_json()`.
- `apply(pred: ndarray[N,2,3], cal: Calibration) -> ndarray`: widen per target; clamp `q10 ≤ q50 ≤ q90`; clip score to `[0, 10]`.
- `Predictor.predict(..., calibrated=True)` applies it when loaded.
- CLI `python -m llm_movies.calibrate.cqr --run final [--data DIR]`: predicts the calibration rows of `films.parquet`, fits both widths, uploads `runs/final/calibration.json`, then writes `reports/phase3_calibration.md`: widths, and validation (all 5,144 films) `coverage_80` and median width before and after, per target.
- [x] **Step 1: Failing tests:** `test_width_rank_hand_worked` (10 scores, alpha 0.2 → the 9th smallest), `test_coverage_on_exchangeable_synthetic` (fit on 2,000 synthetic rows, coverage on another 20,000 within 0.80 ± 0.02), `test_negative_width_keeps_order`, `test_score_clipped_to_0_10`, `test_median_never_moves`, `test_json_roundtrip`, `test_fit_reads_only_calibration_rows` (rows of other splits in the frame are ignored).
- [x] **Step 2–4:** FAIL → implement → PASS. Commit `feat(calibrate): conformal widths`.
- [x] **Step 5 (owner, T4):** run `13_calibrate.ipynb`; commit the report as `docs: Phase 3 calibration`. Expected: validation coverage close to 80% for both targets; if one is off by more than 3 points, record it as a time-shift finding (calibration years are older than validation), not a reason to refit on validation.

### Task 3: Effect groups and neutral values

**Files:** Create `llm_movies/explain/__init__.py`, `llm_movies/explain/neutral.py`; Test `tests/explain/test_neutral.py`

**Interfaces:**
- `GROUPS: dict[str, tuple[str, ...]]` mapping each group to its `ResolvedFilm` fields:
  `director` (director, director_age), `cast` (cast, lead_age, collaborations), `writers` (writers), `production` (producers, composer, companies), `distributor` (distributor), `budget` (budget), `release_timing` (release_day, release_type, competition), `genres_themes` (genres, themes), `source_franchise` (source_material, franchise, installment), `rating_runtime` (certification, runtime), `language_countries` (language, countries), `text` (synopsis, tagline), `source_strength` (source_strength).
- `GROUP_HIDE: dict[str, frozenset[str]]`: the render group names each effect group corresponds to (e.g. `text → {synopsis, tagline}`), so `active_groups(cfg) -> list[str]` drops every group whose render groups are all in `cfg.drop_groups` (for `final`: drops `text` and `source_strength`, leaving 11).
- `NeutralValues.fit(train_df) -> NeutralValues`, from train rows only: per role (director, writer, actor, producer, composer) the median record of known people (`films ≥ 1`): films, revenue_usd, score, wins, nominations; distributor and company median records; most common single genre and single theme; most common certification, language, country and release type; median runtime, competition, director age, lead age; collaborations 0. `to_json()/from_json()`; CLI part of Task 7's notebook uploads `runs/final/neutral.json`.
- `neutralize(r: ResolvedFilm, group: str, nv: NeutralValues) -> ResolvedFilm` (`dataclasses.replace`): people become nameless (`name: None`, so render prints `Unnamed`) with the role's median record, keeping the film's count of people (a cast of 1–4 padded to 5; no director or no cast stays as is); optional groups become absent (writers `[]`, production empty, distributor `None`, budget `None`, source `"original"` with no franchise); required groups take the typical value. An absent source or country list stays absent.
- [x] **Step 1: Failing tests:** `test_each_group_changes_only_its_fields` (every group, golden film), `test_neutralize_idempotent`, `test_active_groups_for_final` (11 names, no `text`, no `source_strength`), `test_fit_uses_train_rows_only`, `test_neutral_json_roundtrip`, `test_neutralize_missing_people` (no director, 3 actors), `test_neutral_render_has_no_real_names`.
- [x] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `feat(explain): effect groups and neutral values`.

### Task 4: Measuring effects

**Files:** Create `llm_movies/explain/effects.py`; Test `tests/explain/test_effects.py`

**Interfaces:**
- `Effect` (frozen: `group: str, revenue_x: float, score_delta: float`).
- `measure_effects(predictor: Predictor, r: ResolvedFilm, nv: NeutralValues) -> tuple[np.ndarray, list[Effect]]`: one `predict_texts` call on `[render(actual)] + [render(neutralize(r, g)) for g in active_groups(cfg)]` (rendered with the run's drop_groups); returns the actual **calibrated** prediction `(2, 3)` and one Effect per active group (from uncalibrated medians; calibration never moves the median).
- `measure_many(predictor, films, nv, batch_films: int = 4) -> list[tuple[ndarray, list[Effect]]]` (packs several films' variants into one batch).
- `top(effects, target: Literal["revenue","score"], k: int = 3) -> tuple[list[Effect], list[Effect]]` (raising, lowering; sorted by size; negligible effects removed).
- [x] **Step 1: Failing tests** (fake predictor whose output depends on known substrings): `test_sign_convention` (a strong director raises revenue → `revenue_x > 1`), `test_one_batch_of_1_plus_groups`, `test_absent_group_has_no_effect`, `test_negligible_filtered`, `test_top_sorted_and_capped_at_3`, `test_measure_many_equals_single`.
- [x] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `feat(explain): measured effects`.

### Task 5: Template paragraphs

**Files:** Create `llm_movies/explain/templates.py`; Test `tests/explain/test_templates.py`

**Interfaces:**
- `GROUP_PHRASES: dict[str, list[str]]` (2–3 plain phrasings per group, e.g. `director`: "the director's track record", "the director's earlier films").
- `format_x(x) -> str` ("×1.8", "×0.6"), `format_points(d) -> str` ("+0.3 points", "−0.2 points").
- `template_paragraph(pred: ndarray[2,3], effects: list[Effect], seed: int = 0) -> str`: an opening sentence with the expected revenue and score and their 80% ranges (money via `render.money`, score to one decimal); a sentence for what raises and one for what lowers each target (top 3, each with its number); a closing sentence that the ranges are wide because box office is hard to predict before release; phrasing and verbs picked by `seed`; 80–120 words (shorten by dropping the third effect, pad with the fixed caveat sentence).
- [x] **Step 1: Failing tests:** `test_word_count_80_to_120` (500 random effect sets), `test_mentions_every_top_effect_with_number`, `test_mentions_nothing_else`, `test_seed_deterministic`, `test_no_effects_still_valid_paragraph`, `test_no_model_jargon` (no "quantile", "pinball", "p10", "LoRA").
- [x] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `feat(explain): template paragraphs`.

### Task 6: Faithfulness check

**Files:** Create `llm_movies/explain/faithfulness.py`; Test `tests/explain/test_faithfulness.py`

**Interfaces:**
- `GROUP_KEYWORDS: dict[str, tuple[str, ...]]` (lower-case words/phrases per group, including `text` and `source_strength` words such as "synopsis", "tagline", "story summary", so mentioning a dropped field fails).
- `CheckResult(ok: bool, problems: list[str])`.
- `check(paragraph: str, pred: ndarray[2,3], effects: list[Effect]) -> CheckResult`, sentence by sentence:
  - every group named must be among the reported top effects (Task 4 `top`), with its direction matching the sentence's verb lexicon (`RAISE_WORDS`, `LOWER_WORDS`) and target (revenue words vs score words);
  - every `×n` within 15% of that effect's `revenue_x`; every `±n points` within 0.1 of its `score_delta`;
  - the opening money figures within 10% of `money(exp(p50))` and the ranges' ends; the score within 0.1;
  - 60–150 words (looser than the template's 80–120);
  - unparseable numbers next to a group name → fail with a problem, never raise.
- [x] **Step 1: Failing tests:** `test_templates_always_pass` (the 500 random sets from Task 5), `test_flipped_verb_fails`, `test_wrong_multiplier_fails`, `test_extra_group_fails`, `test_dropped_field_mention_fails`, `test_wrong_revenue_figure_fails`, `test_checker_odd_shapes_fail_safely`.
- [x] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `feat(explain): faithfulness check`.

### Task 7: Writer training data

**Files:** Create `llm_movies/explain/writer_data.py`, `notebooks/14_writer.ipynb` (part A); Test `tests/explain/test_writer_data.py`

**Interfaces:**
- `writer_prompt(pred: ndarray[2,3], effects: list[Effect]) -> str`: fixed compact layout, e.g.
  `Revenue: $12M / $45M / $160M` · `Score: 5.7 / 6.4 / 7.1` · `Revenue up: director ×1.8; cast ×1.3` · `Revenue down: budget ×0.7` · `Score up: …` · `Score down: …` · `Paragraph:` (group names as in `GROUPS`; only the top effects).
- `build_writer_dataset(predictor, df, nv, n: int = 5000, seed: int = 0) -> pd.DataFrame` with columns `tmdb_id, prompt, paragraph, seed`: `n` train films sampled with `seed`, effects by `measure_many`, paragraph = `template_paragraph(pred, effects, seed=i)` with a different seed per film so phrasing varies.
- CLI `python -m llm_movies.explain.writer_data --run final --n 5000 [--data DIR] [--push]` → also fits and uploads `runs/final/neutral.json`, writes `writer/writer.parquet` to the data repo.
- [ ] **Step 1: Failing tests** (tiny model): `test_prompt_layout_exact` (golden string), `test_dataset_columns_and_size` (n = 5), `test_paragraphs_pass_checker`, `test_uses_train_rows_only`.
- [ ] **Step 2–4:** FAIL → implement → PASS. Commit `feat(explain): writer training data`.
- [ ] **Step 5 (owner, T4):** run part A of `14_writer.ipynb` (5,000 films × 12 forward passes; record the time in `PROGRESS.md`).

### Task 8: Writer adapter training

**Files:** Create `llm_movies/explain/writer_train.py`, `configs/writer/writer.yaml`, `notebooks/14_writer.ipynb` (part B); Test `tests/explain/test_writer_train.py`

**Interfaces:**
- `WriterConfig` (frozen: `run_name="writer", base_model="Qwen/Qwen3-1.7B-Base", max_len=384, lora_r=16, lora_alpha=32, lora_dropout=0.05, lr=2e-4, batch_size=8, grad_accum=2, epochs=2, eval_frac=0.05, eval_every=0.25, patience=3, seed=42, hub_repo, data_repo`), `load_writer_config(path)`.
- `train_writer(cfg, data: Path, *, api=None, lm=None, tokenizer=None, device=None) -> dict`: causal-LM fine-tuning of a fresh LoRA adapter named `"writer"` on `prompt + " " + paragraph + eos`, loss on the paragraph tokens only (prompt labels −100); 5% of the films held out (by `tmdb_id`, seeded) for eval loss; early stopping like the predictor; `best`/`last` to `runs/writer/` in one commit each (adapter, `state.json` last); resumable.
- [ ] **Step 1: Failing tests** (tiny model): `test_prompt_tokens_not_in_loss`, `test_eval_split_by_film_and_seeded`, `test_loss_decreases`, `test_resume_same_state`, `test_adapter_name_is_writer`.
- [ ] **Step 2–4:** FAIL → implement → PASS. Commit `feat(explain): writer adapter training`.
- [ ] **Step 5 (owner, T4):** run part B; record the best eval loss and time in `PROGRESS.md`.

### Task 9: The Explainer

**Files:** Create `llm_movies/explain/explain.py`; Test `tests/explain/test_explain.py`

**Interfaces:**
- `load_writer_into(predictor: Predictor, run_name: str = "writer", *, api=None) -> None`: loads the writer adapter onto the predictor's PEFT model under the name `"writer"`, so both share one base in memory; generation switches adapters with `set_adapter` and switches back afterwards.
- `Explainer(predictor, nv: NeutralValues, *, use_writer: bool = True, max_new_tokens: int = 200)`; `explain(r: ResolvedFilm) -> dict` in the Global Constraints' response shape: measures effects, writes with the writer (greedy, stop at eos or a blank line), runs `check`; on failure or without a writer, uses `template_paragraph`; revenue in USD (`exp` of log), effects only for active groups, `model_version` from the predictor.
- `Explainer.from_hub(run_name="final", writer_run="writer", **kw)`.
- [ ] **Step 1: Failing tests** (tiny model and a fake writer): `test_response_shape`, `test_bad_writer_text_falls_back`, `test_good_writer_text_used`, `test_no_writer_uses_template`, `test_predictor_adapter_restored_after_writing` (a prediction before and after `explain` is identical), `test_revenue_in_dollars`.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `feat(explain): explainer with writer and fallback`.

### Task 10: Explanation evaluation and the owner's read-through

**Files:** Create `llm_movies/eval/explain_eval.py`, `notebooks/15_explain_eval.ipynb`, `reports/phase3_explanations.md`, `reports/phase3_samples.md`; Test `tests/eval/test_explain_eval.py`

**Interfaces:**
- `evaluate_explanations(explainer, val_df, n: int = 300, seed: int = 0) -> dict`: on `n` validation films: writer pass rate and fallback rate, the checker's most common problems, mean words; **direction sanity**: among films whose director (and, separately, lead actor) has an earlier median revenue above the neutral record, the share with director (cast) `revenue_x > 1`; median `explain()` time on the current device. CLI writes both reports; `phase3_samples.md` holds 30 films (seeded) with their prompt lines, effects and the paragraph shown.
- [ ] **Step 1:** Failing test `test_report_from_fake_explainer` (rates and sanity shares on a fake) → implement → PASS → commit `feat(eval): explanation evaluation`.
- [ ] **Step 2 (owner, T4 then Colab CPU):** run `15_explain_eval.ipynb` on T4 (300 films), then the timing cell on a CPU runtime (10 films, 2 threads) for Phase 5's latency budget.
- [ ] **Step 3: Decision with Dimitris** after he reads the 30 paragraphs: keep the writer when its pass rate is ≥ 90% and the paragraphs read well; otherwise serve templates only (the writer stays as a documented experiment). Pre-set flags: a direction-sanity share below 70% for director or cast is investigated before Phase 4.
- [ ] **Step 4:** Record the decision in `reports/phase3_explanations.md` and `PROGRESS.md`; tick the roadmap; commit `docs: Phase 3 results`. Phase 3 done; write the Phase 4 plan.
