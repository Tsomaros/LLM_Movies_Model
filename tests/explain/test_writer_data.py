import copy
import io
import math
import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from calibrate.test_cqr import _RepoSpyHub
from inference.test_predictor import CFG as TINY_CFG
from inference.test_predictor import _frame
from random_sets import random_sets
from test_effects import CFG, NV, FakePredictor, film

from llm_movies.calibrate.cqr import Calibration
from llm_movies.explain import writer_data
from llm_movies.explain.effects import Effect, measure_effects
from llm_movies.explain.faithfulness import CheckResult
from llm_movies.explain.neutral import NeutralValues
from llm_movies.explain.templates import (
    EFFECTS_NOTE,
    GROUP_PHRASES,
    format_points,
    format_x,
    named_effects,
    template_paragraph,
)
from llm_movies.explain.writer_data import build_writer_dataset, run, writer_prompt
from llm_movies.inference.predictor import Predictor
from llm_movies.model.checkpoint import save_checkpoint
from llm_movies.model.data import TargetScaler
from llm_movies.model.predictor import build_predictor

CAL = Calibration(revenue_width=0.5, score_width=0.25, n_revenue=9, n_score=9, alpha=0.2, run_name="t")
COLUMNS = ["tmdb_id", "prompt", "paragraph", "seed"]


def films_frame(n_train=8, n_other=4):
    """Films the fake predictor tells apart (director, budget), each with its own runtime. The non-train rows are far
    longer, so a median that included them would show."""
    plain = {"name": "Other", "films": 2, "revenue_usd": 1e7, "score": 5.0, "wins": 0, "nominations": 0}
    train = [
        film(runtime=90 + i * i, budget=2e8 if i % 3 else 5e7, **({"director": plain} if i % 2 else {}))
        for i in range(n_train)
    ]
    other = [film(runtime=300)] * n_other
    return pd.DataFrame(
        {
            "tmdb_id": range(100, 100 + n_train + n_other),
            "split": ["train"] * n_train + ["calibration", "validation"] * (n_other // 2),
            "resolved_json": [f.to_json() for f in train + other],
        }
    )


def test_prompt_layout_exact():
    pred = np.array([[math.log(12e6), math.log(45e6), math.log(1.6e8)], [5.7, 6.44, 7.1]])
    effects = [
        Effect("director", 1.8, 0.001),  # negligible for the score
        Effect("cast", 1.3, 0.2),
        Effect("budget", 0.7, 0.4),
        Effect("writers", 1.1, 0.0),
        Effect("text", 1.2, 0.0),  # the third largest raise, so "writers" is cut
    ]
    assert writer_prompt(pred, effects) == (
        "Revenue: $12M / $45M / $160M\n"
        "Score: 5.7 / 6.4 / 7.1\n"
        "Revenue up: director ×1.8; cast ×1.3; text ×1.2\n"
        "Revenue down: budget ×0.7\n"
        "Score up: budget +0.4 points; cast +0.2 points\n"
        "Score down: none\n"
        "Paragraph:"
    )
    assert writer_prompt(pred, [Effect("cast", 1.0, -0.3)]).split("\n")[2:6] == [
        "Revenue up: none", "Revenue down: none", "Score up: none", "Score down: cast −0.3 points",
    ]


def test_dataset_columns_and_size(capsys):
    df = films_frame()
    predictor = FakePredictor(calibration=CAL)
    out = build_writer_dataset(predictor, df, NV, n=5)
    assert list(out.columns) == COLUMNS
    assert len(out) == 5 and out["tmdb_id"].is_unique and list(out["seed"]) == [0, 1, 2, 3, 4]
    assert [size for _, size in predictor.calls] == [4 * 14, 14]  # four films per batch (the film and 13 groups)
    # the same films for the same seed, others for another one
    assert list(build_writer_dataset(FakePredictor(), df, NV, n=5)["tmdb_id"]) == list(out["tmdb_id"])
    assert list(build_writer_dataset(FakePredictor(), df, NV, n=5, seed=1)["tmdb_id"]) != list(out["tmdb_id"])
    by_two = FakePredictor()
    build_writer_dataset(by_two, df, NV, n=3, batch_films=2)
    assert [size for _, size in by_two.calls] == [28, 14]
    assert "5/5 films, " in capsys.readouterr().out


def test_paragraphs_pass_checker(capsys, monkeypatch):
    monkeypatch.setattr(writer_data, "CHUNK", 3)  # so the rows span several chunks
    df = films_frame()
    out = build_writer_dataset(FakePredictor(calibration=CAL), df, NV, n=100)
    assert len(out) == 8 and "dropped 0 of 8" in capsys.readouterr().out
    assert out["paragraph"].str.contains(EFFECTS_NOTE, regex=False).any()  # there are effects to get wrong
    by_id = df.set_index("tmdb_id")["resolved_json"]
    for row in out.itertuples():  # each row's own prediction and effects, and a seed of its own
        r = writer_data.ResolvedFilm.from_json(by_id[row.tmdb_id])
        pred, effects = measure_effects(FakePredictor(calibration=CAL), r, NV)
        assert row.prompt == writer_prompt(pred, effects)
        assert row.paragraph == template_paragraph(pred, effects, seed=row.seed)
    assert list(out["seed"]) == list(range(8))


# three large effects on each side of both targets, on the groups with the longest phrases: too many for 120 words
BIG = [
    Effect(group, x, d)
    for group, x, d in (
        ("source_strength", 2.3, 0.61), ("language_countries", 2.2, 0.51), ("source_franchise", 2.1, 0.41),
        ("release_timing", 0.41, -0.62), ("rating_runtime", 0.42, -0.52), ("genres_themes", 0.43, -0.42),
    )
]
BIG_PRED = np.array([[math.log(12e6), math.log(45e6), math.log(1.6e8)], [5.7, 6.4, 7.1]])
SIZE = r"×[\d.]+|[+−][\d.]+ points"


def prompt_items(prompt):
    """(group, size) of every effect the prompt lists."""
    lines = [line.split(": ", 1)[1] for line in prompt.split("\n")[2:6]]
    return [tuple(item.split(" ", 1)) for line in lines if line != "none" for item in line.split("; ")]


def assert_same_effects(prompt, paragraph):
    items = prompt_items(prompt)
    assert sorted(size for _, size in items) == sorted(re.findall(rf"\(({SIZE})\)", paragraph)), (prompt, paragraph)
    for group, size in items:
        assert any(f"{phrase} ({size})" in paragraph for phrase in GROUP_PHRASES[group]), (group, size, paragraph)


def test_prompt_lists_only_what_the_paragraph_names(monkeypatch):
    monkeypatch.setattr(writer_data, "measure_many", lambda predictor, films, nv, batch_films: [(BIG_PRED, BIG)] * len(films))
    out = build_writer_dataset(FakePredictor(), films_frame(n_train=40), NV)
    assert len(out) == 40
    for row in out.itertuples():
        assert row.paragraph == template_paragraph(BIG_PRED, BIG, seed=row.seed)
        assert len(prompt_items(row.prompt)) < 12  # trimming did happen
        assert_same_effects(row.prompt, row.paragraph)
    for i, (pred, effects) in enumerate(random_sets()):
        assert_same_effects(writer_prompt(pred, named_effects(pred, effects, i)), template_paragraph(pred, effects, seed=i))


def test_named_effects_keeps_every_effect_and_zeroes_only_the_unprinted_sizes():
    for seed in range(20):
        paragraph = template_paragraph(BIG_PRED, BIG, seed)

        def printed(e, size, paragraph=paragraph):
            return any(f"{phrase} ({size})" in paragraph for phrase in GROUP_PHRASES[e.group])

        # what the paragraph says decides, per effect and per target
        want = [
            Effect(
                e.group,
                e.revenue_x if printed(e, format_x(e.revenue_x)) else 1.0,
                e.score_delta if printed(e, format_points(e.score_delta)) else 0.0,
            )
            for e in BIG
        ]
        assert want != BIG  # something was trimmed
        assert named_effects(BIG_PRED, BIG, seed) == want, seed
    few = BIG[:1]
    assert named_effects(BIG_PRED, few, 0) == few
    # negligible sizes are never printed: ln 1.02 = 0.0198 is under the 0.05 revenue floor, 0.01 under the 0.02 score floor
    negligible = [Effect("director", 1.02, 0.5), Effect("cast", 1.5, 0.01)]
    assert named_effects(BIG_PRED, negligible, 0) == [Effect("director", 1.0, 0.5), Effect("cast", 1.5, 0.0)]


def test_stops_once_too_many_paragraphs_fail(monkeypatch, capsys):
    seen = []

    def check(paragraph, pred, effects):
        seen.append(paragraph)
        return CheckResult(False, ["made up problem"])

    monkeypatch.setattr(writer_data, "check", check)
    predictor = FakePredictor()
    with pytest.raises(ValueError, match="5 of 450"):  # the fifth is the first above 1% of 450
        build_writer_dataset(predictor, films_frame(n_train=450), NV)
    assert len(seen) == 5
    assert sum(size for _, size in predictor.calls) == writer_data.CHUNK * 14  # no second chunk was measured
    assert "made up problem" in capsys.readouterr().out


def test_prints_the_device_first_and_the_time_on_each_progress_line(monkeypatch, capsys):
    monkeypatch.setattr(writer_data, "CHUNK", 3)
    predictor = FakePredictor()
    # a clock that starts at 100 s and moves 10 s per forward batch (one batch per chunk here)
    monkeypatch.setattr(writer_data, "time", SimpleNamespace(perf_counter=lambda: 100.0 + 10 * len(predictor.calls)))
    build_writer_dataset(predictor, films_frame(), NV)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "device: fake-device"
    assert lines[1:4] == ["3/8 films, 10 s", "6/8 films, 20 s", "8/8 films, 30 s"]  # since the start, not per chunk


# more than 1% raises: 1 of 100 and 3 of 300 are exactly 1% (allowed, and 3 shows it is a share, not a count), 2 of 100 is 2%
@pytest.mark.parametrize("n, bad, raises", [(100, 1, False), (100, 2, True), (300, 3, False)])
def test_failing_paragraphs_are_dropped_up_to_one_percent(n, bad, raises, monkeypatch, capsys):
    seen = []

    def check(paragraph, pred, effects):
        seen.append(paragraph)
        return CheckResult(len(seen) > bad, [] if len(seen) > bad else ["made up problem"])

    monkeypatch.setattr(writer_data, "check", check)
    df = films_frame(n_train=n)
    if raises:
        with pytest.raises(ValueError, match=f"{bad} of {n}"):
            build_writer_dataset(FakePredictor(), df, NV)
    else:
        out = build_writer_dataset(FakePredictor(), df, NV)  # the first `bad` rows are the dropped ones
        assert len(out) == n - bad and list(out["seed"]) == list(range(bad, n))
    printed = capsys.readouterr().out
    assert f"dropped {bad} of {n}" in printed and "made up problem" in printed


def _fake_from_hub(monkeypatch, calibration=CAL):
    cfg = replace(CFG, data_repo="me/data", hub_repo="me/runs")
    predictor = FakePredictor(cfg, calibration=calibration)
    monkeypatch.setattr(Predictor, "from_hub", classmethod(lambda cls, run_name, **kw: predictor))
    return predictor


def test_uses_train_rows_only(monkeypatch, tmp_path):
    predictor = _fake_from_hub(monkeypatch)
    df = films_frame(n_train=10, n_other=20)
    df.to_parquet(tmp_path / "films.parquet")
    used = []

    def spy(predictor, frame, nv, *args, **kw):
        used.append(nv)
        return build_writer_dataset(predictor, frame, nv, *args, **kw)

    monkeypatch.setattr(writer_data, "build_writer_dataset", spy)
    run("t", tmp_path, n=3, out=tmp_path / "out", batch_films=2, api=_RepoSpyHub())
    assert [size for _, size in predictor.calls] == [2 * 14, 14]  # run hands its batch size on (13 groups per film)
    out =pd.read_parquet(tmp_path / "out" / "writer.parquet")
    train = df[df["split"] == "train"]
    assert len(out) == 3 and set(out["tmdb_id"]) <= set(train["tmdb_id"])
    saved = (tmp_path / "out" / "neutral.json").read_text(encoding="utf-8")
    # fitted on every train film: not on the sample, not on the other splits
    assert saved == NeutralValues.fit(train).to_json() == used[0].to_json()
    assert saved != NeutralValues.fit(train[train["tmdb_id"].isin(out["tmdb_id"])]).to_json()
    assert saved != NeutralValues.fit(df.assign(split="train")).to_json()

    assert set(build_writer_dataset(FakePredictor(), df, NV, n=100)["tmdb_id"]) == set(train["tmdb_id"])


def test_push_checks_the_data_repo_before_any_forward_pass(monkeypatch, tmp_path):
    predictor = _fake_from_hub(monkeypatch)
    films_frame().to_parquet(tmp_path / "films.parquet")

    class PublicDataRepo(_RepoSpyHub):
        def dataset_info(self, repo_id):  # only the data repo is public, so checking another one finds nothing
            return type("Info", (), {"private": repo_id != "me/data"})()

    hub = PublicDataRepo()
    with pytest.raises(RuntimeError, match="me/data is public"):
        run("t", tmp_path, out=tmp_path / "out", push=True, api=hub)
    assert predictor.calls == [] and hub.commits == []


def test_neutral_values_are_uploaded_before_the_loop_and_survive_its_failure(monkeypatch, tmp_path):
    predictor = _fake_from_hub(monkeypatch)
    films_frame().to_parquet(tmp_path / "films.parquet")
    hub = _RepoSpyHub()
    monkeypatch.setattr(writer_data, "check", lambda *args: CheckResult(False, ["no"]))
    committed, forward = [], predictor.predict_texts

    def predict_texts(texts, batch_size=16):
        committed.append(list(hub.commits))
        return forward(texts, batch_size)

    monkeypatch.setattr(predictor, "predict_texts", predict_texts)
    with pytest.raises(ValueError, match="fail the checker"):
        run("t", tmp_path, out=tmp_path / "out", push=True, api=hub)
    assert committed[0] == [["runs/t/neutral.json"]]  # already uploaded at the first forward pass
    assert hub.commits == [["runs/t/neutral.json"]]
    assert hub.files["runs/t/neutral.json"] == (tmp_path / "out" / "neutral.json").read_bytes()


@pytest.mark.parametrize("push", [False, True])
def test_run_refuses_a_run_without_calibration(push, monkeypatch, tmp_path):
    predictor = _fake_from_hub(monkeypatch, calibration=None)
    films_frame().to_parquet(tmp_path / "films.parquet")
    hub = _RepoSpyHub()
    with pytest.raises(ValueError, match="calibration"):
        run("t", tmp_path, out=tmp_path / "out", push=push, api=hub)
    assert predictor.calls == [] and not (tmp_path / "out").exists() and hub.commits == []


def test_run_with_the_tiny_model_writes_and_pushes(tiny_lm, tiny_tokenizer, tmp_path, capsys):
    hub = _RepoSpyHub()
    cfg = replace(TINY_CFG, data_repo="me/data")
    scaler = TargetScaler([17.0, 6.5], [1.5, 0.8])
    save_checkpoint(build_predictor(cfg, lm=copy.deepcopy(tiny_lm)), scaler, cfg, {"step": 10}, "best", api=hub)
    hub.files["runs/t/calibration.json"] = CAL.to_json().encode()
    df = _frame(8).assign(tmdb_id=range(8), split=["train"] * 6 + ["validation"] * 2)
    buffer = io.BytesIO()
    df.to_parquet(buffer)
    hub.files["films.parquet"], hub.files["locked.parquet"] = buffer.getvalue(), b"locked"
    out = tmp_path / "writer"

    def call(**kw):
        kw.update(api=hub, lm=copy.deepcopy(tiny_lm), tokenizer=tiny_tokenizer, device="cpu", hub_repo="me/runs")
        run("t", n=4, out=out, **kw)

    before = dict(hub.files)
    commits = len(hub.commits)
    call()
    assert len(hub.commits) == commits and hub.files == before  # nothing is uploaded without --push
    assert "films.parquet" in hub.downloads and "locked.parquet" not in hub.downloads
    assert hub.sources["films.parquet"] == ("me/data", "dataset")
    local = pd.read_parquet(out / "writer.parquet")
    assert list(local.columns) == COLUMNS and len(local) == 4
    assert (out / "neutral.json").read_text(encoding="utf-8") == NeutralValues.fit(df).to_json()
    assert "total" in capsys.readouterr().out

    call(push=True)
    assert "locked.parquet" not in hub.downloads  # not on the pushing path either
    assert hub.commits[commits:] == [["runs/t/neutral.json"], ["writer/writer.parquet"]]
    assert hub.targets["writer/writer.parquet"] == ("me/data", "dataset")
    assert hub.targets["runs/t/neutral.json"] == ("me/runs", "model")
    assert hub.files["writer/writer.parquet"] == (out / "writer.parquet").read_bytes()
    assert hub.files["runs/t/neutral.json"] == (out / "neutral.json").read_bytes()


def test_main_passes_its_arguments_to_run(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(writer_data, "run", lambda run_name, data, **kw: calls.append((run_name, data, kw)))
    writer_data.main(
        ["--run", "e1", "--n", "7", "--data", str(tmp_path), "--push", "--out", str(tmp_path / "o"), "--batch-films", "2"]
    )
    writer_data.main([])
    assert calls == [
        ("e1", tmp_path, {"n": 7, "push": True, "out": tmp_path / "o", "batch_films": 2}),
        ("final", None, {"n": 5000, "push": False, "out": writer_data.OUT, "batch_films": 4}),
    ]
    assert writer_data.OUT.as_posix() == "build/writer"
