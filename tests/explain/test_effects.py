import copy
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from llm_movies.calibrate.cqr import Calibration
from llm_movies.explain.effects import Effect, measure_effects, measure_many, top
from llm_movies.explain.neutral import NeutralValues, active_groups, neutralize
from llm_movies.inference.predictor import Predictor
from llm_movies.model.config import TrainConfig
from llm_movies.model.data import TargetScaler
from llm_movies.model.predictor import build_predictor
from llm_movies.prompt.render import render
from llm_movies.prompt.resolve import ResolvedFilm


def _record(name, films):
    return {"name": name, "films": films, "revenue_usd": 1e8, "score": 7.0, "wins": 1, "nominations": 2}


def _company(films):
    return {"name": None, "films": films, "revenue_usd": 1e8, "score": 6.0}


NV = NeutralValues(
    director=_record(None, 3), writer=_record(None, 3), actor=_record(None, 3), producer=_record(None, 3),
    composer=_record(None, 3), distributor=_company(3), company=_company(3), genre="Drama", theme="heist",
    certification="PG", language="en", country="US", release_type="wide", runtime=100, competition=2, director_age=50,
    lead_age=32,
)


def film(**over):
    """A director the fake predictor reacts to and a $200M budget; no writers, synopsis or tagline."""
    base = {
        "genres": ["War"], "release_year": 2010, "release_month": 6, "release_day": 4, "runtime": 140, "language": "de",
        "certification": "R", "release_type": "limited", "countries": ["DE"], "themes": ["zombies"], "budget": 2e8,
        "synopsis": None, "tagline": None, "source_material": None, "franchise": None, "installment": None,
        "director": _record("Nolan", 12), "writers": [], "cast": [_record("Carl", 8)], "producers": [], "composer": None,
        "distributor": None, "companies": [], "competition": 0, "collaborations": 0, "director_age": 40, "lead_age": 30,
        "source_strength": None,
    }
    return ResolvedFilm(**{**base, **over})


CFG = TrainConfig(run_name="t", base_model="unused", anonymize=False)


class FakePredictor:
    """revenue_log 16 and score 6 (or score_base), moved by substrings of the text; p10 and p90 are the median -1 and
    +1, and with `spread` a director also pushes them away from the median, p90 twice as far as p10."""

    device = "fake-device"

    def __init__(self, cfg=CFG, calibration=None, jitter=0.0, spread=0.0, score_base=6.0):
        self.cfg, self.calibration, self.jitter = cfg, calibration, jitter
        self.spread, self.score_base = spread, score_base
        self.calls = []  # (texts, batch_size)

    def predict_texts(self, texts, batch_size=16):
        self.calls.append((list(texts), batch_size))
        out = []
        for i, text in enumerate(texts):  # jitter: the same text scores differently at another place in the batch
            revenue = 16.0 + 0.5 * ("Nolan" in text) + 1.0 * ("Budget: $200M" in text) + self.jitter * i
            score = self.score_base + 0.3 * ("Nolan" in text) - 0.1 * ("Budget: $200M" in text) + self.jitter * i
            low = 1 + self.spread * ("Nolan" in text)
            high = 1 + 2 * self.spread * ("Nolan" in text)
            out.append([[revenue - low, revenue, revenue + high], [score - low, score, score + high]])
        return np.array(out, dtype=np.float32)


def by_group(effects):
    return {e.group: e for e in effects}


def test_sign_convention():
    pred, effects = measure_effects(FakePredictor(), film(), NV)
    np.testing.assert_allclose(pred, [[16.5, 17.5, 18.5], [5.2, 6.2, 7.2]], rtol=1e-6)
    e = by_group(effects)
    assert e["director"].revenue_x == pytest.approx(math.exp(0.5)) and e["director"].revenue_x > 1
    assert e["director"].score_delta == pytest.approx(0.3, abs=1e-5)
    assert e["budget"].revenue_x == pytest.approx(math.exp(1.0))
    assert e["budget"].score_delta == pytest.approx(-0.1, abs=1e-5)
    assert (e["cast"].revenue_x, e["cast"].score_delta) == (1.0, 0.0)
    assert all(type(x.revenue_x) is float and type(x.score_delta) is float for x in effects)


def test_effect_is_on_the_median():
    # the director moves p10 by 0.3 and p90 by 0.9 (revenue), p50 by 0.5; only p50 counts
    e = by_group(measure_effects(FakePredictor(spread=0.2), film(), NV)[1])
    assert e["director"].revenue_x == pytest.approx(math.exp(0.5))
    assert e["director"].score_delta == pytest.approx(0.3, abs=1e-5)


def test_one_batch_of_1_plus_groups():
    cfg = TrainConfig(run_name="t", base_model="unused", anonymize=True, drop_groups=("budget",))
    predictor = FakePredictor(cfg)
    _, effects = measure_effects(predictor, film(), NV)
    groups = active_groups(cfg)
    assert "budget" not in groups
    assert [e.group for e in effects] == groups
    [(texts, batch_size)] = predictor.calls
    hidden = frozenset({"budget"})
    assert texts == [render(film(), hidden, anonymize=True)] + [
        render(neutralize(film(), g, NV), hidden, anonymize=True) for g in groups
    ]
    assert batch_size == len(texts) == 1 + len(groups)


def test_absent_group_has_no_effect():
    _, effects = measure_effects(FakePredictor(jitter=0.01), film(budget=None), NV)
    e = by_group(effects)
    for group in ("writers", "production", "distributor", "budget", "text", "source_strength"):
        assert (e[group].revenue_x, e[group].score_delta) == (1.0, 0.0), group
    assert e["director"].revenue_x != 1.0  # a group that is there still moves

    _, effects = measure_effects(FakePredictor(jitter=0.01), film(director=None, cast=[]), NV)
    e = by_group(effects)
    for group in ("director", "cast"):
        assert (e[group].revenue_x, e[group].score_delta) == (1.0, 0.0), group
    assert e["budget"].revenue_x != 1.0

    # only one of the two is missing: the other group is still measured. The fake reacts to the director's name only, so
    # for the cast it is the jitter (another place in the batch) that shows a neutral copy was scored.
    for gone, kept, over in (("director", "cast", {"director": None}), ("cast", "director", {"cast": []})):
        e = by_group(measure_effects(FakePredictor(jitter=0.01), film(**over), NV)[1])
        assert (e[gone].revenue_x, e[gone].score_delta) == (1.0, 0.0), gone
        assert e[kept].revenue_x != 1.0, kept


def test_calibration_widens_the_actual_prediction_only():
    cal = Calibration(revenue_width=0.5, score_width=0.25, n_revenue=9, n_score=9, alpha=0.2, run_name="t")
    pred, effects = measure_effects(FakePredictor(calibration=cal), film(), NV)
    np.testing.assert_allclose(pred, [[16.0, 17.5, 19.0], [4.95, 6.2, 7.45]], rtol=1e-6)
    assert effects == measure_effects(FakePredictor(), film(), NV)[1]


def test_effects_ignore_the_score_clip():
    # only the clip to [0, 10] moves a calibrated median. Score base 10: the film is 10 + 0.3 - 0.1 = 10.2 (reported as
    # 10), without the director 9.9, without the budget 10.3. Effects: 10.2 - 9.9 = 0.3 and 10.2 - 10.3 = -0.1.
    cal = Calibration(revenue_width=0.5, score_width=0.25, n_revenue=9, n_score=9, alpha=0.2, run_name="t")
    pred, effects = measure_effects(FakePredictor(calibration=cal, score_base=10.0), film(), NV)
    assert pred[1, 1] == 10.0
    e = by_group(effects)
    assert e["director"].score_delta == pytest.approx(0.3, abs=1e-5)
    assert e["budget"].score_delta == pytest.approx(-0.1, abs=1e-5)


def test_measure_many_equals_single():
    films = [film(), film(budget=None), film(director=None), film(budget=5e7), film(writers=[_record("W", 2)])]
    cal = Calibration(revenue_width=0.5, score_width=0.25, n_revenue=9, n_score=9, alpha=0.2, run_name="t")
    predictor = FakePredictor(calibration=cal)  # so each film's own prediction must be the calibrated one
    many = measure_many(predictor, films, NV, batch_films=2)
    n = 1 + len(active_groups(CFG))
    assert [(len(texts), size) for texts, size in predictor.calls] == [(2 * n, 2 * n), (2 * n, 2 * n), (n, n)]
    assert len(many) == len(films)
    for r, (pred, effects) in zip(films, many, strict=True):
        single_pred, single_effects = measure_effects(FakePredictor(calibration=cal), r, NV)
        np.testing.assert_array_equal(pred, single_pred)
        assert effects == single_effects
    assert many[0][1] != many[1][1]  # the films do differ, so a wrong offset would show
    by_default = FakePredictor()
    measure_many(by_default, films, NV)  # four films per batch unless told otherwise
    assert [size for _, size in by_default.calls] == [4 * n, n]


def test_measure_many_of_nothing():
    predictor = FakePredictor()
    assert measure_many(predictor, [], NV) == []
    assert predictor.calls == []


def test_negligible_filtered():
    revenue = [Effect(name, math.exp(x), 0.0) for name, x in [("a", 0.049), ("b", 0.051), ("c", -0.049), ("d", -0.051)]]
    raising, lowering = top(revenue, "revenue")
    assert ([e.group for e in raising], [e.group for e in lowering]) == (["b"], ["d"])
    score = [Effect(name, 1.0, x) for name, x in [("a", 0.019), ("b", 0.021), ("c", -0.019), ("d", -0.021)]]
    raising, lowering = top(score, "score")
    assert ([e.group for e in raising], [e.group for e in lowering]) == (["b"], ["d"])
    # exactly 0.02 points is not negligible ("strictly below"); no float revenue_x has |ln| of exactly 0.05
    raising, lowering = top([Effect("e", 1.0, 0.02), Effect("f", 1.0, -0.02)], "score")
    assert ([e.group for e in raising], [e.group for e in lowering]) == (["e"], ["f"])
    # each target is filtered on its own
    mixed = [Effect("m", 2.0, 0.001), Effect("n", 1.001, -0.5)]
    assert top(mixed, "revenue") == ([mixed[0]], [])
    assert top(mixed, "score") == ([], [mixed[1]])


def test_top_sorted_and_capped_at_3():
    effects = [  # revenue_x and score_delta rank the groups differently
        Effect("a", 1.2, -0.1), Effect("b", 0.9, 0.2), Effect("c", 2.0, -0.4), Effect("d", 0.5, 0.5),
        Effect("e", 1.5, -0.3), Effect("f", 0.7, 0.4), Effect("g", 1.1, -0.2), Effect("h", 0.8, 0.3),
    ]
    names = lambda pair: [[e.group for e in side] for side in pair]
    assert names(top(effects, "revenue")) == [["c", "e", "a"], ["d", "f", "h"]]
    assert names(top(effects, "score")) == [["d", "f", "h"], ["c", "e", "g"]]
    assert names(top(effects, "revenue", k=1)) == [["c"], ["d"]]
    ties = [Effect(n, 2.0, -1.0) for n in "xyzw"]
    assert names(top(ties, "revenue")) == [["x", "y", "z"], []]
    assert names(top(ties, "score")) == [[], ["x", "y", "z"]]


def test_actual_prediction_matches_real_predictor(golden_film, tiny_lm, tiny_tokenizer):
    cfg = TrainConfig(
        run_name="t", base_model="unused", max_len=768, lora_r=4, drop_groups=("budget",), anonymize=True,
    )
    torch.manual_seed(1)
    model = build_predictor(cfg, lm=copy.deepcopy(tiny_lm))
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
    scaler = TargetScaler([17.0, 6.5], [1.5, 0.8])
    predictor = Predictor(cfg, model, scaler, tiny_tokenizer, torch.device("cpu"), "t@0")
    predictor.calibration = Calibration(0.5, 0.25, 9, 9, 0.2, "t")
    r = replace(golden_film, release_type="limited")
    actual, effects = measure_effects(predictor, r, NV)
    np.testing.assert_allclose(actual, predictor.predict([r])[0], atol=1e-5)
    assert not np.allclose(actual, predictor.predict([r], calibrated=False)[0], atol=1e-3)
    assert [e.group for e in effects] == active_groups(cfg)
    assert any(e.revenue_x != 1.0 for e in effects)
