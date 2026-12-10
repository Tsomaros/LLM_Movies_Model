"""How much each input group moves a prediction: the film against one copy per group with that group made neutral.

    measure_effects(predictor, film, values)  -> (the film's calibrated (2, 3) prediction, one Effect per active group)
    measure_many(predictor, films, values)    -> the same per film, several films' copies in each forward batch
    top(effects, "revenue" or "score")        -> (the largest raising, the largest lowering) effects

An effect is actual minus neutral on the median: revenue_x is the revenue ratio (predictions are log revenue), score_delta
is in score points. Calibration never moves the median, so effects use the uncalibrated predictions. A neutral copy that
reads the same as the film has exactly no effect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from llm_movies.calibrate.cqr import apply
from llm_movies.explain.neutral import NeutralValues, active_groups, neutralize
from llm_movies.prompt.render import render
from llm_movies.prompt.resolve import ResolvedFilm

if TYPE_CHECKING:
    from llm_movies.inference.predictor import Predictor

# smaller changes of the median are negligible: |ln revenue_x| and |score_delta|
NEGLIGIBLE = {"revenue": 0.05, "score": 0.02}


@dataclass(frozen=True)
class Effect:
    group: str
    revenue_x: float
    score_delta: float


def measure_effects(predictor: Predictor, r: ResolvedFilm, nv: NeutralValues) -> tuple[np.ndarray, list[Effect]]:
    return measure_many(predictor, [r], nv)[0]


def measure_many(
    predictor: Predictor, films: list[ResolvedFilm], nv: NeutralValues, batch_films: int = 4
) -> list[tuple[np.ndarray, list[Effect]]]:
    cfg = predictor.cfg
    groups = active_groups(cfg)
    hidden = frozenset(cfg.drop_groups)
    size = 1 + len(groups)  # texts per film: the film itself, then one per group
    out = []
    for start in range(0, len(films), batch_films):
        texts = [
            render(variant, hidden, anonymize=cfg.anonymize)  # as Predictor.predict renders
            for r in films[start : start + batch_films]
            for variant in (r, *(neutralize(r, g, nv) for g in groups))
        ]
        raw = predictor.predict_texts(texts, batch_size=len(texts))
        for i in range(0, len(texts), size):
            actual = raw[i : i + 1]
            if predictor.calibration is not None:
                actual = apply(actual, predictor.calibration)
            effects = [
                Effect(g, 1.0, 0.0) if texts[j] == texts[i] else _effect(g, raw[i], raw[j])
                for j, g in enumerate(groups, start=i + 1)
            ]
            out.append((actual[0], effects))
    return out


def _effect(group: str, actual: np.ndarray, neutral: np.ndarray) -> Effect:
    revenue, score = (float(actual[k, 1]) - float(neutral[k, 1]) for k in (0, 1))
    return Effect(group, math.exp(revenue), score)


def top(effects: list[Effect], target: Literal["revenue", "score"], k: int = 3) -> tuple[list[Effect], list[Effect]]:
    """(raising, lowering), each the k largest first, ties in the given order; negligible effects are left out."""
    floor = NEGLIGIBLE[target]
    change = (lambda e: math.log(e.revenue_x)) if target == "revenue" else (lambda e: e.score_delta)
    ordered = sorted((e for e in effects if abs(change(e)) >= floor), key=lambda e: abs(change(e)), reverse=True)
    return [e for e in ordered if change(e) > 0][:k], [e for e in ordered if change(e) < 0][:k]
