"""Seeded random (pred, effects) sets for the paragraph tests (templates and the faithfulness checker)."""

import math
import random

import numpy as np

from llm_movies.explain.effects import Effect
from llm_movies.explain.neutral import GROUPS

# exactly at and just past each negligible floor, no change, very small and very large
EDGE_X = (math.exp(0.05), math.exp(-0.05), 0.95, 0.951, 1.05, 1.06, 1.0, 0.04, 0.06, 12.0)
EDGE_D = (0.02, -0.02, 0.019, -0.019, 0.021, -0.021, 0.06, 0.0, 3.0, -3.0)
REVENUE = (950e3, 999.6e3, 1.2e9, 40.0, 3e9)
SCORE = (0.0, 0.04, 6.8, 9.96, 10.0)


def _quantiles(rng: random.Random) -> np.ndarray:
    mid = math.log(rng.choice(REVENUE) if rng.random() < 0.5 else rng.uniform(1e5, 1e9))
    score = rng.choice(SCORE) if rng.random() < 0.5 else rng.uniform(2, 9)
    return np.array([
        [mid - rng.uniform(0, 2), mid, mid + rng.uniform(0, 2)],
        [max(score - rng.uniform(0, 2), 0.0), score, min(score + rng.uniform(0, 2), 10.0)],
    ])


def _effect(rng: random.Random, group: str) -> Effect:
    x = rng.choice(EDGE_X) if rng.random() < 0.3 else math.exp(rng.uniform(-3.2, 2.5))
    d = rng.choice(EDGE_D) if rng.random() < 0.3 else rng.uniform(-1.5, 1.5)
    return Effect(group, x, d)


def random_sets(n: int = 500, seed: int = 0) -> list[tuple[np.ndarray, list[Effect]]]:
    """n sets of 0 to 13 effects (one per group); the first ones have 0, 1, 11, 12 and 13."""
    rng = random.Random(seed)
    sizes = [0, 1, 11, 12, 13]
    sizes += [rng.randint(0, len(GROUPS)) for _ in range(n - len(sizes))]
    return [(_quantiles(rng), [_effect(rng, g) for g in rng.sample(list(GROUPS), size)]) for size in sizes]
