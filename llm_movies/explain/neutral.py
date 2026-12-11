"""The effect groups and the "neutral" version of each, used to measure how much an input group moves a prediction.

    active_groups(cfg)                  -> the groups the run's model actually reads, in GROUPS order
    NeutralValues.fit(train_df)         -> typical values, from the train rows only (to_json() / from_json(text))
    neutralize(resolved, group, values) -> a copy of the film with that group's fields made typical or absent

People become nameless records holding the role's median, optional groups become absent, required groups take the most
common value or the median. A director, cast, source or country list the film does not have stays absent. release_year
and release_month belong to no group and never change.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from statistics import median
from typing import Any

import pandas as pd

from llm_movies.contract.form import MIN_ACTORS
from llm_movies.model.config import TrainConfig
from llm_movies.prompt.resolve import ResolvedFilm

GROUPS: dict[str, tuple[str, ...]] = {
    "director": ("director", "director_age"),
    "cast": ("cast", "lead_age", "collaborations"),
    "writers": ("writers",),
    "production": ("producers", "composer", "companies"),
    "distributor": ("distributor",),
    "budget": ("budget",),
    "release_timing": ("release_day", "release_type", "competition"),
    "genres_themes": ("genres", "themes"),
    "source_franchise": ("source_material", "franchise", "installment"),
    "rating_runtime": ("certification", "runtime"),
    "language_countries": ("language", "countries"),
    "text": ("synopsis", "tagline"),
    "source_strength": ("source_strength",),
}
# The render groups (render.HIDEABLE) that make up each group; empty where render cannot hide all of it.
GROUP_HIDE: dict[str, frozenset[str]] = {
    **{group: frozenset() for group in GROUPS},
    "writers": frozenset({"writers"}),
    "production": frozenset({"producers", "composer", "companies"}),
    "distributor": frozenset({"distributor"}),
    "budget": frozenset({"budget"}),
    "source_franchise": frozenset({"source_material", "franchise"}),
    "text": frozenset({"synopsis", "tagline"}),
    "source_strength": frozenset({"source_strength"}),
}


def active_groups(cfg: TrainConfig) -> list[str]:
    """Every group except those the run never shows the model."""
    dropped = set(cfg.drop_groups)
    if "source_material" in dropped:
        dropped.add("source_strength")  # render hides the strength together with the source
    return [group for group in GROUPS if not (GROUP_HIDE[group] and GROUP_HIDE[group] <= dropped)]


def _median(values: Iterable[float | None], cast: type = int) -> Any:
    known = [v for v in values if v is not None]
    if not known:
        return None
    return round(median(known)) if cast is int else float(median(known))


def _mode(values: Iterable[str | None]) -> str | None:
    counts = Counter(v for v in values if v is not None)
    return min(counts, key=lambda v: (-counts[v], v)) if counts else None  # ties: alphabetical


def _typical(records: Iterable[dict[str, Any] | None], awards: bool = True) -> dict[str, Any]:
    """The nameless median record of the known people or companies (at least one earlier film)."""
    known = [r for r in records if r is not None and r["films"] >= 1]
    out = {
        "name": None,
        "films": _median(r["films"] for r in known) or 0,
        "revenue_usd": _median((r["revenue_usd"] for r in known), float),
        "score": _median((r["score"] for r in known), float),
    }
    if awards:
        out["wins"] = _median(r["wins"] for r in known) or 0
        out["nominations"] = _median(r["nominations"] for r in known) or 0
    return out


@dataclass(frozen=True)
class NeutralValues:
    director: dict[str, Any]
    writer: dict[str, Any]
    actor: dict[str, Any]
    producer: dict[str, Any]
    composer: dict[str, Any]
    distributor: dict[str, Any]
    company: dict[str, Any]
    genre: str | None
    theme: str | None
    certification: str | None
    language: str | None
    country: str | None
    release_type: str | None
    runtime: int | None
    competition: int | None
    director_age: int | None
    lead_age: int | None

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> NeutralValues:
        """From the rows with split == "train" only."""
        films = [ResolvedFilm.from_json(t) for t in train_df.loc[train_df["split"] == "train", "resolved_json"]]
        return cls(
            director=_typical(f.director for f in films),
            writer=_typical(p for f in films for p in f.writers),
            actor=_typical(p for f in films for p in f.cast),
            producer=_typical(p for f in films for p in f.producers),
            composer=_typical(f.composer for f in films),
            distributor=_typical((f.distributor for f in films), awards=False),
            company=_typical((c for f in films for c in f.companies), awards=False),
            genre=_mode(g for f in films for g in f.genres),
            theme=_mode(t for f in films for t in f.themes),
            certification=_mode(f.certification for f in films),
            language=_mode(f.language for f in films),
            country=_mode(c for f in films for c in f.countries),
            release_type=_mode(f.release_type for f in films),
            runtime=_median(f.runtime for f in films),
            competition=_median(f.competition for f in films),
            director_age=_median(f.director_age for f in films),
            lead_age=_median(f.lead_age for f in films),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> NeutralValues:
        return cls(**json.loads(text))


def _one(value: str | None) -> list[str]:
    return [] if value is None else [value]


def neutralize(r: ResolvedFilm, group: str, nv: NeutralValues) -> ResolvedFilm:
    """A copy of the film with one group made neutral; the film passed in is not changed."""
    if group not in GROUPS:
        raise ValueError(f"unknown effect group {group!r}; expected one of {tuple(GROUPS)}")
    if (group == "director" and r.director is None) or (group == "cast" and not r.cast):
        return r  # nothing to take away: no effect is reported
    changes: dict[str, dict[str, Any]] = {
        "director": {"director": dict(nv.director), "director_age": nv.director_age},
        "cast": {
            "cast": [dict(nv.actor) for _ in range(max(len(r.cast), MIN_ACTORS))],
            "lead_age": nv.lead_age,
            "collaborations": 0,
        },
        "writers": {"writers": []},
        "production": {"producers": [], "composer": None, "companies": []},
        "distributor": {"distributor": None},
        "budget": {"budget": None},
        "release_timing": {"release_day": None, "release_type": nv.release_type, "competition": nv.competition},
        "genres_themes": {"genres": _one(nv.genre), "themes": _one(nv.theme)},
        "source_franchise": {
            "source_material": None if r.source_material is None else "original",
            "franchise": None,
            "installment": None,
        },
        "rating_runtime": {"certification": nv.certification, "runtime": nv.runtime},
        "language_countries": {"language": nv.language, "countries": _one(nv.country) if r.countries else []},
        "text": {"synopsis": None, "tagline": None},
        "source_strength": {"source_strength": None},
    }
    return replace(r, **changes[group])
