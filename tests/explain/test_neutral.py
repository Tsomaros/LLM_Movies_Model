from dataclasses import asdict, fields, replace
from pathlib import Path

import pandas as pd
import pytest

from llm_movies.explain.neutral import GROUP_HIDE, GROUPS, NeutralValues, active_groups, neutralize
from llm_movies.model.config import TrainConfig, load_train_config
from llm_movies.prompt.render import HIDEABLE, render
from llm_movies.prompt.resolve import ResolvedFilm

FINAL = Path(__file__).parents[2] / "configs" / "train" / "final.yaml"


def person(name, films=12, revenue=480_000_000.0, score=7.1, wins=2, noms=5):
    return {"name": name, "films": films, "revenue_usd": revenue, "score": score, "wins": wins, "nominations": noms}


def company(name, films=3, revenue=90_000_000.0, score=6.5):
    return {"name": name, "films": films, "revenue_usd": revenue, "score": score}


def film(**over):
    base = {
        "genres": [], "release_year": 2010, "release_month": 6, "release_day": 4, "runtime": None, "language": None,
        "certification": None, "release_type": None, "countries": [], "themes": [], "budget": None, "synopsis": None,
        "tagline": None, "source_material": None, "franchise": None, "installment": None, "director": None, "writers": [],
        "cast": [], "producers": [], "composer": None, "distributor": None, "companies": [], "competition": 0,
        "collaborations": 0, "director_age": None, "lead_age": None, "source_strength": None,
    }
    return ResolvedFilm(**{**base, **over})


def frame(rows):
    return pd.DataFrame({"split": [s for s, _ in rows], "resolved_json": [f.to_json() for _, f in rows]})


def train_frame():
    """Three train films with hand-worked medians, then non-train films that would move every median and mode."""
    first = film(
        genres=["Western", "Drama"], themes=["revenge", "heist"], runtime=90, language="fr", certification="R",
        release_type="limited", countries=["US", "FR"], competition=1, director_age=40, lead_age=30,
        director=person("A", 1, 10.0, 5.0, 0, 1), writers=[person("W1", 2, 20.0, 6.0, 1, 2)],
        cast=[person("C1", 1, None, 4.0, 0, 0), person("Debut", 0, 999.0, 9.9, 9, 9)],
        producers=[person("P1", 4, 40.0, 6.4, 3, 7)], composer=person("M1", 6, 60.0, 6.6, 4, 8),
        distributor=company("D1", 2, 100.0, 5.5), companies=[company("K1", 1, 10.0, 5.0), company("K0", 0, 5000.0, 9.0)],
    )
    second = film(
        genres=["Drama"], themes=["heist"], runtime=100, language="en", certification="PG", release_type="wide",
        countries=["FR"], competition=2, director_age=50, director=person("B", 3, 30.0, None, 2, 3),
        cast=[person("C2", 3, 10.0, 6.0, 1, 2), person("C3", 5, 30.0, 8.0, 2, 4)],
        distributor=company("D2", 4, 300.0, 6.5), companies=[company("K2", 3, 30.0, 6.0), company("K3", 5, 500.0, 9.0)],
    )
    third = film(
        genres=["Action"], themes=["revenge"], runtime=131, language="en", certification="PG", release_type="wide",
        countries=["US"], competition=6, director_age=60, lead_age=34, director=person("C", 5, 500.0, 7.0, 4, 8),
        distributor=company("D3", 9, 500.0, 7.5),
    )  # director C's revenue and company K3 are outliers: a mean would not give the median
    other = film(
        genres=["War"], themes=["zombies"], runtime=300, language="de", certification="G", release_type="streaming-only",
        countries=["DE"], competition=40, director_age=90, lead_age=90, director=person("Z", 90, 9e9, 9.9, 90, 90),
        writers=[person("Z", 90, 9e9, 9.9, 90, 90)], cast=[person("Z", 90, 9e9, 9.9, 90, 90)] * 9,
        producers=[person("Z", 90, 9e9, 9.9, 90, 90)], composer=person("Z", 90, 9e9, 9.9, 90, 90),
        distributor=company("Z", 90, 9e9, 9.9), companies=[company("Z", 90, 9e9, 9.9)] * 9,
    )
    splits = ["calibration", "validation", "test", "holdout"] * 2  # made-up rows; the locked sets are never loaded
    return frame([("train", first), ("train", second), ("train", third), *[(s, other) for s in splits]])


@pytest.fixture(scope="module")
def nv():
    return NeutralValues.fit(train_frame())


def rec(films, revenue, score, wins, noms):
    return {"name": None, "films": films, "revenue_usd": revenue, "score": score, "wins": wins, "nominations": noms}


def test_fit_uses_train_rows_only(nv):
    assert nv.director == rec(3, 30.0, 6.0, 2, 3)  # score: None ignored, median of 5.0 and 7.0
    assert nv.writer == rec(2, 20.0, 6.0, 1, 2)
    assert nv.actor == rec(3, 20.0, 6.0, 1, 2)  # the 0-film actor is not "known"; C1's revenue is None
    assert nv.producer == rec(4, 40.0, 6.4, 3, 7)
    assert nv.composer == rec(6, 60.0, 6.6, 4, 8)
    assert nv.distributor == {"name": None, "films": 4, "revenue_usd": 300.0, "score": 6.5}
    assert nv.company == {"name": None, "films": 3, "revenue_usd": 30.0, "score": 6.0}
    assert (nv.genre, nv.theme) == ("Drama", "heist")  # heist and revenue tie at 2: alphabetical
    assert (nv.certification, nv.language, nv.country, nv.release_type) == ("PG", "en", "FR", "wide")  # FR/US tie
    assert (nv.runtime, nv.competition, nv.director_age, nv.lead_age) == (100, 2, 50, 32)


def test_fit_with_no_known_data():
    empty = NeutralValues.fit(frame([("train", film()), ("validation", film(director=person("X"), runtime=90))]))
    assert empty.director == empty.actor == rec(0, None, None, 0, 0)
    assert empty.company == {"name": None, "films": 0, "revenue_usd": None, "score": None}
    assert (empty.genre, empty.theme, empty.language, empty.runtime, empty.lead_age) == (None,) * 5
    out = neutralize(film(genres=["War"], themes=["zombies"], countries=["DE"]), "genres_themes", empty)
    assert (out.genres, out.themes) == ([], [])
    assert neutralize(film(countries=["DE"]), "language_countries", empty).countries == []
    assert NeutralValues.from_json(empty.to_json()) == empty


def test_neutral_json_roundtrip(nv):
    assert NeutralValues.from_json(nv.to_json()) == nv


def test_groups_cover_every_field_once():
    listed = [name for names in GROUPS.values() for name in names]
    assert len(listed) == len(set(listed))
    assert set(listed) | {"release_year", "release_month"} == {f.name for f in fields(ResolvedFilm)}
    assert set(GROUP_HIDE) == set(GROUPS)
    assert all(hide <= set(HIDEABLE) for hide in GROUP_HIDE.values())


def test_group_hide_matches_render():
    # By hand from render.HIDEABLE: a set only where hiding those names removes every field of the group
    # (director, cast, competition, genres, certification, runtime and language can never be hidden).
    assert GROUP_HIDE == {
        "director": set(), "cast": set(), "writers": {"writers"},
        "production": {"producers", "composer", "companies"}, "distributor": {"distributor"}, "budget": {"budget"},
        "release_timing": set(), "genres_themes": set(), "source_franchise": {"source_material", "franchise"},
        "rating_runtime": set(), "language_countries": set(), "text": {"synopsis", "tagline"},
        "source_strength": {"source_strength"},
    }


def expected_changes(r, nv):
    return {
        "director": {"director": nv.director, "director_age": 50},
        "cast": {"cast": [nv.actor] * max(len(r.cast), 5), "lead_age": 32, "collaborations": 0},
        "writers": {"writers": []},
        "production": {"producers": [], "composer": None, "companies": []},
        "distributor": {"distributor": None},
        "budget": {"budget": None},
        "release_timing": {"release_day": None, "release_type": "wide", "competition": 2},
        "genres_themes": {"genres": ["Drama"], "themes": ["heist"]},
        "source_franchise": {"source_material": "original", "franchise": None, "installment": None},
        "rating_runtime": {"certification": "PG", "runtime": 100},
        "language_countries": {"language": "en", "countries": ["FR"]},
        "text": {"synopsis": None, "tagline": None},
        "source_strength": {"source_strength": None},
    }


@pytest.mark.parametrize("group", GROUPS)
def test_each_group_changes_only_its_fields(group, golden_film, nv):
    # Toy Story 4 already holds the neutral value in these six fields, so give each one something to lose.
    r = replace(
        golden_film, runtime=142, release_type="limited", language="ja", source_material="novel", collaborations=2,
        source_strength=88,
    )
    before = r.to_json()
    out = neutralize(r, group, nv)
    assert asdict(out) == {**asdict(r), **expected_changes(r, nv)[group]}
    assert [f for f in GROUPS[group] if getattr(out, f) == getattr(r, f)] == []  # every field had to change
    assert r.to_json() == before  # the input is not mutated


def test_neutralize_idempotent(golden_film, nv):
    for group in GROUPS:
        once = neutralize(golden_film, group, nv)
        assert neutralize(once, group, nv) == once, group


def test_neutralize_does_not_share_records(golden_film, nv):
    out = neutralize(neutralize(golden_film, "cast", nv), "director", nv)
    out.cast[0]["films"] = out.director["films"] = 999
    assert out.cast[1]["films"] == nv.actor["films"] == 3
    assert nv.director["films"] == 3


def test_neutralize_missing_people(nv):
    nobody = film(director=None, cast=[], director_age=44, lead_age=27, collaborations=2)
    assert neutralize(nobody, "director", nv) == nobody  # no director: no effect, not a typical one
    assert neutralize(nobody, "cast", nv) == nobody
    # each group looks at its own people only: one of the two missing leaves the other one to be neutralized
    no_director, no_cast = film(director=None, cast=[person("X")]), film(director=person("D"), cast=[])
    assert neutralize(no_director, "director", nv) == no_director
    assert neutralize(no_director, "cast", nv).cast == [nv.actor] * 5
    assert neutralize(no_cast, "cast", nv) == no_cast
    assert neutralize(no_cast, "director", nv).director == nv.director
    r = film(director=person("D"), cast=[person("X"), person("Y"), person("Z")])
    line = "Director: Unnamed [3 films · $30 · 6.0 · 2 wins, 3 noms] · age 50"
    assert line in render(neutralize(r, "director", nv)).splitlines()
    assert neutralize(r, "cast", nv).cast == [nv.actor] * 5
    assert neutralize(film(cast=[person("X")]), "cast", nv).cast == [nv.actor] * 5
    assert neutralize(film(cast=[person("X")] * 8), "cast", nv).cast == [nv.actor] * 8


def test_absent_source_stays_absent(nv):
    r = film(source_material=None, franchise=None, installment=None)
    assert neutralize(r, "source_franchise", nv) == r
    # only the source stays absent: a sequel with no known source still loses its franchise
    out = neutralize(film(source_material=None, franchise="X", installment=3), "source_franchise", nv)
    assert (out.source_material, out.franchise, out.installment) == (None, None, None)


def test_absent_countries_stay_absent(nv):
    out = neutralize(film(language="de", countries=[]), "language_countries", nv)
    assert (out.language, out.countries) == ("en", [])
    assert neutralize(film(countries=["DE", "US"]), "language_countries", nv).countries == ["FR"]


def test_unknown_group_raises(nv):
    with pytest.raises(ValueError, match="nonsense"):
        neutralize(film(), "nonsense", nv)


def test_active_groups_for_final():
    assert active_groups(load_train_config(FINAL)) == [
        "director", "cast", "writers", "production", "distributor", "budget", "release_timing", "genres_themes",
        "source_franchise", "rating_runtime", "language_countries",
    ]


@pytest.mark.parametrize("dropped, gone", [
    ((), []),
    (("synopsis",), []),  # a group goes only when all of its render groups are dropped
    (("producers", "composer"), []),
    (("producers", "composer", "companies"), ["production"]),
    (("source_material",), ["source_strength"]),  # dropping the source hides its strength too
    (("source_material", "franchise"), ["source_franchise", "source_strength"]),
    (("franchise",), []),
    # with everything hideable dropped, the groups render cannot fully hide still stay
    (HIDEABLE, ["writers", "production", "distributor", "budget", "source_franchise", "text", "source_strength"]),
])
def test_active_groups_drops(dropped, gone):
    cfg = TrainConfig(run_name="t", base_model="m", drop_groups=dropped)
    assert active_groups(cfg) == [g for g in GROUPS if g not in gone]


def test_neutral_render_has_no_real_names(golden_film, nv):
    r = golden_film
    people = [r.director, *r.writers, *r.cast, *r.producers, r.composer, r.distributor, *r.companies]
    names = [p["name"] for p in people if p and p["name"]] + [r.franchise]
    original = render(r, anonymize=False)
    assert len(names) > 5 and all(n and n in original for n in names)
    for group in GROUPS:
        r = neutralize(r, group, nv)
    text = render(r, anonymize=False)
    assert [n for n in names if n in text] == []
    assert "Director: Unnamed [3 films" in text
