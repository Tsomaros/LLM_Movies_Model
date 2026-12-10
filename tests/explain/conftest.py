import sqlite3
from datetime import date
from pathlib import Path

import pytest

from llm_movies.config import DataConfig
from llm_movies.data.build_db import build_db
from llm_movies.features.computed import Context
from llm_movies.prompt.resolve import film_row, film_to_form, form_as_of, resolve

MINI = Path(__file__).parent.parent / "fixtures" / "mini"


@pytest.fixture(scope="session")
def golden_film(tmp_path_factory):
    """Toy Story 4 (301528): a later franchise entry with people, companies and a distributor."""
    out = tmp_path_factory.mktemp("explain_mini") / "mini.db"
    build_db(MINI / "tmdb", MINI / "wd_films", MINI / "wd_people", out, date(2026, 11, 4))
    con = sqlite3.connect(out)
    form = film_to_form(film_row(con, 301528))
    film = resolve(form, form_as_of(form), Context.from_db(con, DataConfig()))
    con.close()
    return film
