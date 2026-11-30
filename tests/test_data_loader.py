"""Tests for data_loader.py.

- Cleaning: dates, numbers, broken JSON, directors and cast with character names.
- Rating: the weighted rating trusts many votes more than a few.
- Loading: valid movies are saved, bad rows skipped, and reloading is safe.

Version: 1.0.0
Status:  Release candidate
"""

import json
import sqlite3
from pathlib import Path

import pytest

from app.data_loader import (
    calculate_weighted_rating,
    clean_movie,
    get_director,
    get_top_cast,
    get_year,
    load_data,
    parse_json_list,
    to_int,
)

# ---------- Cleaning ----------


def test_get_year_reads_the_year_from_a_date() -> None:
    assert get_year("2010-07-14") == 2010
    assert get_year("") is None


def test_to_int_handles_decimals_and_blanks() -> None:
    assert to_int("148.0") == 148
    assert to_int("") is None


def test_parse_json_list_returns_empty_list_for_bad_json() -> None:
    assert parse_json_list("not json") == []


def test_get_director_finds_the_director_in_the_crew() -> None:
    crew = json.dumps([{"name": "Emma", "job": "Producer"}, {"name": "Nolan", "job": "Director"}])
    assert get_director(crew) == "Nolan"


def test_get_director_keeps_all_co_directors() -> None:
    crew = json.dumps([{"name": "Lilly", "job": "Director"}, {"name": "Lana", "job": "Director"}])
    assert get_director(crew) == "Lilly, Lana"
    assert get_director("[]") is None


def test_get_top_cast_keeps_credit_order_and_limit() -> None:
    cast = json.dumps(
        [
            {"name": "Third", "order": 2},
            {"name": "First", "order": 0},
            {"name": "Second", "order": 1},
        ]
    )
    assert [name for name, _ in get_top_cast(cast, limit=2)] == ["First", "Second"]


def test_get_top_cast_keeps_character_names() -> None:
    cast = json.dumps([{"name": "Tom Hanks", "character": "Carl Hanratty", "order": 0}])
    assert get_top_cast(cast) == [("Tom Hanks", "Carl Hanratty")]


def test_clean_movie_skips_a_row_without_an_id() -> None:
    assert clean_movie({"id": "", "title": "No id"}, {}) is None


# ---------- Rating ----------


def test_weighted_rating_trusts_many_votes_more_than_few() -> None:
    dark_knight = calculate_weighted_rating(8.2, 12002, average_of_all=6.17)
    tiny_movie = calculate_weighted_rating(10.0, 2, average_of_all=6.17)
    assert dark_knight == pytest.approx(8.119, abs=0.001)
    assert tiny_movie == pytest.approx(6.185, abs=0.001)
    assert dark_knight > tiny_movie


# ---------- Loading ----------


def test_load_data_saves_valid_movies_and_skips_bad_rows(database_path: Path) -> None:
    connection = sqlite3.connect(database_path)
    assert connection.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 5
    assert connection.execute("SELECT COUNT(*) FROM ratings").fetchone()[0] == 5


def test_load_data_can_run_twice_without_duplicates(database_path: Path, tmp_path: Path) -> None:
    load_data(tmp_path / "movies.csv", tmp_path / "credits.csv", database_path)
    connection = sqlite3.connect(database_path)
    assert connection.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 5


def test_load_data_gives_a_clear_error_when_a_file_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing.csv", tmp_path / "missing.csv", tmp_path / "movies.db")
