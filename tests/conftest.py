"""Shared test setup, used by every test file.

- A small sample dataset, loaded into a temporary database with the real data loader.
- Fake LLMs, so the tests run in under a second without Ollama.

Version: 1.0.0
Status:  Release candidate
"""

import csv
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.data_loader import load_data
from app.llm_client import LlmError
from app.movie_store import MovieStore, open_database

# ---------- Sample data ----------


def _genres(*names_with_ids: tuple[int, str]) -> str:
    """Build genres JSON, as it appears in the TMDB CSV."""
    return json.dumps([{"id": genre_id, "name": name} for genre_id, name in names_with_ids])


def _cast(*actor_names: str) -> str:
    """Build cast JSON. 'Leonardo DiCaprio:Cobb' sets a character name."""
    actors = []
    for order, entry in enumerate(actor_names):
        name, _, character = entry.partition(":")
        actors.append({"name": name, "character": character, "order": order})
    return json.dumps(actors)


def _crew(director: str) -> str:
    """Build crew JSON with one producer and one director."""
    return json.dumps(
        [{"name": "A Producer", "job": "Producer"}, {"name": director, "job": "Director"}]
    )


ACTION, DRAMA, CRIME, SCIFI, COMEDY = (
    (28, "Action"),
    (18, "Drama"),
    (80, "Crime"),
    (878, "Science Fiction"),
    (35, "Comedy"),
)

# Five valid movies chosen to test ranking, years and genres, plus one broken row.
MOVIE_ROWS = [
    {
        "id": "27205",
        "title": "Inception",
        "release_date": "2010-07-14",
        "runtime": "148.0",
        "overview": "A thief steals secrets through dreams.",
        "genres": _genres(ACTION, SCIFI),
        "vote_average": "8.1",
        "vote_count": "13752",
    },
    {
        "id": "155",
        "title": "The Dark Knight",
        "release_date": "2008-07-16",
        "runtime": "152",
        "overview": "Batman faces the Joker.",
        "genres": _genres(ACTION, CRIME, DRAMA),
        "vote_average": "8.2",
        "vote_count": "12002",
    },
    {
        "id": "1001",
        "title": "Average Comedy",
        "release_date": "2017-05-05",
        "runtime": "95",
        "overview": "An okay comedy.",
        "genres": _genres(COMEDY),
        "vote_average": "5.5",
        "vote_count": "800",
    },
    {
        "id": "1002",
        "title": "Forgettable Action",
        "release_date": "2017-09-09",
        "runtime": "101",
        "overview": "Lots of explosions.",
        "genres": _genres(ACTION),
        "vote_average": "5.0",
        "vote_count": "1500",
    },
    {
        "id": "999",
        "title": "Tiny Perfect Film",
        "release_date": "2015-01-01",
        "runtime": "90",
        "overview": "Only two people voted.",
        "genres": _genres(DRAMA),
        "vote_average": "10.0",
        "vote_count": "2",
    },
    {
        "id": "",
        "title": "Broken Row",
        "release_date": "",
        "runtime": "",
        "overview": "",
        "genres": "not json",
        "vote_average": "",
        "vote_count": "",
    },
]

CREDIT_ROWS = [
    {
        "movie_id": "27205",
        "cast": _cast("Leonardo DiCaprio:Cobb", "Tom Hardy:Eames"),
        "crew": _crew("Christopher Nolan"),
    },
    {
        "movie_id": "155",
        "cast": _cast("Christian Bale", "Heath Ledger"),
        "crew": _crew("Christopher Nolan"),
    },
    {"movie_id": "1001", "cast": _cast("Funny Person"), "crew": _crew("Comedy Director")},
    {"movie_id": "1002", "cast": _cast("Action Hero"), "crew": _crew("Action Director")},
    {"movie_id": "999", "cast": _cast("Unknown Actor"), "crew": _crew("New Director")},
]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write sample rows to a CSV file and return its path."""
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------- Fixtures ----------


@pytest.fixture
def database_path(tmp_path: Path) -> Path:
    """Build a small database from the sample rows, using the real loader."""
    path = tmp_path / "movies.db"
    load_data(
        _write_csv(tmp_path / "movies.csv", MOVIE_ROWS),
        _write_csv(tmp_path / "credits.csv", CREDIT_ROWS),
        path,
    )
    return path


@pytest.fixture
def movie_store(database_path: Path) -> Iterator[MovieStore]:
    """Give a test a MovieStore on the sample database, and close it afterwards."""
    connection = open_database(database_path)
    yield MovieStore(connection)
    connection.close()


# ---------- Fake LLMs ----------


class FakeLlm:
    """Always gives the same reply, and remembers the last prompt it received."""

    def __init__(self, reply: str = "Here is a friendly answer.") -> None:
        self.reply = reply
        self.last_user_prompt = ""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.last_user_prompt = user_prompt
        return self.reply


class BrokenLlm:
    """Always fails, to test that the app still answers when the LLM is down."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        raise LlmError("Ollama is not running")
