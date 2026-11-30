"""Finds movies in the SQLite database.

- Every SQL query in the app lives in this file.
- Searches by title, person, genre and year, best rated first.
- User input is always passed as a parameter, never joined into the SQL.

Version: 1.0.0
Status:  Release candidate
"""

import sqlite3
from pathlib import Path

from pydantic import BaseModel

# ---------- Constants ----------

# How many movies a search returns.
RESULT_LIMIT = 5

# One movie with its rating, genres, cast and roles.
# Lists are joined into "|"-separated text, so each search is a single query.
MOVIE_QUERY = """
    SELECT
        m.id, m.title, m.release_year, m.overview, m.runtime_minutes, m.director,
        r.vote_average, r.vote_count, r.weighted_rating,
        (SELECT GROUP_CONCAT(g.name, '|')
           FROM movie_genres mg JOIN genres g ON g.id = mg.genre_id
          WHERE mg.movie_id = m.id) AS genre_names,
        (SELECT GROUP_CONCAT(actor_name, '|')
           FROM (SELECT actor_name FROM movie_cast
                  WHERE movie_id = m.id ORDER BY cast_order)) AS actor_names,
        (SELECT GROUP_CONCAT(role, '|')
           FROM (SELECT actor_name || COALESCE(' as ' || character_name, '') AS role
                   FROM movie_cast WHERE movie_id = m.id ORDER BY cast_order)) AS role_names
    FROM movies m
    JOIN ratings r ON r.movie_id = m.id
"""


# ---------- Models ----------


class Movie(BaseModel):
    """A movie with its details, genres, cast and ratings."""

    id: int
    title: str
    release_year: int | None
    overview: str | None
    runtime_minutes: int | None
    director: str | None
    genres: list[str]
    cast: list[str]
    roles: list[str]  # e.g. "Tom Hanks as Carl Hanratty"
    vote_average: float
    vote_count: int
    weighted_rating: float


# ---------- Connection ----------


def open_database(database_path: Path) -> sqlite3.Connection:
    """Open the database, with rows readable by column name."""
    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found at {database_path}. Run 'python -m app.data_loader' first."
        )
    # FastAPI may handle requests on different threads, so allow that.
    connection = sqlite3.connect(database_path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


# ---------- MovieStore ----------


class MovieStore:
    """Searches movies by title, person, genre and year."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def find_by_title(self, title: str) -> Movie | None:
        """Return the best match for a title: exact match first, then partial."""
        exact_matches = self._fetch_movies(
            f"{MOVIE_QUERY} WHERE m.title = ? COLLATE NOCASE "
            "ORDER BY r.weighted_rating DESC LIMIT 1",
            (title.strip(),),
        )
        if exact_matches:
            return exact_matches[0]

        partial_matches = self._fetch_movies(
            f"{MOVIE_QUERY} WHERE m.title LIKE ? ESCAPE '\\' "
            "ORDER BY r.weighted_rating DESC LIMIT 1",
            (_contains_pattern(title),),
        )
        return partial_matches[0] if partial_matches else None

    def find_top_movies(self, genre: str | None = None, year: int | None = None) -> list[Movie]:
        """Return the best-rated movies, optionally by genre and release year."""
        # A filter is skipped when its value is NULL, so one query covers every case.
        return self._fetch_movies(
            f"""{MOVIE_QUERY}
            WHERE (:genre IS NULL OR m.id IN (
                      SELECT mg.movie_id FROM movie_genres mg
                      JOIN genres g ON g.id = mg.genre_id
                      WHERE g.name = :genre COLLATE NOCASE))
              AND (:year IS NULL OR m.release_year = :year)
            ORDER BY r.weighted_rating DESC
            LIMIT :limit""",
            {"genre": genre, "year": year, "limit": RESULT_LIMIT},
        )

    def find_by_person(self, person_name: str) -> list[Movie]:
        """Return the best-rated movies the person directed or acted in."""
        return self._fetch_movies(
            f"""{MOVIE_QUERY}
            WHERE m.director LIKE :name ESCAPE '\\'
               OR m.id IN (SELECT movie_id FROM movie_cast
                           WHERE actor_name LIKE :name ESCAPE '\\')
            ORDER BY r.weighted_rating DESC
            LIMIT :limit""",
            {"name": _contains_pattern(person_name), "limit": RESULT_LIMIT},
        )

    def get_genres(self) -> list[str]:
        """Return all genre names in alphabetical order."""
        rows = self._connection.execute("SELECT name FROM genres ORDER BY name").fetchall()
        return [row["name"] for row in rows]

    def get_year_range(self) -> tuple[int | None, int | None]:
        """Return the first and last release year in the data."""
        row = self._connection.execute(
            "SELECT MIN(release_year), MAX(release_year) FROM movies"
        ).fetchone()
        return row[0], row[1]

    def _fetch_movies(self, sql: str, parameters: tuple | dict) -> list[Movie]:
        rows = self._connection.execute(sql, parameters).fetchall()
        return [_row_to_movie(row) for row in rows]


# ---------- Helpers ----------


def _row_to_movie(row: sqlite3.Row) -> Movie:
    """Turn a query row into a Movie, splitting the "|"-separated lists."""
    values = dict(row)
    genre_names = values.pop("genre_names")
    actor_names = values.pop("actor_names")
    role_names = values.pop("role_names")
    return Movie(
        **values,
        genres=genre_names.split("|") if genre_names else [],
        cast=actor_names.split("|") if actor_names else [],
        roles=role_names.split("|") if role_names else [],
    )


def _contains_pattern(text: str) -> str:
    """Build a "contains" pattern for LIKE, so % and _ in the input are treated as text."""
    escaped = text.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"
