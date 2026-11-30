"""Loads the TMDB 5000 movie data into SQLite.

- Reads the movies and credits CSV files, and cleans each row.
- Keeps all directors, and the top 5 actors with their character names.
- Gives each movie a fair rating, so a film with very few votes can't rank too high.
- Rebuilds the tables and saves everything in one transaction.

Run with:
    python -m app.data_loader

Version: 1.0.0
Status:  Release candidate
"""

import csv
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings, setup_logging

logger = logging.getLogger(__name__)

# ---------- Constants ----------

TOP_CAST_LIMIT = 5
MIN_VOTES_FOR_TRUST = 500

# Credits cells hold the full cast and crew as JSON, which is bigger than the default CSV limit.
CSV_FIELD_SIZE_LIMIT = 10_000_000

# Tables are dropped and recreated on every run, so loading can be repeated safely.
SCHEMA_SQL = """
DROP TABLE IF EXISTS ratings;
DROP TABLE IF EXISTS movie_cast;
DROP TABLE IF EXISTS movie_genres;
DROP TABLE IF EXISTS genres;
DROP TABLE IF EXISTS movies;

CREATE TABLE movies (
    id              INTEGER PRIMARY KEY,
    title           TEXT NOT NULL,
    release_year    INTEGER,
    overview        TEXT,
    runtime_minutes INTEGER,
    director        TEXT
);

CREATE TABLE genres (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE movie_genres (
    movie_id INTEGER NOT NULL REFERENCES movies (id),
    genre_id INTEGER NOT NULL REFERENCES genres (id),
    PRIMARY KEY (movie_id, genre_id)
);

CREATE TABLE movie_cast (
    movie_id       INTEGER NOT NULL REFERENCES movies (id),
    actor_name     TEXT NOT NULL,
    character_name TEXT,
    cast_order     INTEGER NOT NULL,
    PRIMARY KEY (movie_id, cast_order)
);

CREATE TABLE ratings (
    movie_id        INTEGER PRIMARY KEY REFERENCES movies (id),
    vote_average    REAL NOT NULL,
    vote_count      INTEGER NOT NULL,
    weighted_rating REAL NOT NULL
);

CREATE INDEX idx_movies_title    ON movies (title COLLATE NOCASE);
CREATE INDEX idx_movies_year     ON movies (release_year);
CREATE INDEX idx_cast_actor      ON movie_cast (actor_name COLLATE NOCASE);
CREATE INDEX idx_ratings_ranking ON ratings (weighted_rating DESC);
"""


# ---------- Models ----------


@dataclass(frozen=True)
class CleanMovie:
    """One cleaned movie, ready to be saved."""

    id: int
    title: str
    release_year: int | None
    overview: str | None
    runtime_minutes: int | None
    director: str | None
    genres: list[tuple[int, str]]
    cast: list[tuple[str, str | None]]  # (actor name, character name)
    vote_average: float
    vote_count: int


# ---------- Reading ----------


def read_csv(csv_path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of rows."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    logger.info("Read %d rows from %s", len(rows), csv_path.name)
    return rows


# ---------- Cleaning ----------


def parse_json_list(raw_text: str) -> list[dict[str, Any]]:
    """Read a JSON list from a CSV cell. Empty or broken JSON gives an empty list."""
    try:
        value = json.loads(raw_text) if raw_text else []
    except json.JSONDecodeError:
        logger.warning("Invalid JSON skipped: %.40s", raw_text)
        return []
    return value if isinstance(value, list) else []


def to_int(raw_text: str) -> int | None:
    """Turn '148' or '148.0' into 148. Empty or invalid text gives None."""
    try:
        return int(float(raw_text))
    except (TypeError, ValueError):
        return None


def get_year(release_date: str) -> int | None:
    """Take the year from a date such as '2010-07-14'."""
    year_text = release_date.strip()[:4]
    return int(year_text) if year_text.isdigit() and len(year_text) == 4 else None


def get_director(raw_crew: str) -> str | None:
    """Return all directors, comma-separated (some movies have two, e.g. The Matrix)."""
    directors = [
        person["name"]
        for person in parse_json_list(raw_crew)
        if person.get("job") == "Director" and person.get("name")
    ]
    return ", ".join(directors) or None


def get_top_cast(raw_cast: str, limit: int = TOP_CAST_LIMIT) -> list[tuple[str, str | None]]:
    """Return the top-billed actors as (name, character), in billing order."""
    actors = sorted(parse_json_list(raw_cast), key=lambda actor: actor.get("order", 0))
    return [
        # "|" separates values when they are read back, so it can't appear inside a name.
        (actor["name"], (actor.get("character") or "").replace("|", "/").strip() or None)
        for actor in actors[:limit]
        if actor.get("name")
    ]


def clean_movie(movie_row: dict[str, str], credits_row: dict[str, str]) -> CleanMovie | None:
    """Combine a movie row with its credits. Rows without an ID or title are skipped (None)."""
    movie_id = to_int(movie_row.get("id", ""))
    title = movie_row.get("title", "").strip()
    if movie_id is None or not title:
        return None

    genres = parse_json_list(movie_row.get("genres", ""))

    return CleanMovie(
        id=movie_id,
        title=title,
        release_year=get_year(movie_row.get("release_date", "")),
        overview=movie_row.get("overview", "").strip() or None,
        runtime_minutes=to_int(movie_row.get("runtime", "")),
        director=get_director(credits_row.get("crew", "")),
        genres=[(genre["id"], genre["name"]) for genre in genres],
        cast=get_top_cast(credits_row.get("cast", "")),
        vote_average=float(movie_row.get("vote_average") or 0),
        vote_count=to_int(movie_row.get("vote_count", "")) or 0,
    )


# ---------- Rating ----------


def calculate_weighted_rating(
    vote_average: float,
    vote_count: int,
    average_of_all: float,
    min_votes: int = MIN_VOTES_FOR_TRUST,
) -> float:
    """IMDb weighted rating: pulls movies with few votes towards the overall average.

    So a film with 2 votes of 10/10 can't outrank one with 12,000 votes of 8.2/10.
    """
    trust = vote_count / (vote_count + min_votes)
    return round(trust * vote_average + (1 - trust) * average_of_all, 3)


# ---------- Saving ----------


def save_movies(connection: sqlite3.Connection, movies: list[CleanMovie]) -> None:
    """Rebuild the tables and save all movies in one transaction."""
    connection.executescript(SCHEMA_SQL)

    rated_movies = [movie for movie in movies if movie.vote_count > 0]
    average_of_all = sum(movie.vote_average for movie in rated_movies) / max(len(rated_movies), 1)

    # One transaction: if anything fails part-way, nothing is half-saved.
    with connection:
        for movie in movies:
            connection.execute(
                "INSERT INTO movies VALUES (?, ?, ?, ?, ?, ?)",
                (
                    movie.id,
                    movie.title,
                    movie.release_year,
                    movie.overview,
                    movie.runtime_minutes,
                    movie.director,
                ),
            )

            for genre_id, genre_name in movie.genres:
                connection.execute(
                    "INSERT OR IGNORE INTO genres VALUES (?, ?)", (genre_id, genre_name)
                )
                connection.execute(
                    "INSERT OR IGNORE INTO movie_genres VALUES (?, ?)", (movie.id, genre_id)
                )

            for position, (actor_name, character_name) in enumerate(movie.cast):
                connection.execute(
                    "INSERT INTO movie_cast (movie_id, actor_name, character_name, cast_order) "
                    "VALUES (?, ?, ?, ?)",
                    (movie.id, actor_name, character_name, position),
                )

            weighted_rating = calculate_weighted_rating(
                movie.vote_average, movie.vote_count, average_of_all
            )
            connection.execute(
                "INSERT INTO ratings VALUES (?, ?, ?, ?)",
                (movie.id, movie.vote_average, movie.vote_count, weighted_rating),
            )

    logger.info("Saved %d movies (average rating %.2f)", len(movies), average_of_all)


# ---------- Entry point ----------


def load_data(movies_csv: Path, credits_csv: Path, database_path: Path) -> int:
    """Read, clean and save the dataset. Returns how many movies were saved."""
    started_at = time.perf_counter()

    movie_rows = read_csv(movies_csv)
    credits_by_movie_id = {row["movie_id"]: row for row in read_csv(credits_csv)}

    movies: list[CleanMovie] = []
    for movie_row in movie_rows:
        credits_row = credits_by_movie_id.get(movie_row.get("id", ""), {})
        movie = clean_movie(movie_row, credits_row)
        if movie is None:
            logger.warning("Skipped row without id or title: %s", movie_row.get("title"))
            continue
        movies.append(movie)

    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    try:
        save_movies(connection, movies)
    finally:
        connection.close()

    elapsed_seconds = time.perf_counter() - started_at
    logger.info("Loaded %d movies in %.1fs into %s", len(movies), elapsed_seconds, database_path)
    return len(movies)


def main() -> None:
    """Run the loader with the paths from the settings."""
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        load_data(settings.movies_csv_path, settings.credits_csv_path, settings.database_path)
    except (FileNotFoundError, sqlite3.Error) as error:
        logger.error("Loading failed: %s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
