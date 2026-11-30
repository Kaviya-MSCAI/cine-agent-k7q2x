"""Tests for movie_store.py, run against the small sample database.

- Title search: exact, case-insensitive, partial, and safe with wildcard input.
- Top movies: fair rating order, genre and year filters, empty results.
- Person search and the year range of the data.

Version: 1.0.0
Status:  Release candidate
"""

from app.movie_store import MovieStore

# ---------- Title search ----------


def test_find_by_title_returns_all_details(movie_store: MovieStore) -> None:
    movie = movie_store.find_by_title("Inception")
    assert movie is not None
    assert movie.title == "Inception"
    assert movie.release_year == 2010
    assert movie.director == "Christopher Nolan"
    assert sorted(movie.genres) == ["Action", "Science Fiction"]
    assert movie.cast == ["Leonardo DiCaprio", "Tom Hardy"]
    assert movie.roles == ["Leonardo DiCaprio as Cobb", "Tom Hardy as Eames"]


def test_find_by_title_returns_none_for_unknown_title(movie_store: MovieStore) -> None:
    assert movie_store.find_by_title("Zzyzx Road") is None


def test_find_by_title_ignores_capital_letters(movie_store: MovieStore) -> None:
    assert movie_store.find_by_title("inception").id == 27205


def test_find_by_title_falls_back_to_partial_match(movie_store: MovieStore) -> None:
    assert movie_store.find_by_title("dark knight").title == "The Dark Knight"


def test_find_by_title_treats_percent_sign_as_normal_text(movie_store: MovieStore) -> None:
    assert movie_store.find_by_title("%") is None


# ---------- Top movies ----------


def test_find_top_movies_uses_fair_rating_order(movie_store: MovieStore) -> None:
    titles = [movie.title for movie in movie_store.find_top_movies(genre="action")]
    assert titles == ["The Dark Knight", "Inception", "Forgettable Action"]


def test_find_top_movies_filters_by_genre_and_year(movie_store: MovieStore) -> None:
    movies = movie_store.find_top_movies(genre="Action", year=2017)
    assert [movie.title for movie in movies] == ["Forgettable Action"]


def test_find_top_movies_returns_empty_list_when_nothing_matches(
    movie_store: MovieStore,
) -> None:
    assert movie_store.find_top_movies(genre="Action", year=2020) == []


# ---------- Person search and year range ----------


def test_find_by_person_matches_director_and_actor(movie_store: MovieStore) -> None:
    assert [m.title for m in movie_store.find_by_person("nolan")] == [
        "The Dark Knight",
        "Inception",
    ]
    assert [m.title for m in movie_store.find_by_person("Heath Ledger")] == ["The Dark Knight"]


def test_get_year_range(movie_store: MovieStore) -> None:
    assert movie_store.get_year_range() == (2008, 2017)
