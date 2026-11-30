"""Tests for query_parser.py.

- Rules: recommendations, movie details, people and the genre list.
- Genre words: plurals, synonyms, typos and whole words only.
- LLM fallback: used when the rules can't tell; invalid or incomplete replies become unknown.

Version: 1.0.0
Status:  Release candidate
"""

import pytest

from app.query_parser import Intent, QueryParser
from tests.conftest import BrokenLlm, FakeLlm

GENRES = ["Action", "Comedy", "Drama", "Science Fiction", "War"]


@pytest.fixture
def parser() -> QueryParser:
    """A parser with rules only (no LLM)."""
    return QueryParser(GENRES)


# ---------- Recommend ----------


def test_recommend_with_genre_and_year(parser: QueryParser) -> None:
    query = parser.parse("recommend action movies from 2020")
    assert (query.intent, query.genre, query.year) == (Intent.RECOMMEND, "Action", 2020)


def test_recommend_understands_plurals_and_synonyms(parser: QueryParser) -> None:
    assert parser.parse("any good comedies?").genre == "Comedy"
    assert parser.parse("best sci-fi films").genre == "Science Fiction"


def test_genre_must_be_a_whole_word(parser: QueryParser) -> None:
    assert parser.parse("suggest a warm family film").genre is None


def test_what_is_the_best_is_a_recommendation_not_a_title(parser: QueryParser) -> None:
    assert parser.parse("what is the best drama movie?").intent == Intent.RECOMMEND


# ---------- Movie details ----------


def test_movie_details(parser: QueryParser) -> None:
    query = parser.parse("Tell me about Inception")
    assert (query.intent, query.title) == (Intent.MOVIE_DETAILS, "Inception")


def test_what_is_a_movie_about(parser: QueryParser) -> None:
    query = parser.parse("What is The Matrix about?")
    assert (query.intent, query.title) == (Intent.MOVIE_DETAILS, "The Matrix")


# ---------- People ----------


def test_movies_by_director_or_actor(parser: QueryParser) -> None:
    directed = parser.parse("movies directed by Christopher Nolan")
    starring = parser.parse("films starring Tom Hanks")
    assert (directed.intent, directed.person) == (Intent.MOVIES_BY_PERSON, "Christopher Nolan")
    assert starring.person == "Tom Hanks"


# ---------- Genre list ----------


def test_asking_for_the_genre_list(parser: QueryParser) -> None:
    """'What genres do you have' asks for the list, even with typos like 'genere' or 'genera'."""
    assert parser.parse("What genres do you have?").intent == Intent.LIST_GENRES
    assert parser.parse("what genere movies you have").intent == Intent.LIST_GENRES
    assert parser.parse("list of genera").intent == Intent.LIST_GENRES
    assert parser.parse("best comedy genre").intent == Intent.RECOMMEND


# ---------- Unknown and LLM fallback ----------


def test_off_topic_message_is_unknown_without_an_llm(parser: QueryParser) -> None:
    assert parser.parse("what's the weather like?").intent == Intent.UNKNOWN


def test_llm_backup_is_used_when_rules_cannot_tell() -> None:
    llm = FakeLlm('Sure! {"intent": "recommend", "genre": "Drama", "year": null}')
    query = QueryParser(GENRES, llm).parse("something emotional to cry to")
    assert (query.intent, query.genre) == (Intent.RECOMMEND, "Drama")


def test_bad_llm_reply_falls_back_to_unknown() -> None:
    assert QueryParser(GENRES, FakeLlm("no json here")).parse("hmm").intent == Intent.UNKNOWN
    assert QueryParser(GENRES, BrokenLlm()).parse("hmm").intent == Intent.UNKNOWN


def test_llm_person_intent_without_a_person_is_unknown() -> None:
    """An LLM reply that is missing the details it needs is not trusted."""
    llm = FakeLlm('{"intent": "movies_by_person", "person": null}')
    assert QueryParser(GENRES, llm).parse("hmm").intent == Intent.UNKNOWN
