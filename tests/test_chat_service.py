"""Tests for chat_service.py: the full flow, with fake LLMs instead of Ollama.

- LLM answers: the prompt holds the real facts, and a template is used if the LLM is down.
- Answers without the LLM: help message, no match, genre list and years with no movies.

Version: 1.0.0
Status:  Release candidate
"""

from app.chat_service import ChatService
from app.movie_store import MovieStore
from app.query_parser import Intent, QueryParser
from tests.conftest import BrokenLlm, FakeLlm


def _make_service(movie_store: MovieStore, llm) -> ChatService:
    """Build a chat service on the sample database with the given fake LLM."""
    return ChatService(movie_store, QueryParser(movie_store.get_genres()), llm)


# ---------- LLM answers ----------


def test_llm_answer_is_built_from_database_facts(movie_store: MovieStore) -> None:
    llm = FakeLlm("Inception is a mind-bending film!")
    response = _make_service(movie_store, llm).handle_message("tell me about inception")

    assert response.answer == "Inception is a mind-bending film!"
    assert response.intent == Intent.MOVIE_DETAILS
    assert response.movies[0].title == "Inception"
    assert response.used_fallback is False
    # The prompt must contain the real facts, so the LLM does not invent them.
    assert "Christopher Nolan" in llm.last_user_prompt
    assert "2010" in llm.last_user_prompt
    assert "Leonardo DiCaprio as Cobb" in llm.last_user_prompt  # roles come from the data


def test_template_answer_is_used_when_llm_is_down(movie_store: MovieStore) -> None:
    response = _make_service(movie_store, BrokenLlm()).handle_message("tell me about inception")

    assert response.used_fallback is True
    assert "Inception (2010)" in response.answer
    assert "Christopher Nolan" in response.answer


# ---------- Answers without the LLM ----------


def test_unknown_question_gets_a_help_message(movie_store: MovieStore) -> None:
    response = _make_service(movie_store, FakeLlm()).handle_message("what's the weather?")
    assert response.intent == Intent.UNKNOWN
    assert response.movies == []
    assert "I can help with movies" in response.answer


def test_no_matching_movie_gets_a_polite_answer(movie_store: MovieStore) -> None:
    response = _make_service(movie_store, FakeLlm()).handle_message("tell me about Zzyzx Road")
    assert response.movies == []
    assert response.answer.startswith("Sorry")


def test_genre_list_comes_from_the_database_without_the_llm(movie_store: MovieStore) -> None:
    """The genre list is read from the database, so the LLM is not called."""
    llm = FakeLlm()
    response = _make_service(movie_store, llm).handle_message("what genres do you have?")
    assert response.intent == Intent.LIST_GENRES
    assert "Comedy" in response.answer
    assert llm.last_user_prompt == ""


def test_year_with_no_movies_says_so_without_calling_the_llm(movie_store: MovieStore) -> None:
    """No movies for the year (2020 or 1850): clear message, no movies, no LLM call."""
    llm = FakeLlm()
    service = _make_service(movie_store, llm)
    for year in (2020, 1850):
        response = service.handle_message(f"recommend action movies from {year}")
        assert response.movies == []
        assert response.answer == (
            f"Sorry, I don't have any action movies from {year}. My movie data covers 2008 to 2017."
        )
    assert llm.last_user_prompt == ""
