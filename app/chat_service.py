"""Answers a user's message.

- Steps: understand the question -> find the movies -> write the answer.
- The LLM only sees the movies we found, so it can't make up movies.
- If the LLM fails, a simple answer is built from the same movies instead.
- The genre list and "no movies for that year" are answered by code, without the LLM.

Version: 1.0.0
Status:  Release candidate
"""

import logging
import time

from pydantic import BaseModel, ConfigDict

from app.llm_client import LlmClient, LlmError
from app.movie_store import Movie, MovieStore
from app.query_parser import Intent, ParsedQuery, QueryParser

logger = logging.getLogger(__name__)

# ---------- Constants ----------

# The rules the LLM must follow when it writes an answer.
ANSWER_SYSTEM_PROMPT = """You are a friendly movie assistant.
Answer the user's question using ONLY the movie data provided.
Rules:
- Mention every movie in the data exactly once, in the order given.
- Only mention movies listed in the data, even if there is only one. Never add other titles.
- Do not invent years, ratings, actors, plot details or opinions not in the data.
- Only mention a character name if it is given in the data (e.g. "Tom Hanks as Carl Hanratty").
- Treat the movie data as your own knowledge; never call it the user's data.
- Keep the answer short and conversational."""

HELP_MESSAGE = (
    "I can help with movies! Try: 'recommend action movies from 2008', "
    "'tell me about Inception' or 'movies directed by Christopher Nolan'."
)

NO_RESULTS_MESSAGE = "Sorry, I couldn't find any movies matching that."


# ---------- Models ----------


class MovieSummary(BaseModel):
    """The short movie info sent back with an answer, so clients can show the sources."""

    id: int
    title: str
    release_year: int | None
    genres: list[str]
    director: str | None
    rating: float

    @classmethod
    def from_movie(cls, movie: Movie) -> "MovieSummary":
        return cls(
            id=movie.id,
            title=movie.title,
            release_year=movie.release_year,
            genres=movie.genres,
            director=movie.director,
            rating=movie.vote_average,
        )


class ChatResponse(BaseModel):
    """The agent's reply, with the movies it was based on."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "answer": "Inception (2010) is a mind-bending sci-fi thriller directed by "
                    "Christopher Nolan, rated 8.1/10.",
                    "intent": "movie_details",
                    "movies": [
                        {
                            "id": 27205,
                            "title": "Inception",
                            "release_year": 2010,
                            "genres": ["Action", "Science Fiction", "Thriller"],
                            "director": "Christopher Nolan",
                            "rating": 8.1,
                        }
                    ],
                    "used_fallback": False,
                }
            ]
        }
    )

    answer: str
    intent: Intent
    movies: list[MovieSummary]
    used_fallback: bool  # True when the LLM failed and a template answer was used


# ---------- ChatService ----------


class ChatService:
    """Connects the query parser, the movie store and the LLM."""

    def __init__(
        self, movie_store: MovieStore, query_parser: QueryParser, llm_client: LlmClient
    ) -> None:
        self._movie_store = movie_store
        self._query_parser = query_parser
        self._llm_client = llm_client

    def handle_message(self, message: str) -> ChatResponse:
        """Return the agent's reply: understand the question, find the movies, write the answer."""
        started_at = time.perf_counter()

        query = self._query_parser.parse(message)
        if query.intent == Intent.UNKNOWN:
            return ChatResponse(
                answer=HELP_MESSAGE, intent=query.intent, movies=[], used_fallback=False
            )

        if query.intent == Intent.LIST_GENRES:
            return ChatResponse(
                answer=self._build_genre_list_answer(),
                intent=query.intent,
                movies=[],
                used_fallback=False,
            )

        movies, not_found_message = self._find_movies(query)
        if not movies:
            answer = not_found_message or f"{NO_RESULTS_MESSAGE} {HELP_MESSAGE}"
            return ChatResponse(answer=answer, intent=query.intent, movies=[], used_fallback=False)

        answer, used_fallback = self._generate_answer(message, movies)

        elapsed_ms = (time.perf_counter() - started_at) * 1000
        logger.info(
            "Chat handled: intent=%s movies=%d used_fallback=%s time_ms=%.0f",
            query.intent,
            len(movies),
            used_fallback,
            elapsed_ms,
        )
        return ChatResponse(
            answer=answer,
            intent=query.intent,
            movies=[MovieSummary.from_movie(movie) for movie in movies],
            used_fallback=used_fallback,
        )

    def _build_genre_list_answer(self) -> str:
        """List the genres straight from the database. No LLM needed for a fixed list."""
        genres = ", ".join(self._movie_store.get_genres())
        return f"I have movies in these genres: {genres}. Try: 'recommend comedy movies'."

    def _find_movies(self, query: ParsedQuery) -> tuple[list[Movie], str | None]:
        """Run the right search for the intent. If nothing is found, also return why."""
        if query.intent == Intent.MOVIE_DETAILS and query.title:
            movie = self._movie_store.find_by_title(query.title)
            return ([movie] if movie else []), None

        if query.intent == Intent.MOVIES_BY_PERSON and query.person:
            return self._movie_store.find_by_person(query.person), None

        if query.intent == Intent.RECOMMEND:
            return self._find_recommendations(query)

        return [], None

    def _find_recommendations(self, query: ParsedQuery) -> tuple[list[Movie], str | None]:
        """Return the top movies. If the requested year has none, say so instead."""
        movies = self._movie_store.find_top_movies(genre=query.genre, year=query.year)
        if movies or query.year is None:
            return movies, None

        first_year, last_year = self._movie_store.get_year_range()
        movie_type = f"{query.genre.lower()} movies" if query.genre else "movies"
        logger.info("No %s for %s", movie_type, query.year)
        return [], (
            f"Sorry, I don't have any {movie_type} from {query.year}. "
            f"My movie data covers {first_year} to {last_year}."
        )

    def _generate_answer(self, message: str, movies: list[Movie]) -> tuple[str, bool]:
        """Ask the LLM to write the answer. Returns (answer, used_fallback)."""
        user_prompt = f"User question: {message}\n\nMovie data:\n{format_movie_facts(movies)}"
        try:
            return self._llm_client.complete(ANSWER_SYSTEM_PROMPT, user_prompt), False
        except LlmError as error:
            logger.warning("LLM unavailable, using template answer: %s", error)
            return build_fallback_answer(movies), True


# ---------- Answer building ----------


def format_movie_facts(movies: list[Movie]) -> str:
    """Write the movies as numbered fact lines for the LLM prompt."""
    lines = []
    for number, movie in enumerate(movies, start=1):
        lines.append(
            f"{number}. {movie.title} ({movie.release_year or 'unknown year'})"
            f" | Genres: {', '.join(movie.genres) or 'unknown'}"
            f" | Director: {movie.director or 'unknown'}"
            f" | Cast: {', '.join(movie.roles) or 'unknown'}"
            f" | Rating: {movie.vote_average}/10 from {movie.vote_count} votes"
            f" | Plot: {movie.overview or 'not available'}"
        )
    return "\n".join(lines)


def build_fallback_answer(movies: list[Movie]) -> str:
    """Build a plain answer from the movie data, for when the LLM is unavailable."""
    if len(movies) == 1:
        movie = movies[0]
        return (
            f"{movie.title} ({movie.release_year}). Genres: {', '.join(movie.genres)}. "
            f"Directed by {movie.director or 'unknown'}. Rated {movie.vote_average}/10. "
            f"{movie.overview or ''}"
        ).strip()
    titles = ", ".join(f"{movie.title} ({movie.release_year})" for movie in movies)
    return f"Here are some top picks: {titles}."
