"""Works out what the user is asking for.

- Simple rules handle the common questions: fast, free and predictable.
- If the rules can't tell, the LLM is asked instead.
- The LLM's reply is checked before it's used; anything invalid becomes "unknown".

Version: 1.0.0
Status:  Release candidate
"""

import json
import logging
import re
from enum import StrEnum

from pydantic import BaseModel, ValidationError

from app.llm_client import LlmClient, LlmError

logger = logging.getLogger(__name__)

# ---------- Constants ----------

# Everyday words mapped to the genre names used in the data.
GENRE_SYNONYMS = {
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
    "funny": "Comedy",
    "scary": "Horror",
    "romantic": "Romance",
    "animated": "Animation",
    "cartoon": "Animation",
}

# Words that mean "give me some movies".
RECOMMEND_PHRASES = (
    "recommend",
    "suggest",
    "best",
    "top rated",
    "top-rated",
    "show me",
    "what to watch",
)

# Years 1800-2099, so out-of-range years (e.g. 1850) are recognised and answered clearly.
YEAR_PATTERN = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")

# "directed by Christopher Nolan", "movies with Tom Hanks"
PERSON_PATTERN = re.compile(
    r"(?:directed by|starring|movies with|films with|movies by|films by|acted by)\s+([a-z .'-]+)",
    re.IGNORECASE,
)

# "what genres do you have", "list genres" (also catches typos like "genere" and "genera").
GENRE_LIST_PATTERN = re.compile(
    r"\b(?:gen(?:re|ere|era|ra)s?|categories|kinds of movies)\b", re.IGNORECASE
)

TITLE_PATTERNS = (
    # "what is The Matrix about"
    re.compile(r"what(?: is|'s)\s+(?:the movie\s+)?(.+?)\s+about$", re.IGNORECASE),
    # "tell me about Inception", "who directed Titanic", "plot of Avatar"
    re.compile(
        r"(?:tell me about|info on|information about|plot of|who directed|who is in|"
        r"who stars in|details (?:of|about|for))\s+(?:the movie\s+)?(.+)",
        re.IGNORECASE,
    ),
)

# Used only when the rules can't tell what the user means.
LLM_PARSER_PROMPT = """You extract movie search details from a user message.
Reply with JSON only, using exactly these keys:
{"intent": "recommend" | "movie_details" | "movies_by_person" | "list_genres" | "unknown",
 "genre": string or null, "year": number or null, "title": string or null, "person": string or null}
Use "unknown" if the message is not about movies."""


# ---------- Models ----------


class Intent(StrEnum):
    """The kinds of question the agent understands."""

    RECOMMEND = "recommend"  # "recommend action movies from 2008"
    MOVIE_DETAILS = "movie_details"  # "tell me about Inception"
    MOVIES_BY_PERSON = "movies_by_person"  # "movies directed by Christopher Nolan"
    LIST_GENRES = "list_genres"  # "what genres do you have"
    UNKNOWN = "unknown"  # not a movie question, or not understood


class ParsedQuery(BaseModel):
    """What the user asked for: the intent plus any genre, year, title or person."""

    intent: Intent
    genre: str | None = None
    year: int | None = None
    title: str | None = None
    person: str | None = None


# ---------- QueryParser ----------


class QueryParser:
    """Understands a message with rules first, and the LLM as a backup."""

    def __init__(self, known_genres: list[str], llm_client: LlmClient | None = None) -> None:
        self._genres_by_keyword = {genre.lower(): genre for genre in known_genres}
        self._genres_by_keyword.update(GENRE_SYNONYMS)
        self._llm_client = llm_client

    def parse(self, message: str) -> ParsedQuery:
        """Return what the user is asking for."""
        query = self._parse_with_rules(message)
        if query.intent != Intent.UNKNOWN or self._llm_client is None:
            logger.info("Parsed by rules: %s", _describe(query))
            return query

        query = self._parse_with_llm(message)
        logger.info("Parsed by LLM: %s", _describe(query))
        return query

    def _parse_with_rules(self, message: str) -> ParsedQuery:
        """Check in order: person, genre list, movie title, recommendation."""
        text = message.strip().rstrip("?!.")
        genre = self._find_genre(text)
        year = _find_year(text)

        if person_match := PERSON_PATTERN.search(text):
            return ParsedQuery(intent=Intent.MOVIES_BY_PERSON, person=person_match.group(1).strip())

        # "What genres do you have?" asks for the list, not for movies of one genre.
        if GENRE_LIST_PATTERN.search(text) and not genre:
            return ParsedQuery(intent=Intent.LIST_GENRES)

        wants_recommendation = any(phrase in text.lower() for phrase in RECOMMEND_PHRASES)

        # "What is the best drama?" matches a title pattern but is a recommendation.
        title = _find_title(text)
        if title and not (wants_recommendation or genre or year):
            return ParsedQuery(intent=Intent.MOVIE_DETAILS, title=title)

        if genre or year or wants_recommendation:
            return ParsedQuery(intent=Intent.RECOMMEND, genre=genre, year=year)

        return ParsedQuery(intent=Intent.UNKNOWN)

    def _find_genre(self, text: str) -> str | None:
        lowered = text.lower()
        # Longest keywords first, so "science fiction" is matched before shorter words.
        for keyword in sorted(self._genres_by_keyword, key=len, reverse=True):
            if re.search(_whole_word_pattern(keyword), lowered):
                return self._genres_by_keyword[keyword]
        return None

    def _parse_with_llm(self, message: str) -> ParsedQuery:
        """Ask the LLM, and only trust a reply that is valid and complete."""
        try:
            reply = self._llm_client.complete(LLM_PARSER_PROMPT, message)
            query = ParsedQuery.model_validate(json.loads(_extract_json(reply)))
        except (LlmError, ValueError, ValidationError) as error:
            logger.warning("LLM parsing failed, treating message as unknown: %s", error)
            return ParsedQuery(intent=Intent.UNKNOWN)

        if not _has_required_details(query):
            logger.warning(
                "LLM intent %s is missing its details, treating as unknown", query.intent
            )
            return ParsedQuery(intent=Intent.UNKNOWN)
        return query


# ---------- Helpers ----------


def _find_year(text: str) -> int | None:
    match = YEAR_PATTERN.search(text)
    return int(match.group(1)) if match else None


def _find_title(text: str) -> str | None:
    for pattern in TITLE_PATTERNS:
        if match := pattern.search(text):
            return match.group(1).strip()
    return None


def _has_required_details(query: ParsedQuery) -> bool:
    """A person search needs a person, and a details search needs a title."""
    if query.intent == Intent.MOVIES_BY_PERSON:
        return bool(query.person)
    if query.intent == Intent.MOVIE_DETAILS:
        return bool(query.title)
    return True


def _whole_word_pattern(word: str) -> str:
    """Match the word or its plural as a whole word ("comedy" matches "comedies", not "warm")."""
    plural = f"{word[:-1]}ies" if word.endswith("y") else f"{word}s"
    return rf"\b({re.escape(word)}|{re.escape(plural)})\b"


def _extract_json(text: str) -> str:
    """Pull the JSON object out of an LLM reply that may have extra text around it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in LLM reply")
    return text[start : end + 1]


def _describe(query: ParsedQuery) -> dict:
    return query.model_dump(mode="json", exclude_none=True)
