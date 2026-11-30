"""Settings and logging for the whole app.

- All settings live here with sensible defaults: data paths, the LLM and the log level.
- Any setting can be changed in a .env file, without touching the code.
- setup_logging() gives every log line the same format.

Version: 1.0.0
Status:  Release candidate
"""

import logging
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------- Constants ----------

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ---------- Settings ----------


class Settings(BaseSettings):
    """All app settings, with defaults that a .env file can override."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Data
    movies_csv_path: Path = Path("data/tmdb_5000_movies.csv")
    credits_csv_path: Path = Path("data/tmdb_5000_credits.csv")
    database_path: Path = Path("data/movies.db")

    # LLM
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    llm_timeout_seconds: float = 30.0

    # Logging
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, loaded once and reused."""
    return Settings()


# ---------- Logging ----------


def setup_logging(level: str = "INFO") -> None:
    """Set one log format for the whole app."""
    logging.basicConfig(level=level.upper(), format=LOG_FORMAT, datefmt=DATE_FORMAT, force=True)
    # httpx logs every request; the LLM client already logs each call with its timing.
    logging.getLogger("httpx").setLevel(logging.WARNING)
