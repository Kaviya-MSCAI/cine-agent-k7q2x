"""Sends prompts to the LLM and returns its reply.

- LlmClient says what any LLM must provide, so Ollama can be swapped or faked in tests.
- OllamaClient talks to Ollama running on this machine (Llama 3.2).
- Every failure is raised as LlmError, so the rest of the app handles one error type.

Version: 1.0.0
Status:  Release candidate
"""

import logging
import time
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

# ---------- Constants ----------

# Low temperature keeps answers close to the facts in the prompt.
ANSWER_TEMPERATURE = 0.2


# ---------- Interface ----------


class LlmError(Exception):
    """Raised when the LLM can't be reached or its reply can't be used."""


class LlmClient(Protocol):
    """What any LLM must provide: Ollama, OpenAI, or a fake one in tests."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply as text."""
        ...


# ---------- OllamaClient ----------


class OllamaClient:
    """Talks to a local Ollama server."""

    def __init__(self, base_url: str, model: str, timeout_seconds: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send the prompts to Ollama and return the reply text."""
        request_body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": ANSWER_TEMPERATURE},
        }

        started_at = time.perf_counter()
        try:
            response = httpx.post(
                f"{self._base_url}/api/chat", json=request_body, timeout=self._timeout_seconds
            )
            response.raise_for_status()
            reply = response.json()["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise LlmError(f"Ollama request failed: {error}") from error

        elapsed_ms = (time.perf_counter() - started_at) * 1000
        logger.info("LLM replied in %.0f ms (model=%s)", elapsed_ms, self._model)
        return reply
