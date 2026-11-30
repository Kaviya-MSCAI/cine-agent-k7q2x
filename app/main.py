"""The REST API for the movie agent.

- One endpoint, POST /v1/chat, takes a question and returns the agent's answer.
- The services are created once at startup and shared by every request.
- Opening / takes you to the interactive API docs at /docs.
- Bad requests get a clear 422; unexpected errors are logged and return a simple 500.

Run with:
    uvicorn app.main:app    (docs at http://localhost:8000/docs)

Version: 1.0.0
Status:  Release candidate
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, Depends, FastAPI, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from app.chat_service import ChatResponse, ChatService
from app.config import get_settings, setup_logging
from app.llm_client import OllamaClient
from app.movie_store import MovieStore, open_database
from app.query_parser import QueryParser

logger = logging.getLogger(__name__)

# ---------- Constants ----------

MAX_MESSAGE_LENGTH = 500


# ---------- API docs (shown at /docs) ----------

# The line under the title: which LLM and which data the agent uses.
API_DESCRIPTION = (
    f"**LLM:** {get_settings().ollama_model} (Ollama) · **Data:** TMDB 5000 movies (up to 2017)"
)

# Ready-made questions in the docs "Examples" list.
CHAT_EXAMPLES = {
    "recommend": {
        "summary": "Recommend movies by genre and year",
        "value": {"message": "recommend action movies from 2008"},
    },
    "details": {
        "summary": "Details about one movie",
        "value": {"message": "tell me about Inception"},
    },
    "person": {
        "summary": "Movies by a director or actor",
        "value": {"message": "movies directed by Christopher Nolan"},
    },
    "genres": {
        "summary": "List the available genres",
        "value": {"message": "what genres do you have?"},
    },
    "beyond_dataset": {
        "summary": "A year after the dataset ends (2017)",
        "value": {"message": "recommend comedy movies from 2020"},
    },
}

# Docs page look: only the question box, Execute and the result are shown.
# The result starts with one line, "Status: 200   Time: 850 ms", then the response.
DOCS_STYLE = """
<style>
  /* Header: only the title, version and LLM line */
  .swagger-ui .info .version-stamp,
  .swagger-ui .info .main a.link { display: none !important; }
  .swagger-ui .opblock-tag[data-tag="Chat"] {
    color: #7c3aed; border-left: 6px solid #7c3aed; padding-left: 12px;
  }

  /* Request: only the examples list, the question box and Execute */
  .swagger-ui .opblock-body > .opblock-description-wrapper,
  .swagger-ui .parameters-container,
  .swagger-ui .opblock-section-header,
  .swagger-ui .opblock-section-request-body .model-example > .tab { display: none !important; }
  .swagger-ui textarea.body-param__text {min-height: 70px; height: 70px; font-size: 13px;}

  /* Response: hide curl, URL, headers and the static response docs */
  .swagger-ui .responses-inner h4,
  .swagger-ui .curl-command,
  .swagger-ui .request-snippets,
  .swagger-ui .request-url,
  .swagger-ui .responses-table:not(.live-responses-table),
  .swagger-ui .live-responses-table thead,
  .swagger-ui .live-responses-table h5,
  .swagger-ui .response-col_description > div:has(.headerline),
  .swagger-ui .download-contents { display: none !important; }
  /* Smaller, readable text in the response body */
  .swagger-ui .highlight-code pre.microlight { font-size: 12px !important; line-height: 1.4; }
  /* Result line: "Status: 200   Time: 850 ms", then the response body */
  .swagger-ui .live-responses-table tr.response {
    display: flex; flex-wrap: wrap; align-items: center; gap: 24px;
  }
  .swagger-ui .live-responses-table td.response-col_description { display: contents; }
  .swagger-ui .live-responses-table td.response-col_status { padding: 0; font-weight: 600; }
  .swagger-ui .live-responses-table td.response-col_status::before {
    content: "Status: "; font-weight: 400;
  }
  .swagger-ui .response-col_description > div:has(.highlight-code) { order: 2; width: 100%; }
  .swagger-ui .response-col_description > div:not(:has(.highlight-code)) {
    order: 1; font-size: 14px;
  }
  .swagger-ui .response-col_description > div:not(:has(.highlight-code))::before {
    content: "Time: ";
  }
  .swagger-ui .response-col_description > div:not(:has(.highlight-code)) pre {
    display: inline; background: none; color: inherit; padding: 0; font-weight: 600;
  }
</style>
"""

# Docs page settings: hide the "Schemas" list, open "Try it out" by default,
# and show how long each request took.
SWAGGER_SETTINGS = {
    "defaultModelsExpandDepth": -1,
    "docExpansion": "list",
    "tryItOutEnabled": True,
    "displayRequestDuration": True,
}


# ---------- Startup ----------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create the services when the API starts, and close the database when it stops."""
    settings = get_settings()
    setup_logging(settings.log_level)

    try:
        connection = open_database(settings.database_path)
    except FileNotFoundError as error:
        logger.error("Cannot start the API: %s", error)
        raise
    movie_store = MovieStore(connection)
    llm_client = OllamaClient(
        settings.ollama_url, settings.ollama_model, settings.llm_timeout_seconds
    )
    query_parser = QueryParser(movie_store.get_genres(), llm_client)

    app.state.chat_service = ChatService(movie_store, query_parser, llm_client)
    logger.info(
        "API started (database=%s, model=%s)", settings.database_path, settings.ollama_model
    )

    yield

    connection.close()
    logger.info("API stopped")


app = FastAPI(
    title="Movie Agent API",
    description=API_DESCRIPTION,
    version="1.0.0",
    docs_url=None,  # served by the custom /docs route below
    lifespan=lifespan,
)


# ---------- Dependencies ----------


def get_chat_service(request: Request) -> ChatService:
    """Give each request the shared chat service (tests swap in their own)."""
    return request.app.state.chat_service


# ---------- Models ----------


class ChatRequest(BaseModel):
    """The question sent to the agent."""

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
        description="The user's question, in plain English.",
    )


# ---------- Endpoints ----------


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """Take visitors straight to the API docs."""
    return RedirectResponse(url="/docs")


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    """Show the standard Swagger docs page, with the styling above."""
    page = get_swagger_ui_html(
        openapi_url=app.openapi_url, title=app.title, swagger_ui_parameters=SWAGGER_SETTINGS
    )
    return HTMLResponse(page.body.decode().replace("</head>", f"{DOCS_STYLE}</head>"))


@app.post("/v1/chat", response_model=ChatResponse, tags=["Chat"], summary="Ask the movie agent")
def chat(
    request: Annotated[ChatRequest, Body(openapi_examples=CHAT_EXAMPLES)],
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    """Send a question; get an answer and the movies it is based on."""
    return chat_service.handle_message(request.message)


# ---------- Error handling ----------


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
    """Log the full error, but only tell the client "Internal server error"."""
    logger.exception("Unexpected error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
