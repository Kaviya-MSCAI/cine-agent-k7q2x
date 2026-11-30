# Movie Agent API

This is a small REST API that answers questions about movies in plain English.
You can ask things like *"recommend action movies from 2008"* or *"tell me about Inception"*,
and it replies with a friendly answer plus the list of movies it used.

The idea is simple: the **database finds the movies**, and the **LLM explains them**.
The LLM only sees the movies I pass to it, so it can't make up titles that don't exist.

I used the TMDB 5000 dataset, SQLite, FastAPI and Llama 3.2 running locally through Ollama.

---

## Getting started

You need **Python 3.11+** and **[Ollama](https://ollama.com)**.
(Ollama is optional. Without it, the API still works and returns a simpler template answer.)

```bash
# 1. Create a virtual environment and install the dependencies
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Download TMDB 5000 from Kaggle and put both CSV files in the data/ folder
#    https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
#    data/tmdb_5000_movies.csv
#    data/tmdb_5000_credits.csv

# 3. Load the data into SQLite (takes about a second)
python -m app.data_loader

# 4. Start Ollama (or just open the Ollama app)
ollama pull llama3.2
ollama serve

# 5. Start the API
uvicorn app.main:app
```

Then open **http://localhost:8000**. It takes you to the API docs, where you can pick
an example under **POST /v1/chat** and click **Execute**.

To run the tests: `pytest`. To check code style: `ruff check .`

If you want to change a setting (database path, model name, timeout, log level),
copy `.env.example` to `.env` and edit it. The defaults work as they are.

---

## How I combined the database and the LLM

I didn't want the LLM to answer from its own memory, because it can confidently get things wrong.
So I split the work: **code decides the facts, and the LLM only writes the answer.**

Every request goes through four steps:

```
"recommend action movies from 2008"
   │
   1. Understand  →  intent: recommend, genre: Action, year: 2008
   2. Retrieve    →  SQL finds the top Action movies from 2008
   3. Answer      →  the LLM gets those movies and writes a friendly reply
   4. Respond     →  answer + intent + the movies used
```

**1. Understanding the question.** I first try simple rules (keywords, genres, years, names).
They're instant and predictable, and they cover most questions. If the rules can't tell what the
user means, I ask the LLM to return the intent as JSON, and I validate that JSON with Pydantic.
If the reply is invalid or missing details, I treat the question as "unknown" instead of guessing.

**2. Finding the movies.** This is plain SQL. Results are ranked by a **weighted rating**
(the same idea IMDb uses), so a film with 2 votes of 10/10 doesn't beat one with 12,000 votes of 8.2.

**3. Writing the answer.** The LLM gets the question and the movie facts: title, year, genres,
director, cast with character names, rating and plot. The prompt tells it to use only that data.
If Ollama is down or too slow, I build a simple answer from the same movies instead, and set
`used_fallback: true` so the client knows.

**4. Things the user must always see are added by code, not left to the LLM.**
For example, if someone asks for movies from 2020 and the data stops in 2017, the API says so
directly and doesn't call the LLM at all.

The agent understands five kinds of question:

| Intent | Examples |
|---|---|
| `recommend` | "recommend action movies from 2008", "best sci-fi movies", "something funny" |
| `movie_details` | "tell me about Inception", "what is The Matrix about?", "who directed Titanic" |
| `movies_by_person` | "movies directed by Christopher Nolan", "movies with Tom Hanks" |
| `list_genres` | "what genres do you have?" (answered from the database, no LLM) |
| `unknown` | anything that isn't about movies (returns a short help message) |

---

## The API

There's one endpoint, because the challenge is about a conversational agent.

**`POST /v1/chat`**

Send a message (1 to 500 characters):

```json
{ "message": "recommend action movies from 2008" }
```

You get back:

- `answer`: the agent's reply
- `intent`: what kind of question it understood
- `movies`: the movies the answer is based on (up to 5), with `id`, `title`, `release_year`, `genres`, `director` and `rating`
- `used_fallback`: `true` if the LLM wasn't available and a template answer was used

### Some examples

**A recommendation**

```bash
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "recommend action movies from 2008"}'
```

```json
{
  "answer": "Action movie fans, unite! Here are my top picks from 2008: The Dark Knight, an epic battle between Batman and the Joker... Iron Man... Taken... RockNRolla... Bronson...",
  "intent": "recommend",
  "movies": [
    {"id": 155, "title": "The Dark Knight", "release_year": 2008,
     "genres": ["Drama", "Action", "Thriller", "Crime"], "director": "Christopher Nolan", "rating": 8.2},
    {"id": 1726, "title": "Iron Man", "release_year": 2008,
     "genres": ["Adventure", "Action", "Science Fiction"], "director": "Jon Favreau", "rating": 7.4}
  ],
  "used_fallback": false
}
```
*(shortened: the real response has 5 movies)*

**Details about one movie**: `{"message": "tell me about Inception"}`

```json
{
  "answer": "Inception is a 2010 sci-fi action movie directed by Christopher Nolan, starring Leonardo DiCaprio as Cobb... It's rated 8.1/10 from 13,752 votes...",
  "intent": "movie_details",
  "movies": [{"id": 27205, "title": "Inception", "release_year": 2010,
              "genres": ["Adventure", "Action", "Thriller", "Science Fiction", "Mystery"],
              "director": "Christopher Nolan", "rating": 8.1}],
  "used_fallback": false
}
```

**A year that isn't in the data**: `{"message": "recommend comedy movies from 2020"}`

```json
{
  "answer": "Sorry, I don't have any comedy movies from 2020. My movie data covers 1916 to 2017.",
  "intent": "recommend",
  "movies": [],
  "used_fallback": false
}
```

**A bad request**: `{"message": ""}` returns `422`:

```json
{"detail": [{"type": "string_too_short", "loc": ["body", "message"],
             "msg": "String should have at least 1 character"}]}
```

---

## Project structure

I kept it to a few files, each with one job:

```
app/
  config.py        settings and logging
  data_loader.py   loads the CSV files into SQLite
  movie_store.py   all the SQL queries
  query_parser.py  works out what the user is asking
  llm_client.py    talks to Ollama
  chat_service.py  ties it together: understand → retrieve → answer
  main.py          the FastAPI app and error handling
tests/             automated tests
```

The database has five tables: `movies`, `genres`, `movie_genres`, `movie_cast` (top 5 actors
with their character names) and `ratings`. The loader rebuilds them each time, so it's safe to run again.

---

## A few design decisions

- **Give the LLM data rather than rules.** During testing, I found that telling a small model
  "don't mention character names" didn't work: it still got Tom Hanks's role wrong.
  What fixed it was storing the character names and giving them to the model.
  I applied the same thinking everywhere: when the model got something wrong,
  the fix was to give it better data or handle that case in code.
- **If there's no data, say so.** It's better to answer "I don't have movies from 2020"
  than to show something the user didn't ask for, or let the LLM fill the gap.
- **The LLM is easy to swap.** `LlmClient` is a small interface, and Ollama is one implementation.
  Switching to OpenAI or a hosted model would mean adding one class. The tests use fake LLMs,
  so they run in under a second without Ollama.
- **Safe SQL.** Every query uses parameters, so user input can never become SQL.
  I also escape `%` and `_`, so "tell me about %" doesn't match every movie.

---

## Error handling

- **Bad input** (empty, too long, wrong type, invalid JSON) gets a `422` with a clear reason.
- **Ollama down or too slow** (30 s timeout): the user still gets an answer, built from the same movies.
- **No matching movies**: a polite "Sorry…" message.
- **Missing database or CSV files**: the app stops with a message that says what to run.
- **Anything unexpected** is logged in full, and the client only sees `500 Internal server error`.

## Logging

Each request writes a few lines, so I can follow what happened without re-running it:

```
INFO | app.query_parser | Parsed by rules: {'intent': 'recommend', 'genre': 'Action', 'year': 2008}
INFO | app.llm_client   | LLM replied in 6512 ms (model=llama3.2)
INFO | app.chat_service | Chat handled: intent=recommend movies=5 used_fallback=False time_ms=6600
```

---

## Testing

**Automated tests (45).** These run in under a second with a small sample dataset and fake LLMs.
They cover data cleaning, the rating formula, every type of search, intent parsing (including
typos and bad LLM replies), the fallback answer, the "no data" case, input validation and the
response format.

**Manual testing.** I also tested with the real data and the real LLM: 91 test cases covering the
database, every question type, edge cases, invalid input, SQL and prompt injection, the LLM being
switched off, logging and response times. This found **8 issues**. I fixed 7 of them and re-tested,
and one is listed under limitations below. The full evidence is in `docs/`.

---

## Limitations

This is a proof of concept, so a few things are not finished:

- **The LLM sometimes skips or reorders a movie in its answer** (about 1 in 6 times). That's a limit
  of a small 3B model. The `movies` list in the response is always complete and correct.
- **No conversation memory.** Each question is answered on its own, so a follow-up like
  "and the second one?" won't work yet.
- **The dataset stops in 2017**, and has only one movie from that year.
- **Answers take about 5 to 9 seconds** with a local LLM on a laptop (the first one is slower while
  the model loads). Questions answered from the database alone take milliseconds.
- When a movie has two directors, they're stored together in one field.
- There's no authentication or rate limiting.

## What I'd do next

- Check in code that every movie appears in the answer, and fall back to the template if not.
- Stream the answer so the first words appear straight away, and warm up the model at startup.
- Add conversation memory, so users can ask follow-up questions.
- Try a larger or hosted model for better accuracy and speed.
- Store directors in their own table, like the cast.
- Handle greetings like "hi" with rules, to skip the LLM.
- Add Docker, a CI pipeline, and a small set of questions to measure answer quality over time.
