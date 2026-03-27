# JobMatch Agent

An AI career agent that reads a resume, remembers the user, and finds, ranks and explains jobs.
Built to mirror the work in an LLM/agents/search internship: tool-using agents with memory,
hybrid retrieval, personalised ranking, structured outputs, evals, and a production-style backend.

```
Resume ─► structured profile (Pydantic, Claude tool call + validation + fallback) ─┐
                                                                                   ▼
Jobs feed ─► dedupe ─► hash diff ─► embed only changed ─► SQLite/pgvector     Agent (Claude tool loop)
                                        │                                   tools: search_jobs, get_job,
                                        ▼                                   save_job, update_preferences,
                          BM25 + dense ─► RRF fusion ─► personalised rerank ─► draft_cover_note
                                                              │              + persistent memory
                                                              ▼
                                                  FastAPI  ·  Docker  ·  CI  ·  eval harness
```

## What maps to what
| Requirement | Where |
|---|---|
| LLM agents with tools + memory | `jobmatch/agent.py` (tool loop, per-user memory/history in `store.py`) |
| Structured outputs | `jobmatch/resume.py` (forced tool call, JSON schema, Pydantic validation, retry, fallback) |
| Retrieval, ranking, personalisation | `index.py` (BM25 + dense + RRF), `rerank.py` (skills, location, remote, salary, saves, clicks, recency, with reasons) |
| Constantly changing jobs index | `ingest.py` (dedupe, content-hash diffing, embeds only changes, `full_sync` deactivates removed jobs; index auto-refreshes by version) |
| Evaluating output quality | `evals/run_eval.py` (P@5, NDCG@10, MRR across 4 retrieval methods) |
| Python backend, SQL, APIs | FastAPI (`main.py`), SQL schema in `store.py` |
| Docker / cloud | `Dockerfile`, GitHub Actions CI |

## UI
The web UI lives in `static/index.html` and is served by the same FastAPI app at `/`, so one deploy runs
everything. Paste a resume to get a structured profile, then see ranked matches where each job's required
skills are tiles: filled for skills you have, dashed for gaps. Save jobs, set preferences, and chat with the agent
(cover notes, "remote roles above 20 LPA"). It works on desktop (three panes) and mobile (tabs).

## Deploy
Any container host works (Render, Railway, Fly.io, Cloud Run): point it at the `Dockerfile`.
- Env vars: `ANTHROPIC_API_KEY` (optional), `LLM_MODEL`, `DB_PATH=/data/jobs.db`.
- SQLite lives on disk. Mount a persistent volume at `/data`, otherwise saves/memory reset on each deploy
  (free tiers are often ephemeral). For real users, move to Postgres.
- If you host the UI separately (Vercel/Netlify), set `window.JOBMATCH_API` at the top of `static/index.html`
  to your API URL and set `CORS_ORIGINS=https://your-ui-domain` on the API.

## Run it
```bash
pip install -r requirements.txt
uvicorn jobmatch.main:app --reload        # http://localhost:8000/docs
pytest -q && python evals/run_eval.py
```
No API key needed: the agent and resume parser fall back to deterministic logic. Set `ANTHROPIC_API_KEY`
to let Claude drive the tool loop and parse resumes. Docker: `docker build -t jobmatch . && docker run -p 8000:8000 jobmatch`.

```bash
curl -X POST localhost:8000/resume -H 'content-type: application/json' \
  -d '{"user_id":"me","text":"Aarav Mehta\nB.Tech. Python, FastAPI, RAG, LLM agents. Gurugram"}'
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"user_id":"me","message":"remote LLM jobs above 20 lpa"}'
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
  -d '{"user_id":"me","message":"save j24"}'
```

## Eval results (offline embedder, 5 profiles, 24 jobs)
See `evals/results.md`. Honest caveat: this toy set is small and the offline hashing embedder is a
stand-in, so methods score similarly and differences are not statistically meaningful. The harness is the
point. To get a real signal: set `EMBEDDER=sentence-transformers`, load a few thousand real postings,
and label 50-100 resume/job pairs (add LLM-as-judge scoring for the match explanations).

## Make it yours (to stand out)
1. Swap SQLite for Postgres + pgvector and `rank_with` for SQL vector search.
2. Add a real jobs source (a public job API or scraper) running `ingest()` on a schedule.
3. Add a small UI (Streamlit/Next.js), deploy it, and get real users. Report the numbers in your resume.
4. Add LLM-written match explanations and an LLM-as-judge eval; track prompt versions.
