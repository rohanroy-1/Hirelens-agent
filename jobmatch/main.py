import json
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from . import config
from .agent import Agent
from .embeddings import get_embedder
from .index import JobIndex
from .ingest import ingest
from .store import Store

S: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    store, emb = Store(config.DB_PATH), get_embedder()
    S.update(store=store, emb=emb, index=JobIndex(store, emb))
    S["agent"] = Agent(store, S["index"])
    if not store.active_jobs():  # seed on first boot
        ingest(store, emb, json.loads(config.SAMPLE_JOBS.read_text()))
    yield


app = FastAPI(title="JobMatch Agent", lifespan=lifespan)
# Only needed if the UI is hosted on a different origin (e.g. Vercel/Netlify). Comma-separated list.
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:
    app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


class ResumeIn(BaseModel):
    user_id: str
    text: str

class ChatIn(BaseModel):
    user_id: str
    message: str

class JobIn(BaseModel):
    id: str; title: str; company: str; location: str = ""; remote: bool = False
    skills: list[str] = []; description: str; salary_lpa: float | None = None; posted: str = ""

class IngestIn(BaseModel):
    jobs: list[JobIn]
    full_sync: bool = False

class EventIn(BaseModel):
    user_id: str; job_id: str; kind: str = "click"

class PrefsIn(BaseModel):
    user_id: str
    locations: list[str] = []
    remote_only: bool = False
    min_salary_lpa: float | None = None

class SaveIn(BaseModel):
    user_id: str; job_id: str


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "jobs": len(S["store"].active_jobs()), "embedder": S["emb"].name, "llm": bool(config.ANTHROPIC_API_KEY)}

@app.post("/resume")
def resume(body: ResumeIn):
    return S["agent"].ingest_resume(body.user_id, body.text)

@app.get("/search")
def search(q: str, user_id: str = "anon", limit: int = 10):
    return S["agent"].search(user_id, q, limit)

@app.post("/chat")
def chat(body: ChatIn):
    return S["agent"].chat(body.user_id, body.message)

@app.post("/ingest")
def ingest_jobs(body: IngestIn):
    return ingest(S["store"], S["emb"], [j.model_dump() for j in body.jobs], body.full_sync)

@app.post("/events")
def events(body: EventIn):
    if not S["store"].get_job(body.job_id):
        raise HTTPException(404, "job not found")
    S["store"].add_event(body.user_id, body.job_id, body.kind)
    return {"ok": True}

@app.get("/users/{user_id}/memory")
def memory(user_id: str):
    return {"memory": S["store"].get_memory(user_id), "saved": S["store"].saved_job_ids(user_id)}

@app.post("/preferences")
def preferences(body: PrefsIn):
    store = S["store"]
    prefs = store.get_memory(body.user_id).get("preferences", {})
    prefs.update({"locations": [l.strip() for l in body.locations if l.strip()],
                  "remote_only": body.remote_only, "min_salary_lpa": body.min_salary_lpa})
    store.set_memory(body.user_id, "preferences", prefs)
    return prefs

@app.post("/save")
def save(body: SaveIn):
    if not S["store"].get_job(body.job_id):
        raise HTTPException(404, "job not found")
    S["store"].save_job(body.user_id, body.job_id)
    return {"saved": S["store"].saved_job_ids(body.user_id)}

@app.delete("/save")
def unsave(user_id: str, job_id: str):
    S["store"].unsave_job(user_id, job_id)
    return {"saved": S["store"].saved_job_ids(user_id)}

@app.get("/users/{user_id}/saved")
def saved(user_id: str):
    return [j for j in (S["store"].get_job(i) for i in S["store"].saved_job_ids(user_id)) if j]
