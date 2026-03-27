import json, os, tempfile
import pytest
from fastapi.testclient import TestClient

os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ.pop("ANTHROPIC_API_KEY", None)

from jobmatch import config
from jobmatch.agent import Agent
from jobmatch.embeddings import HashingEmbedder
from jobmatch.index import JobIndex
from jobmatch.ingest import ingest
from jobmatch.resume import parse_rule_based
from jobmatch.store import Store
from jobmatch.main import app

JOBS = json.loads(config.SAMPLE_JOBS.read_text())


@pytest.fixture()
def env(tmp_path):
    store, emb = Store(str(tmp_path / "t.db")), HashingEmbedder()
    ingest(store, emb, JOBS)
    index = JobIndex(store, emb)
    return store, emb, index, Agent(store, index)


def test_ingest_dedupes_and_is_incremental(env):
    store, emb, _, _ = env
    s = ingest(store, emb, JOBS)  # second run: nothing changed
    assert s["embedded"] == 0 and s["unchanged"] == 24 and s["duplicates"] == 1
    changed = [dict(j) for j in JOBS]; changed[0]["description"] += " Now with evals."
    s = ingest(store, emb, changed)
    assert s["updated"] == 1 and s["embedded"] == 1  # only the changed doc is re-embedded


def test_full_sync_deactivates_removed_jobs(env):
    store, emb, index, _ = env
    s = ingest(store, emb, JOBS[:10], full_sync=True)
    assert s["deactivated"] == 14
    index.refresh()
    assert len(index.jobs) == 10  # index follows the store without a restart


def test_hybrid_search_finds_relevant_jobs(env):
    _, _, index, _ = env
    top = [j["id"] for j, _ in index.hybrid("LLM agents with tool use and memory", 5)]
    assert "j01" in top[:3] and "j24" in top[:5]


def test_resume_parsing_structured():
    p = parse_rule_based("Aarav Mehta\nB.Tech. 2 years Python, FastAPI, RAG, Docker. Gurugram")
    assert p.name == "Aarav Mehta" and {"python", "fastapi", "rag", "docker"} <= set(p.skills)
    assert p.years_experience == 2 and "Gurugram" in p.locations


def test_agent_memory_and_personalisation(env):
    store, _, _, agent = env
    agent.ingest_resume("u1", "Aarav\nPython, LLM, agents, FastAPI. Gurugram")
    agent.chat("u1", "remote jobs above 20 lpa")
    prefs = store.get_memory("u1")["preferences"]
    assert prefs["remote_only"] is True and prefs["min_salary_lpa"] == 20.0
    res = agent.search("u1", "python llm engineer", 5)
    assert res and all(r["remote"] for r in res[:3]) and res[0]["why"]
    out = agent.chat("u1", "save j24")
    assert "Saved" in out["reply"] and store.saved_job_ids("u1") == ["j24"]


def test_api_end_to_end():
    with TestClient(app) as c:
        assert c.get("/health").json()["jobs"] == 24
        c.post("/resume", json={"user_id": "u9", "text": "Isha\nPython, SQL, recommender, embeddings. Bengaluru"})
        r = c.get("/search", params={"q": "recommendation systems", "user_id": "u9"}).json()
        assert r[0]["id"] in {"j03", "j20", "j04"}
        assert c.post("/events", json={"user_id": "u9", "job_id": "j03"}).status_code == 200
        assert c.post("/events", json={"user_id": "u9", "job_id": "nope"}).status_code == 404
        assert "reply" in c.post("/chat", json={"user_id": "u9", "message": "find me jobs"}).json()


def test_ui_and_save_flow():
    with TestClient(app) as c:
        html = c.get("/")
        assert html.status_code == 200 and "JobMatch" in html.text
        assert c.post("/save", json={"user_id": "u7", "job_id": "j01"}).json()["saved"] == ["j01"]
        assert [j["id"] for j in c.get("/users/u7/saved").json()] == ["j01"]
        assert c.delete("/save", params={"user_id": "u7", "job_id": "j01"}).json()["saved"] == []
        assert c.post("/save", json={"user_id": "u7", "job_id": "zzz"}).status_code == 404
        p = c.post("/preferences", json={"user_id": "u7", "locations": ["Pune "], "remote_only": True, "min_salary_lpa": 12}).json()
        assert p["locations"] == ["Pune"] and p["min_salary_lpa"] == 12
        r = c.get("/search", params={"q": "python", "user_id": "u7"}).json()
        assert r and "skills" in r[0] and "description" in r[0]
