"""SQLite persistence: jobs (+ embeddings), user memory, chat history, saved jobs, click events.
Swap for Postgres + pgvector in production; the interface stays the same."""
import json
import sqlite3
import time
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, title TEXT, company TEXT, location TEXT, remote INTEGER,
  skills TEXT, description TEXT, salary_lpa REAL, posted TEXT,
  content_hash TEXT, dedupe_key TEXT, embedding BLOB, active INTEGER DEFAULT 1, updated_at REAL);
CREATE TABLE IF NOT EXISTS memory(user_id TEXT, key TEXT, value TEXT, PRIMARY KEY(user_id, key));
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, role TEXT, content TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS saved_jobs(user_id TEXT, job_id TEXT, ts REAL, PRIMARY KEY(user_id, job_id));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, job_id TEXT, kind TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value INTEGER);
CREATE INDEX IF NOT EXISTS idx_jobs_active ON jobs(active);
"""


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---- jobs ----
    def job_hashes(self) -> dict[str, str]:
        return {r["id"]: r["content_hash"] for r in self.db.execute("SELECT id, content_hash FROM jobs")}

    def dedupe_map(self) -> dict[str, str]:
        return {r["dedupe_key"]: r["id"] for r in self.db.execute("SELECT id, dedupe_key FROM jobs WHERE active=1")}

    def upsert_job(self, j: dict, content_hash: str, dedupe_key: str, emb):
        blob = emb.astype(np.float32).tobytes() if emb is not None else None
        self.db.execute(
            """INSERT INTO jobs(id,title,company,location,remote,skills,description,salary_lpa,posted,
                 content_hash,dedupe_key,embedding,active,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,1,?)
               ON CONFLICT(id) DO UPDATE SET title=excluded.title, company=excluded.company,
                 location=excluded.location, remote=excluded.remote, skills=excluded.skills,
                 description=excluded.description, salary_lpa=excluded.salary_lpa, posted=excluded.posted,
                 content_hash=excluded.content_hash, dedupe_key=excluded.dedupe_key,
                 embedding=COALESCE(excluded.embedding, jobs.embedding), active=1, updated_at=excluded.updated_at""",
            (j["id"], j["title"], j["company"], j.get("location", ""), int(j.get("remote", False)),
             json.dumps(j.get("skills", [])), j["description"], j.get("salary_lpa"), j.get("posted", ""),
             content_hash, dedupe_key, blob, time.time()))

    def deactivate_except(self, keep_ids: set) -> int:
        rows = self.db.execute("SELECT id FROM jobs WHERE active=1").fetchall()
        stale = [r["id"] for r in rows if r["id"] not in keep_ids]
        self.db.executemany("UPDATE jobs SET active=0 WHERE id=?", [(i,) for i in stale])
        return len(stale)

    def active_jobs(self) -> list[dict]:
        out = []
        for r in self.db.execute("SELECT * FROM jobs WHERE active=1 ORDER BY id"):
            d = dict(r)
            d["skills"] = json.loads(d["skills"])
            d["remote"] = bool(d["remote"])
            d["embedding"] = np.frombuffer(d["embedding"], dtype=np.float32) if d["embedding"] else None
            out.append(d)
        return out

    def get_job(self, job_id: str):
        r = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["skills"] = json.loads(d["skills"]); d["remote"] = bool(d["remote"]); d.pop("embedding", None)
        return d

    def bump_version(self):
        self.db.execute("INSERT INTO meta(key,value) VALUES('version',1) ON CONFLICT(key) DO UPDATE SET value=value+1")
        self.db.commit()

    def version(self) -> int:
        r = self.db.execute("SELECT value FROM meta WHERE key='version'").fetchone()
        return r["value"] if r else 0

    # ---- memory / chat ----
    def get_memory(self, user_id: str) -> dict:
        return {r["key"]: json.loads(r["value"])
                for r in self.db.execute("SELECT key,value FROM memory WHERE user_id=?", (user_id,))}

    def set_memory(self, user_id: str, key: str, value):
        self.db.execute("INSERT INTO memory VALUES(?,?,?) ON CONFLICT(user_id,key) DO UPDATE SET value=excluded.value",
                        (user_id, key, json.dumps(value)))
        self.db.commit()

    def add_message(self, user_id: str, role: str, content: str):
        self.db.execute("INSERT INTO messages(user_id,role,content,ts) VALUES(?,?,?,?)", (user_id, role, content, time.time()))
        self.db.commit()

    def recent_messages(self, user_id: str, n: int = 10) -> list[dict]:
        rows = self.db.execute("SELECT role,content FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, n)).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ---- saves / events ----
    def save_job(self, user_id: str, job_id: str):
        self.db.execute("INSERT OR IGNORE INTO saved_jobs VALUES(?,?,?)", (user_id, job_id, time.time()))
        self.db.commit()

    def unsave_job(self, user_id: str, job_id: str):
        self.db.execute("DELETE FROM saved_jobs WHERE user_id=? AND job_id=?", (user_id, job_id))
        self.db.commit()

    def saved_job_ids(self, user_id: str) -> list[str]:
        return [r["job_id"] for r in self.db.execute("SELECT job_id FROM saved_jobs WHERE user_id=?", (user_id,))]

    def add_event(self, user_id: str, job_id: str, kind: str):
        self.db.execute("INSERT INTO events(user_id,job_id,kind,ts) VALUES(?,?,?,?)", (user_id, job_id, kind, time.time()))
        self.db.commit()

    def clicked_job_ids(self, user_id: str) -> list[str]:
        return [r["job_id"] for r in self.db.execute("SELECT DISTINCT job_id FROM events WHERE user_id=? AND kind='click'", (user_id,))]
