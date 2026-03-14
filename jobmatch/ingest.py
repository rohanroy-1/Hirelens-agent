"""Incremental ingestion: dedupe, content-hash change detection, embed only what changed,
and (optionally) deactivate postings that disappeared from the source."""
import hashlib
import json
from .textutil import tokenize


def content_hash(j: dict) -> str:
    payload = [j["title"], j["company"], j.get("location", ""), sorted(j.get("skills", [])), j["description"]]
    return hashlib.sha1(json.dumps(payload).encode()).hexdigest()


def embed_text(j: dict) -> str:
    return f"{j['title']}. {j['title']}. Skills: {', '.join(j.get('skills', []))}. {j['description']}"


def dedupe_key(j: dict) -> str:
    return "|".join([" ".join(tokenize(j["title"])), j["company"].lower().strip(), j.get("location", "").lower().strip()])


def ingest(store, embedder, jobs: list, full_sync: bool = False) -> dict:
    existing = store.job_hashes()
    owner = store.dedupe_map()
    stats = {"new": 0, "updated": 0, "unchanged": 0, "duplicates": 0, "deactivated": 0, "embedded": 0}
    seen, pending = set(), []
    for j in jobs:
        key = dedupe_key(j)
        if key in owner and owner[key] != j["id"]:
            stats["duplicates"] += 1
            continue
        owner[key] = j["id"]
        seen.add(j["id"])
        h = content_hash(j)
        if existing.get(j["id"]) == h:
            stats["unchanged"] += 1
            store.db.execute("UPDATE jobs SET active=1 WHERE id=?", (j["id"],))
            continue
        stats["updated" if j["id"] in existing else "new"] += 1
        pending.append((j, h, key))
    if pending:
        vecs = embedder.embed([embed_text(j) for j, _, _ in pending])  # one batched call, changed docs only
        stats["embedded"] = len(pending)
        for (j, h, key), v in zip(pending, vecs):
            store.upsert_job(j, h, key, v)
    if full_sync:
        stats["deactivated"] = store.deactivate_except(seen)
    store.db.commit()
    if pending or stats["deactivated"]:
        store.bump_version()
    return stats
