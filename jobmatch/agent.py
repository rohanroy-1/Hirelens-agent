"""Tool-using career agent with persistent memory. Claude drives the tool loop when an API key is
set; otherwise a small deterministic router exercises the same tools so everything works offline."""
import json
import re
from . import config
from .rerank import rerank
from .resume import parse_resume

TOOLS = [
    {"name": "search_jobs", "description": "Search and rank jobs for this user (hybrid semantic+keyword, personalised).",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]}},
    {"name": "get_job", "description": "Get full details of a job by id.",
     "input_schema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
    {"name": "save_job", "description": "Save a job to the user's shortlist.",
     "input_schema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
    {"name": "update_preferences", "description": "Remember user preferences (locations, remote_only, min_salary_lpa, skills).",
     "input_schema": {"type": "object", "properties": {
         "locations": {"type": "array", "items": {"type": "string"}}, "remote_only": {"type": "boolean"},
         "min_salary_lpa": {"type": "number"}, "skills": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "draft_cover_note", "description": "Fetch job + user facts to write a short tailored cover note.",
     "input_schema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
]


class Agent:
    def __init__(self, store, index):
        self.store, self.index = store, index

    # ---------- tools ----------
    def _prefs(self, user_id):
        mem = self.store.get_memory(user_id)
        prefs = dict(mem.get("preferences", {}))
        skills = set(prefs.get("skills", [])) | set(mem.get("profile", {}).get("skills", []))
        prefs["skills"] = sorted(skills)
        if not prefs.get("locations") and mem.get("profile", {}).get("locations"):
            prefs["locations"] = mem["profile"]["locations"]
        return prefs

    def search(self, user_id, query, limit=5):
        saved = [self.store.get_job(i) for i in self.store.saved_job_ids(user_id)]
        companies = {j["company"] for j in saved if j}
        cands = self.index.hybrid(query, k=50)
        ranked = rerank(cands, self._prefs(user_id), companies, set(self.store.clicked_job_ids(user_id)), limit)
        return [{"id": r["job"]["id"], "title": r["job"]["title"], "company": r["job"]["company"],
                 "location": r["job"]["location"], "remote": r["job"]["remote"], "salary_lpa": r["job"]["salary_lpa"],
                 "score": r["score"], "matched_skills": r["matched_skills"], "why": r["reasons"],
                 "skills": r["job"]["skills"], "description": r["job"]["description"]} for r in ranked]

    def run_tool(self, user_id, name, args):
        if name == "search_jobs":
            return self.search(user_id, args["query"], int(args.get("limit", 5)))
        if name == "get_job":
            return self.store.get_job(args["job_id"]) or {"error": "job not found"}
        if name == "save_job":
            if not self.store.get_job(args["job_id"]):
                return {"error": "job not found"}
            self.store.save_job(user_id, args["job_id"])
            return {"saved": args["job_id"], "total_saved": len(self.store.saved_job_ids(user_id))}
        if name == "update_preferences":
            prefs = self.store.get_memory(user_id).get("preferences", {})
            prefs.update({k: v for k, v in args.items() if v is not None})
            self.store.set_memory(user_id, "preferences", prefs)
            return {"preferences": prefs}
        if name == "draft_cover_note":
            job = self.store.get_job(args["job_id"])
            if not job:
                return {"error": "job not found"}
            profile = self.store.get_memory(user_id).get("profile", {})
            overlap = [s for s in job["skills"] if s in profile.get("skills", [])]
            return {"job": {k: job[k] for k in ("title", "company", "skills", "description")},
                    "candidate": profile, "matching_skills": overlap}
        return {"error": f"unknown tool {name}"}

    def ingest_resume(self, user_id, text):
        profile = parse_resume(text)
        self.store.set_memory(user_id, "profile", profile.model_dump())
        return profile

    # ---------- chat ----------
    def chat(self, user_id: str, message: str) -> dict:
        history = self.store.recent_messages(user_id, 10)
        self.store.add_message(user_id, "user", message)
        calls: list = []
        reply = self._llm_reply(user_id, message, history, calls) if config.ANTHROPIC_API_KEY else None
        if reply is None:
            reply = self._offline_reply(user_id, message, calls)
        self.store.add_message(user_id, "assistant", reply)
        return {"reply": reply, "tool_calls": calls}

    def _system(self, user_id):
        mem = self.store.get_memory(user_id)
        return ("You are a concise, honest career agent for early-career job seekers in India. Use tools to find jobs; "
                "never invent jobs. Explain matches using the 'why' fields. Remember stated preferences via update_preferences.\n"
                f"Known user memory: {json.dumps(mem)[:1500]}\nSaved job ids: {self.store.saved_job_ids(user_id)}")

    def _llm_reply(self, user_id, message, history, calls):
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
            msgs = [{"role": m["role"], "content": m["content"]} for m in history] + [{"role": "user", "content": message}]
            for _ in range(6):
                resp = client.messages.create(model=config.LLM_MODEL, max_tokens=1200, system=self._system(user_id), tools=TOOLS, messages=msgs)
                if resp.stop_reason != "tool_use":
                    return "".join(b.text for b in resp.content if b.type == "text")
                msgs.append({"role": "assistant", "content": resp.content})
                results = []
                for b in resp.content:
                    if b.type == "tool_use":
                        out = self.run_tool(user_id, b.name, b.input)
                        calls.append({"tool": b.name, "args": b.input})
                        results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, default=str)})
                msgs.append({"role": "user", "content": results})
            return "I couldn't finish that request; please try rephrasing."
        except Exception:
            return None  # fall back to offline router

    def _offline_reply(self, user_id, message, calls):
        low, jid = message.lower(), re.search(r"\bj\d+\b", message.lower())
        def call(name, **args):
            calls.append({"tool": name, "args": args}); return self.run_tool(user_id, name, args)

        if jid and "save" in low:
            r = call("save_job", job_id=jid.group())
            return f"Saved {jid.group()} to your shortlist." if "saved" in r else "I couldn't find that job."
        if jid and ("cover" in low or "note" in low):
            r = call("draft_cover_note", job_id=jid.group())
            if "error" in r:
                return "I couldn't find that job."
            j, c = r["job"], r["candidate"]
            skills = ", ".join(r["matching_skills"][:4]) or "my engineering background"
            return (f"Hi {j['company']} team,\n\nI'm excited to apply for the {j['title']} role. I've worked with {skills}, "
                    f"which maps directly to what you're building. {c.get('summary', '')} I'd love to contribute.\n\nBest,\n{c.get('name') or 'Candidate'}")
        prefs = {}
        if "remote" in low: prefs["remote_only"] = True
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lpa|lakh)", low)
        if m: prefs["min_salary_lpa"] = float(m.group(1))
        for city in ("gurugram", "bengaluru", "bangalore", "pune", "noida", "mumbai", "hyderabad"):
            if city in low: prefs.setdefault("locations", []).append(city.title())
        if prefs: call("update_preferences", **prefs)
        profile = self.store.get_memory(user_id).get("profile", {})
        query = message if len(message.split()) > 3 else f"{message} {' '.join(profile.get('skills', []))}"
        results = call("search_jobs", query=query, limit=5)
        if not results:
            return "I couldn't find matching jobs yet."
        lines = [f"{i}. [{r['id']}] {r['title']} at {r['company']} ({r['location']})"
                 + (f", matches {', '.join(r['matched_skills'][:3])}" if r["matched_skills"] else "")
                 for i, r in enumerate(results, 1)]
        return "Here are your best matches:\n" + "\n".join(lines) + "\n\nSay 'save j01' to shortlist or 'cover note for j01' to draft one."
