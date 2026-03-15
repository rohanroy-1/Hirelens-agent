"""Personalised re-ranking on top of hybrid retrieval, with human-readable reasons."""
from datetime import date
from .textutil import norm_skill


def rerank(candidates, prefs: dict, saved_companies=(), clicked_ids=(), limit=10):
    """candidates: [(job, rrf_score)]. prefs may hold skills, locations, remote_only, min_salary_lpa."""
    if not candidates:
        return []
    top = max(s for _, s in candidates) or 1.0
    user_skills = {norm_skill(s) for s in prefs.get("skills", [])}
    locs = [l.lower() for l in prefs.get("locations", [])]
    out = []
    for job, s in candidates:
        score, reasons = 0.55 * (s / top), []
        job_skills = {norm_skill(x): x for x in job["skills"]}
        matched = [job_skills[k] for k in job_skills if k in user_skills]
        if user_skills and job_skills:
            score += 0.30 * (len(matched) / len(job_skills))
        if matched:
            reasons.append("Matches your skills: " + ", ".join(matched))
        if locs and any(l in job["location"].lower() for l in locs):
            score += 0.07; reasons.append(f"Located in {job['location']}")
        if job["remote"] and (prefs.get("remote_only") or "remote" in locs):
            score += 0.07; reasons.append("Remote friendly")
        elif prefs.get("remote_only") and not job["remote"]:
            score -= 0.25
        msal = prefs.get("min_salary_lpa")
        if msal and job.get("salary_lpa"):
            if job["salary_lpa"] >= msal:
                score += 0.05; reasons.append(f"Pays {job['salary_lpa']} LPA (>= your {msal})")
            else:
                score -= 0.15
        if job["company"] in saved_companies:
            score += 0.03; reasons.append("Similar to companies you saved")
        if job["id"] in clicked_ids:
            score += 0.02
        try:
            age = (date.today() - date.fromisoformat(job["posted"])).days
            score += 0.03 * max(0.0, 1 - age / 60)
            if age <= 7: reasons.append("Posted this week")
        except (ValueError, TypeError):
            pass
        out.append({"job": job, "score": round(score, 4), "matched_skills": matched, "reasons": reasons})
    out.sort(key=lambda r: -r["score"])
    return out[:limit]
