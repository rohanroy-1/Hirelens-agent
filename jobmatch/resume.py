"""Resume -> validated structured profile. Uses Claude with a forced tool call (JSON schema) when an
API key is set, validates with Pydantic, retries once, and falls back to a rule-based parser."""
import re
from pydantic import BaseModel, Field, ValidationError
from . import config
from .textutil import extract_skills

CITIES = ["gurugram", "bengaluru", "bangalore", "delhi", "noida", "mumbai", "pune", "hyderabad", "chennai", "remote"]
ROLE_HINTS = {
    "LLM / AI engineer": ["llm", "rag", "agent", "prompt", "langchain", "chatbot"],
    "Recommendation / search engineer": ["recommender", "elasticsearch", "ranking", "bm25", "semantic search"],
    "Backend engineer": ["fastapi", "django", "flask", "backend", "rest api", "node"],
    "Frontend engineer": ["react", "typescript", "nextjs", "frontend", "css"],
    "Data analyst / engineer": ["tableau", "spark", "airflow", "analytics", "excel"],
    "DevOps / MLOps": ["kubernetes", "terraform", "mlflow", "devops"],
}


class ResumeProfile(BaseModel):
    name: str = ""
    skills: list[str] = Field(default_factory=list, description="Canonical lowercase skill names")
    years_experience: float = Field(0, ge=0, le=60)
    education: str = ""
    target_roles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    summary: str = Field("", description="One-sentence professional summary")


def parse_rule_based(text: str) -> ResumeProfile:
    low = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", low)
    edu = re.search(r"\b(b\.?\s?tech|b\.?\s?e\b|m\.?\s?tech|bca|mca|b\.?\s?sc|m\.?\s?sc|mba)\b", low)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    name = lines[0] if lines and len(lines[0].split()) <= 4 and not any(c.isdigit() for c in lines[0]) else ""
    roles = [r for r, kws in ROLE_HINTS.items() if any(k in low for k in kws)]
    return ResumeProfile(
        name=name, skills=extract_skills(text), years_experience=float(m.group(1)) if m else 0,
        education=edu.group(1).upper() if edu else "", target_roles=roles,
        locations=[c.title() for c in CITIES if c in low],
        summary=f"Candidate with skills in {', '.join(extract_skills(text)[:5])}." if extract_skills(text) else "")


def parse_with_llm(text: str) -> ResumeProfile:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    tool = {"name": "record_profile", "description": "Record the structured profile extracted from the resume.",
            "input_schema": ResumeProfile.model_json_schema()}
    last_err = None
    for attempt in range(2):
        hint = f"\nPrevious attempt failed validation: {last_err}" if last_err else ""
        resp = client.messages.create(
            model=config.LLM_MODEL, max_tokens=1000, tools=[tool],
            tool_choice={"type": "tool", "name": "record_profile"},
            messages=[{"role": "user", "content": f"Extract a profile from this resume. Use only facts present.{hint}\n\n{text}"}])
        for block in resp.content:
            if block.type == "tool_use":
                try:
                    return ResumeProfile.model_validate(block.input)
                except ValidationError as e:
                    last_err = str(e)[:300]
    raise ValueError("LLM output failed validation twice")


def parse_resume(text: str) -> ResumeProfile:
    if config.ANTHROPIC_API_KEY:
        try:
            return parse_with_llm(text)
        except Exception:
            pass  # degrade gracefully
    return parse_rule_based(text)
