import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = os.getenv("DB_PATH", str(ROOT / "data" / "jobs.db"))
SAMPLE_JOBS = ROOT / "data" / "sample_jobs.json"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
EMBEDDER = os.getenv("EMBEDDER", "hashing")  # hashing | sentence-transformers
