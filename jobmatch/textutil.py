"""Tokenisation, normalisation and skill vocabulary shared by search + resume parsing."""
import re

STOP = {"a", "an", "and", "the", "of", "to", "in", "for", "with", "on", "at", "or", "is", "are",
        "we", "you", "our", "your", "as", "by", "be", "will", "this", "that", "from", "it", "i"}

ALIASES = {
    "llms": "llm", "genai": "llm", "gpt": "llm", "recommendation": "recommender",
    "recommendations": "recommender", "recsys": "recommender", "postgres": "postgresql",
    "k8s": "kubernetes", "js": "javascript", "ts": "typescript", "ml": "machine",
}
PREPROCESS = [("node.js", "nodejs"), ("next.js", "nextjs"), ("c++", "cpp"), ("ci/cd", "ci cd"),
              ("tool use", "tooluse"), ("tool calling", "tooluse"), ("vector db", "vectordb")]

SKILLS = [
    "python", "fastapi", "django", "flask", "postgresql", "sql", "docker", "kubernetes", "aws",
    "terraform", "llm", "rag", "embeddings", "agents", "prompt engineering", "tooluse",
    "structured outputs", "evals", "langchain", "recommender", "ranking", "elasticsearch",
    "bm25", "vector search", "vectordb", "nlp", "pytorch", "react", "typescript", "nextjs",
    "nodejs", "javascript", "tableau", "excel", "spark", "airflow", "kafka", "redis", "mongodb",
    "mlflow", "go", "java", "kotlin", "swift", "selenium", "grpc", "rest", "css", "ci cd",
]

# Cheap "semantic" layer for the offline embedder: tokens that belong to the same concept
# also emit a shared concept token, so related-but-not-identical text lands close together.
CONCEPTS = {
    "genai": {"llm", "agents", "rag", "prompt", "tooluse", "langchain", "generative", "chatbot", "conversational"},
    "recsys": {"recommender", "ranking", "personalisation", "personalization", "relevance"},
    "search": {"elasticsearch", "bm25", "retrieval", "search", "vectordb", "embeddings", "semantic"},
    "frontend": {"react", "typescript", "css", "nextjs", "frontend", "javascript", "ui"},
    "infra": {"docker", "kubernetes", "terraform", "aws", "ci", "devops", "cloud", "mlflow"},
    "data": {"sql", "tableau", "excel", "spark", "airflow", "analytics", "etl", "dashboards"},
    "ml": {"pytorch", "transformers", "nlp", "machine", "model", "evals"},
    "backend": {"fastapi", "django", "flask", "postgresql", "rest", "api", "apis", "nodejs", "backend"},
}


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def tokenize(text: str) -> list[str]:
    text = text.lower()
    for a, b in PREPROCESS:
        text = text.replace(a, b)
    toks = re.findall(r"[a-z0-9#]+", text)
    out = []
    for t in toks:
        if t in STOP:
            continue
        t = ALIASES.get(t, t)
        t = ALIASES.get(_stem(t), _stem(t))
        out.append(t)
    return out


def norm_skill(s: str) -> str:
    return " ".join(tokenize(s))


def extract_skills(text: str) -> list[str]:
    padded = " " + " ".join(tokenize(text)) + " "
    return [sk for sk in SKILLS if f" {norm_skill(sk)} " in padded]
