"""Offline retrieval eval: BM25 vs dense vs hybrid vs hybrid+personalised rerank.
Metrics: Precision@5, NDCG@10, MRR over graded labels (2 = great fit, 1 = acceptable)."""
import json, math, sys, tempfile, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jobmatch.store import Store
from jobmatch.embeddings import get_embedder
from jobmatch.index import JobIndex
from jobmatch.ingest import ingest
from jobmatch.rerank import rerank
from jobmatch.resume import parse_rule_based

ROOT = Path(__file__).resolve().parent.parent


def ndcg(ranked, rel, k=10):
    dcg = sum(rel.get(j, 0) / math.log2(i + 2) for i, j in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0

def prec(ranked, rel, k=5):
    return sum(1 for j in ranked[:k] if rel.get(j, 0) > 0) / k

def mrr(ranked, rel):
    return next((1 / (i + 1) for i, j in enumerate(ranked) if rel.get(j, 0) > 0), 0.0)


def main():
    store = Store(os.path.join(tempfile.mkdtemp(), "eval.db"))
    emb = get_embedder()
    ingest(store, emb, json.loads((ROOT / "data/sample_jobs.json").read_text()))
    index = JobIndex(store, emb)
    data = json.loads((ROOT / "evals/dataset.json").read_text())
    methods = ["bm25", "dense", "hybrid", "hybrid+rerank"]
    agg = {m: {"P@5": 0, "NDCG@10": 0, "MRR": 0} for m in methods}
    for p in data:
        rel, profile = p["relevant"], parse_rule_based(p["resume"])
        for m in methods:
            if m == "hybrid+rerank":
                cands = index.hybrid(p["query"], 50)
                ranked = [r["job"]["id"] for r in rerank(cands, {"skills": profile.skills}, limit=10)]
            else:
                ranked = [j["id"] for j, _ in index.rank_with(m, p["query"], 10)]
            agg[m]["P@5"] += prec(ranked, rel); agg[m]["NDCG@10"] += ndcg(ranked, rel); agg[m]["MRR"] += mrr(ranked, rel)
    n = len(data)
    lines = [f"Eval over {n} profiles, {len(store.active_jobs())} jobs, embedder={emb.name}\n",
             "| Method | P@5 | NDCG@10 | MRR |", "|---|---|---|---|"]
    for m in methods:
        a = agg[m]
        lines.append(f"| {m} | {a['P@5']/n:.2f} | {a['NDCG@10']/n:.2f} | {a['MRR']/n:.2f} |")
    out = "\n".join(lines)
    print(out)
    (ROOT / "evals/results.md").write_text(out + "\n")

if __name__ == "__main__":
    main()
