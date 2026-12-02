"""Evaluate whether expected source documents appear in the top-k retrievals."""
import json
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity

from app.main import matrix, passages, vectorizer


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_FILE = ROOT / "data" / "evaluation.jsonl"


def main() -> None:
    rows = [json.loads(line) for line in EVALUATION_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or matrix is None:
        print("No evaluation questions or documents found.")
        return

    hits = 0
    for row in rows:
        query = vectorizer.transform([row["question"]])
        scores = cosine_similarity(query, matrix).ravel()
        top_sources = [passages[i]["source"] for i in scores.argsort()[::-1][:3]]
        hit = row["expected_source"] in top_sources
        hits += int(hit)
        print(f"{'HIT ' if hit else 'MISS'} {row['question']} -> {top_sources}")

    print(f"Recall@3: {hits}/{len(rows)} = {hits / len(rows):.1%}")


if __name__ == "__main__":
    main()
