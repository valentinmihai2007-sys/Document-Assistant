"""Compare original and synonym-expanded TF-IDF queries on labeled evidence."""
import json
from pathlib import Path
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.main import load_passages
from app.query_expansion import expand_query
from app.text_utils import normalize


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_FILE = ROOT / "data" / "evaluation.jsonl"
CHUNK_SIZE = 900
TOP_K_VALUES = (1, 3, 5)


def get_expected_ids(row: dict, passages: list[dict[str, str]]) -> set[str]:
    evidence = normalize(row["expected_evidence"])
    expected_ids = set()

    for index, item in enumerate(passages):
        if item["source"] != row["expected_source"]:
            continue
        if evidence in normalize(item["text"]):
            expected_ids.add(item["passage_id"])

        # If chunking cuts the labeled phrase at a boundary, treat both pieces
        # as relevant, provided they came from the same source paragraph.
        if index + 1 < len(passages):
            following = passages[index + 1]
            if (
                following["source"] == item["source"]
                and following["paragraph_id"] == item["paragraph_id"]
                and evidence in normalize(item["text"] + " " + following["text"])
            ):
                expected_ids.update((item["passage_id"], following["passage_id"]))

    return expected_ids


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows = [
        json.loads(line)
        for line in EVALUATION_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    passages = load_passages(max_chars=CHUNK_SIZE)
    if not rows or not passages:
        print("No evaluation questions or document passages found.")
        return

    vectorizer = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([item["text"] for item in passages])
    methods = {
        "Original query": {"hits": {k: 0 for k in TOP_K_VALUES}},
        "Expanded query": {"hits": {k: 0 for k in TOP_K_VALUES}},
    }
    evaluated = 0

    print(f"Comparing original and synonym-expanded TF-IDF queries on {CHUNK_SIZE}-character passages and {len(rows)} questions.")
    for row in rows:
        expected_ids = get_expected_ids(row, passages)
        if not expected_ids:
            print(f"LABEL ERROR: evidence phrase not found for: {row['question']}")
            continue

        rankings = {}
        for method, search_query in (
            ("Original query", row["question"]),
            ("Expanded query", expand_query(row["question"])),
        ):
            query = vectorizer.transform([search_query])
            scores = cosine_similarity(query, matrix).ravel()
            rankings[method] = scores.argsort()[::-1].tolist()

        evaluated += 1
        row_results = []
        for method, ranking in rankings.items():
            rank = next(
                (position for position, i in enumerate(ranking, start=1)
                 if passages[i]["passage_id"] in expected_ids),
                None,
            )
            for cutoff in TOP_K_VALUES:
                methods[method]["hits"][cutoff] += int(rank is not None and rank <= cutoff)
            row_results.append(f"{method}={rank or '>' + str(len(passages))}")
        print(f"{row['question']} | " + " | ".join(row_results))

    if evaluated:
        for method, result in methods.items():
            print(f"\n{method}")
            for cutoff in TOP_K_VALUES:
                hits = result["hits"][cutoff]
                print(f"Passage Recall@{cutoff}: {hits}/{evaluated} = {hits / evaluated:.1%}")


if __name__ == "__main__":
    main()
