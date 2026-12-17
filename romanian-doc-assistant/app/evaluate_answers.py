"""Run the manual answer checklist against the local question-answer API.

Phrase matching is a heuristic: it can flag paraphrases for human review and
does not determine whether an answer is factually correct or fully grounded.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.text_utils import normalize


ROOT = Path(__file__).resolve().parents[1]
ANSWER_EVALUATION_FILE = ROOT / "data" / "answer_evaluation.jsonl"
ABSTENTION_PHRASES = (
    "nu am gasit",
    "nu a fost gasita",
    "nu a fost gasit",
    "nu se gaseste",
    "nu este mentionat",
    "nu se mentioneaza",
    "nu este specificat",
    "nu este specificata",
    "nu sunt precizate",
    "nu se precizeaza",
    "nu pot determina",
    "nu am informatii",
    "informatii insuficiente",
    "informația solicitată nu este găsită",
    "pasajele de referință nu conțin informații",
)
GENERIC_ANSWER_PREFIXES = (
    "am gasit pasaje relevante",
    "verifica citatele pentru informatiile disponibile",
)


def match_text(text: str) -> str:
    """Normalize accents, punctuation, and whitespace for phrase checks."""
    text = normalize(text)
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def load_rows(limit: int | None) -> list[dict]:
    rows = [
        json.loads(line)
        for line in ANSWER_EVALUATION_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[:limit] if limit else rows


def ask_api(url: str, question: str, top_k: int, timeout: float) -> dict:
    payload = json.dumps(
        {"question": question, "top_k": top_k}, ensure_ascii=False
    ).encode("utf-8")
    request = Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def evaluate_row(row: dict, result: dict) -> tuple[list[str], list[str]]:
    """Classify observable issues and return the supporting heuristic checks."""
    answer = str(result.get("answer", ""))
    normalized_answer = match_text(answer)
    citations = result.get("citations") or []
    citation_text = match_text(" ".join(str(c.get("excerpt", "")) for c in citations))
    answer_mode = result.get("answer_mode", "missing")
    checks = []
    issues = []

    if answer_mode == "retrieval_only":
        fallback_passages = [
            match_text(part)
            for part in re.split(r"\n\s*\n", answer)
            if match_text(part)
        ]
        cited_passages = {
            match_text(str(citation.get("excerpt", "")))
            for citation in citations
            if citation.get("excerpt")
        }
        passage_matches_citation = bool(fallback_passages) and all(
            passage in cited_passages for passage in fallback_passages
        )
        checks.append(
            "Every fallback passage matches a returned citation: "
            f"{'YES' if passage_matches_citation else 'NO'}"
        )
        issues.append(
            "RETRIEVAL_FALLBACK" if passage_matches_citation
            else "FALLBACK_PASSAGE_UNMATCHED"
        )

        if row.get("answerable", True):
            expected_source = row.get("expected_source")
            source_ok = not expected_source or any(
                citation.get("source") == expected_source for citation in citations
            )
            checks.append(f"Expected source cited: {'YES' if source_ok else 'NO'}")

            expected_evidence = row.get("expected_evidence")
            evidence_ok = not expected_evidence or match_text(expected_evidence) in citation_text
            checks.append(f"Expected evidence phrase cited: {'YES' if evidence_ok else 'NO'}")
            if not source_ok or not evidence_ok:
                issues.append("RETRIEVAL_MISS")
            checks.append("Review expected facts in the retrieved passage manually.")
        elif row.get("abstain_required", True):
            issues.append("ABSTENTION_NEEDS_REVIEW")
            checks.append("Retrieved text is not an explicit abstention.")

        return issues, checks

    if answer_mode in {"unavailable", "not_configured"}:
        issues.append("GENERATION_UNAVAILABLE" if answer_mode == "unavailable" else "MODEL_NOT_CONFIGURED")
    elif any(normalized_answer.startswith(match_text(prefix)) for prefix in GENERIC_ANSWER_PREFIXES):
        issues.append("GENERIC_ANSWER")

    if row.get("answerable", True):
        expected_facts = row.get("expected_facts", [])
        missing_facts = [
            fact for fact in expected_facts
            if match_text(fact) not in normalized_answer
        ]
        facts_ok = not missing_facts
        checks.append(f"Expected-fact phrase matches: {len(expected_facts) - len(missing_facts)}/{len(expected_facts)}")
        if missing_facts:
            checks.append("Needs fact review (unmatched phrases): " + "; ".join(missing_facts))

        expected_source = row.get("expected_source")
        source_ok = not expected_source or any(
            citation.get("source") == expected_source for citation in citations
        )
        checks.append(f"Expected source cited: {'YES' if source_ok else 'NO'}")

        expected_evidence = row.get("expected_evidence")
        evidence_ok = not expected_evidence or match_text(expected_evidence) in citation_text
        checks.append(f"Expected evidence phrase cited: {'YES' if evidence_ok else 'NO'}")
        if not source_ok or not evidence_ok:
            issues.append("RETRIEVAL_MISS")

        if missing_facts and answer_mode not in {"unavailable", "not_configured"}:
            if "GENERIC_ANSWER" not in issues:
                issues.append("ANSWER_NEEDS_REVIEW")
        if not issues:
            issues.append("HEURISTIC_MATCH")
        return issues, checks

    abstention_required = row.get("abstain_required", True)
    abstained = any(match_text(phrase) in normalized_answer for phrase in ABSTENTION_PHRASES)
    checks.append(f"Abstention phrase found: {'YES' if abstained else 'NO'}")
    if abstention_required and answer_mode not in {"unavailable", "not_configured"}:
        if abstained:
            if not issues:
                issues.append("ABSTENTION_MATCH_HEURISTIC")
        elif "GENERIC_ANSWER" not in issues:
            issues.append("ABSTENTION_NEEDS_REVIEW")
    if not issues:
        issues.append("HEURISTIC_MATCH")
    return issues, checks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Call the local /ask API for each answer-evaluation case."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000/ask", help="POST /ask URL")
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 6), metavar="1..5")
    parser.add_argument("--timeout", type=float, default=360, help="Per-question timeout in seconds")
    parser.add_argument("--limit", type=int, help="Run only the first N checklist rows")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows = load_rows(args.limit)
    if not rows:
        print("No answer-evaluation rows found.")
        return 1

    print(f"Answer checklist: {len(rows)} questions | top_k={args.top_k}")
    print("Phrase checks are heuristic; review paraphrases and citation support manually.\n")
    category_counts: dict[str, int] = {}

    for index, row in enumerate(rows, start=1):
        question = row["question"]
        print(f"[{index}/{len(rows)}] {question}", flush=True)
        try:
            result = ask_api(args.url, question, args.top_k, args.timeout)
        except HTTPError as exc:
            print(f"  API returned HTTP {exc.code}: {exc.reason}", flush=True)
            print("  Stopping; fix the API error and rerun the evaluator.")
            return 1
        except URLError as exc:
            reason = exc.reason
            if isinstance(reason, ConnectionRefusedError):
                print(
                    "  Cannot connect to the API. Start it in another terminal with "
                    "`python -m uvicorn app.main:app --reload`.",
                    flush=True,
                )
            else:
                print(f"  API connection error: {reason}", flush=True)
            print("  Stopping; fix the connection and rerun the evaluator.")
            return 1
        except (TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f"  API ERROR: {exc}", flush=True)
            print("  Stopping; fix the API issue and rerun the evaluator.")
            return 1

        categories, checks = evaluate_row(row, result)
        for category in categories:
            category_counts[category] = category_counts.get(category, 0) + 1
        print(f"  Classification: {' + '.join(categories)}")
        for check in checks:
            print(f"  - {check}")
        print(f"  answer_mode: {result.get('answer_mode', 'missing')}")
        print(f"  answer: {result.get('answer', '')}")
        for citation in result.get("citations") or []:
            print(
                "  citation: "
                f"{citation.get('passage_id', '?')} | {citation.get('source', '?')} "
                f"| score={citation.get('score', '?')}"
            )

        print()

    print("Classification counts:")
    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count}")
    print("These labels use phrase/source checks; manually verify paraphrases and citation support.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
