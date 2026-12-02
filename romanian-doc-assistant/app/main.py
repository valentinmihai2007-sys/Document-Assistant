from pathlib import Path
import re
import unicodedata

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_DIR = ROOT / "data" / "documents"
MIN_SCORE = 0.08


def normalize(text: str) -> str:
    """Normalize Romanian diacritics for more tolerant lexical matching."""
    text = unicodedata.normalize("NFD", text.casefold())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return re.sub(r"\s+", " ", text).strip()

def split_into_chunks(text: str, max_chars: int = 900) -> list[str]:
    words = text.split()
    chunks = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()

        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = word
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def load_passages() -> list[dict[str, str]]:
    passages = []
    for path in sorted(DOCUMENT_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        passage_number = 0

        for paragraph in content.split("\n\n"):
            paragraph = paragraph.strip()

            if not paragraph or paragraph.startswith("#"):
                continue

            for chunk in split_into_chunks(paragraph):
                passage_number += 1
                passages.append({
                    "source": path.name,
                    "passage_id": f"{path.stem}-{passage_number}",
                    "text": chunk,
                })

    return passages


passages = load_passages()
vectorizer = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)
matrix = vectorizer.fit_transform([item["text"] for item in passages]) if passages else None

app = FastAPI(title="Romanian Document Assistant", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)


@app.get("/health")
def health() -> dict[str, str | int]:
    return {"status": "ok", "passages_loaded": len(passages)}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    if not passages or matrix is None:
        return {"answer": "Nu am documente încărcate.", "citations": []}

    query = vectorizer.transform([request.question])
    scores = cosine_similarity(query, matrix).ravel()
    best = scores.argsort()[::-1][: request.top_k]
    citations = [
        {
            "source": passages[i]["source"],
            "passage_id": passages[i]["passage_id"],
            "excerpt": passages[i]["text"],
            "score": round(float(scores[i]), 3),
        }
        for i in best
        if scores[i] >= MIN_SCORE
    ]

    if not citations:
        answer = "Nu am găsit un pasaj suficient de relevant. Încearcă să reformulezi întrebarea."
    else:
        answer = "Am găsit pasaje relevante în documente. Verifică citatele de mai jos pentru răspuns."
    return {"answer": answer, "citations": citations}
