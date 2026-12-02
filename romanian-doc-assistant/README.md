# Romanian Document Assistant

A small, explainable retrieval API for asking questions about a collection of Romanian university documents. The first version retrieves relevant passages and returns them with citations; it does not invent answers when retrieval is weak.

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Start the API with `uvicorn app.main:app --reload`.
4. Open `http://127.0.0.1:8000/docs` and try `POST /ask`.

## Example request

```json
{"question": "Cum pot solicita o adeverință de student?"}
```

The response includes retrieved excerpts, source names, and relevance scores. Replace the sample documents in `data/documents/` with public documents you are allowed to use. Keep a small set of manually checked questions in `data/evaluation.jsonl` to measure retrieval quality as you make changes.

## Current scope

- FastAPI endpoint for question answering
- Romanian text normalization and TF-IDF retrieval
- Source excerpts for traceable answers
- A conservative fallback when no passage is sufficiently relevant

This is a portfolio prototype, not an official university service. Verify answers against the cited source.
