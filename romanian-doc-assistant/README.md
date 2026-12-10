# Romanian Document Assistant

A small retrieval API for asking questions about Romanian university documents. It returns source passages and can optionally use a locally running Ollama model to write a concise answer grounded in those passages.

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. (Optional answer generation) Start Ollama and install a model locally. In PowerShell, set `OLLAMA_MODEL` to the exact name of that installed model, for example `$env:OLLAMA_MODEL = "your-model-name"`.
4. Start the API with `python -m uvicorn app.main:app --reload`.
5. Open `http://127.0.0.1:8000/docs` and try `POST /ask`.

Without `OLLAMA_MODEL`, the API stays in retrieval-only mode and returns citations with a fallback message. The Ollama model must be running locally and available through its `/api/chat` endpoint.
For slow CPU-only inference, the Ollama request timeout defaults to 300 seconds. Override it in PowerShell with `$env:OLLAMA_TIMEOUT_SECONDS = "120"` if needed.

## Example request

```json
{"question": "Cum pot solicita o adeverință de student?"}
```

The response includes the answer, answer mode, retrieved excerpts, source names, and relevance scores. Replace the sample documents in `data/documents/` with public documents you are allowed to use. Keep a small set of manually checked questions in `data/evaluation.jsonl` to measure retrieval quality as you make changes.

## Review generated answers

`data/answer_evaluation.jsonl` contains answerable and unanswerable scholarship questions, expected key facts, and citation evidence. Review each question through `POST /ask` and check that:

- the answer includes the expected facts without adding unsupported details;
- the citation supports those facts;
- unanswerable questions receive a clear abstention instead of an invented answer.

This set is a manual review checklist; it is not an automated LLM-quality score.

## Current scope

- FastAPI endpoint for question answering
- Romanian text normalization and TF-IDF retrieval
- Source excerpts for traceable answers
- Optional local answer generation grounded in retrieved passages
- A conservative fallback when no model is configured or available

This is a portfolio prototype, not an official university service. Verify answers against the cited source.
