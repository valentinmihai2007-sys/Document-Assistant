# Romanian Document Assistant

A small retrieval API for asking questions about Romanian university documents. It returns source passages and can optionally use a locally running Ollama model to write a concise answer grounded in those passages.

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. (Optional answer generation) Start Ollama and install a model locally. In PowerShell, set `OLLAMA_MODEL` to the exact name of that installed model, for example `$env:OLLAMA_MODEL = "your-model-name"`.
4. Start the API with `python -m uvicorn app.main:app --reload`.
5. Open `http://127.0.0.1:8000/docs` and try `POST /ask`.

Without `OLLAMA_MODEL`, or when Ollama fails to generate a useful answer, the API returns the selected document passage in retrieval-only mode along with its citations. The Ollama model must be running locally and available through its `/api/chat` endpoint.
For slow CPU-only inference, the Ollama request timeout defaults to 300 seconds. Override it in PowerShell with `$env:OLLAMA_TIMEOUT_SECONDS = "120"` if needed.

## Example request

```json
{"question": "Cum pot solicita o adeverință de student?"}
```

The response includes the answer, answer mode, retrieved excerpts, source names, and relevance scores. Replace the sample documents in `data/documents/` with public documents you are allowed to use. Keep a small set of manually checked questions in `data/evaluation.jsonl` to measure retrieval quality as you make changes.

## Evaluate generated answers

`data/answer_evaluation.jsonl` contains answerable and unanswerable scholarship questions, expected key facts, and citation evidence. First start the API in one terminal from the project folder:

```powershell
python -m uvicorn app.main:app --reload
```

Keep it running. In a second terminal, from the same project folder, call `/ask` for each case and print the responses alongside heuristic checks:

```powershell
py -m app.evaluate_answers --top-k 3
```

Use `--limit 2` to run only the first two rows, `--top-k 1` to compare retrieval depth, or `--timeout 600` for slow local generation. Each row makes a real `/ask` request, so a full run can take several minutes when Ollama is running on CPU.

The script classifies each case as `RETRIEVAL_MISS`, `RETRIEVAL_FALLBACK`, `GENERIC_ANSWER`, `GENERATION_UNAVAILABLE`, `ANSWER_NEEDS_REVIEW`, or a heuristic match/abstention. Retrieval-only fallbacks are checked separately from generated answers, including whether the returned passage matches a citation. For generated answers, it checks normalized expected-fact phrases, expected source/evidence phrases, and common abstention phrases. These checks are only flags for review: paraphrases can be reported as misses, and a phrase match does not prove that the answer is correct. Manually verify that:

- the answer includes the expected facts without adding unsupported details;
- the citation supports those facts;
- unanswerable questions receive a clear abstention instead of an invented answer.

This is a repeatable checklist runner, not an automated semantic or LLM-quality score.

## Current scope

- FastAPI endpoint for question answering
- Romanian text normalization and TF-IDF retrieval
- Source excerpts for traceable answers
- Optional local answer generation grounded in retrieved passages
- The selected source passage as a retrieval-only fallback when generation is unavailable or returns a generic placeholder

This is a portfolio prototype, not an official university service. Verify answers against the cited source.
