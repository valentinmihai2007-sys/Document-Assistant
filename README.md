# Scholarship Document Assistant

A small FastAPI project that retrieves relevant passages from university scholarship documents and can use a locally running Ollama model to write an answer grounded in those passages. The current way to try the API is FastAPI's Swagger page at `/docs`.

## Requirements

- Windows 10 or later with PowerShell
- Python 3.11 or later
- Git (optional, for cloning and version control)
- Ollama and a locally installed model (optional; retrieval works without answer generation)

## Get the project ready

Open the `romanian-doc-assistant` folder in VS Code. In the VS Code terminal, confirm that the current folder is the project root:

```powershell
Get-Location
```

The path should end in `romanian-doc-assistant`. Create a virtual environment and install the Python packages:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell says script execution is disabled when activating the environment, run this once for the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The `(.venv)` prefix in the terminal means the environment is active. Activate it again whenever you open a new terminal.

## Configure optional answer generation with Ollama

The retrieval API works without Ollama. Without a configured model, or if Ollama times out or returns a generic answer, the API returns the selected document passage with `answer_mode` set to `retrieval_only`.

Install and start Ollama separately. In PowerShell, check that the command is available and see which models are installed:

```powershell
ollama --version
ollama list
```

If the model you want is not listed, download it using its exact Ollama model name, for example:

```powershell
ollama pull <model-name>
```

In the terminal you will use to start Uvicorn, set `OLLAMA_MODEL` to an exact name shown by `ollama list`. For example:

```powershell
$env:OLLAMA_MODEL = "<model-name>"
```

The environment variable must be set in the same terminal before starting Uvicorn. For a slow CPU-only computer, you can increase the request timeout (the default is 300 seconds):

```powershell
$env:OLLAMA_TIMEOUT_SECONDS = "600"
```

Ollama must be running locally and available at `http://localhost:11434` for the application to generate answers.

## Start the API

In the project-root terminal, with `.venv` active and any Ollama environment variables set, run:

```powershell
python -m uvicorn app.main:app --reload
```

Keep this terminal open while using the API. Uvicorn reloads the app when code files change. Open these addresses in a browser:

- `http://127.0.0.1:8000/docs` — interactive API documentation and request form
- `http://127.0.0.1:8000/health` — API status, passage count, and whether answer generation is configured

The project currently uses the Swagger API page; it does not include a separate chat interface.

## Ask a question

On `/docs`, expand **POST `/ask`**, click **Try it out**, enter a question and `top_k`, then click **Execute**. `top_k` controls how many passages are retrieved; it must be from 1 to 5 and defaults to 3. For questions that require evidence from multiple sections, start with 3.

Example request:

```json
{
  "question": "Ce tipuri de burse poate acorda UTCN din fonduri de la bugetul de stat?",
  "top_k": 3
}
```

The JSON response contains:

- `answer` — a generated Romanian answer or retrieved passage text;
- `citations` — source filename, passage ID, excerpt, and relevance score for each result;
- `answer_mode` — usually `generated` when Ollama wrote an answer, or `retrieval_only` when the selected passage is returned directly.

`POST /ask` accepts a question of 3–500 characters and an optional `top_k` from 1–5. You can also call it from PowerShell while Uvicorn is running:

```powershell
$body = @{
    question = "Care sunt lunile semestrului I și ale semestrului II pentru acordarea burselor?"
    top_k = 3
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/ask" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

## Add or update documents

Put `.md` files in `data/documents/`. The app reads these files at startup, splits their contents into passages, and builds its TF-IDF index in memory. Restart Uvicorn after adding or changing documents so the index is rebuilt. Citations show the Markdown filename and generated passage ID.

Use documents you are allowed to share. For a portfolio repository, prefer public documents and include a source/attribution note where appropriate. Avoid committing private or sensitive material.

## Evaluate retrieval

`data/evaluation.jsonl` contains retrieval questions with their expected source and evidence phrase. In a **second VS Code terminal**, change to the project root, activate `.venv`, and run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m app.evaluate
```

The script reports Passage Recall@1, @3, and @5. These metrics show how often the labeled evidence passage appears in the first 1, 3, or 5 retrieved results. Keep this evaluation set stable when comparing retrieval changes.

## Evaluate answers

`data/answer_evaluation.jsonl` contains answerable and unanswerable questions, expected facts, and citation evidence. Keep Uvicorn running in the first terminal. From the second terminal, run all cases with:

```powershell
python -m app.evaluate_answers --top-k 3
```

Optional arguments:

```powershell
python -m app.evaluate_answers --top-k 3 --limit 2
python -m app.evaluate_answers --top-k 3 --timeout 600
```

`--limit` runs only the first N rows; `--timeout` sets the per-question HTTP timeout in seconds. Each row makes a real `/ask` request, so with Ollama enabled a full evaluation can take several minutes, especially on CPU.

The answer evaluator uses phrase and citation checks as review flags. It distinguishes retrieval-only fallbacks from generated answers, but it does not judge meaning like a human. It can flag valid paraphrases as `ANSWER_NEEDS_REVIEW`, and a phrase match does not prove that the answer is correct. Manually check that the answer contains the expected facts, that the cited excerpts support those facts, and that unanswerable questions receive a clear abstention rather than an invented answer.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'app'`** — run commands from the `romanian-doc-assistant` project root, not its parent folder.
- **`uvicorn` or `/ask` connection refused** — start Uvicorn in another terminal and leave it running.
- **`ollama` is not recognized** — close and reopen VS Code after installing Ollama, then check `ollama --version`.
- **`answer_mode` is `retrieval_only`** — check that `OLLAMA_MODEL` is set in the terminal that launched Uvicorn, that Ollama is running, and that the model name exactly matches `ollama list`. Check the Uvicorn terminal for timeout or model errors.
- **A relevant passage is missing** — try `top_k: 3` or `5`, inspect all returned citations, and compare the result with the retrieval evaluation before changing chunking or query expansion.

## Project scope and limitations

- FastAPI endpoint for question answering
- Romanian text normalization, query expansion, and TF-IDF passage retrieval
- Citation excerpts with source names and passage IDs
- Optional local answer generation through Ollama
- Retrieved-passage fallback when answer generation is unavailable or generic
- JSONL checklists for retrieval and answer review

This is a portfolio prototype, not an official university service. Verify important information against the cited source document.

Source: UTCN scholarship regulation, [UTCN scholarship regulations](https://utcluj.ro/student/regulamente-studii). The text was transcribed and divided into passages for this independent project; formatting may differ. This project is not affiliated with or endorsed by UTCN.
