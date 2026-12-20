# ParetoPilot

Local-first LLM pipeline optimizer. Everything runs **on your machine** through
[Ollama](https://ollama.com) on localhost — your models, your data, nothing
leaves your computer. ParetoPilot discovers every model you have installed,
benchmarks them, and routes each input to the best fit for your targets
(Pareto-optimal accuracy vs latency vs size), while also answering open-ended
questions, writing code, and summarizing text it can verify against the source.

## Quickstart (Windows)

Prerequisites: **Python 3.12+**, **Node.js 18+** (only for the first frontend
build), and **Ollama running with at least one model pulled**.

```powershell
git clone <this-repo> pareto_pilot
cd pareto_pilot
.\setup.ps1                 # one-time: venv + Python deps + frontend build
ollama pull llama3.2:3b     # example — ANY model you like works; check with: ollama list
.\run.ps1                   # starts the server and opens http://127.0.0.1:8000/
```

Manual equivalent of setup:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend; npm install; npm run build; cd ..
```

Then measure your models so Search/Models and routing have real stats
(auto-discovers **every** model installed in your Ollama):

```powershell
.venv\Scripts\python.exe benchmark.py --limit 8 --shots 0 --schema on
```

Restart the server (or click **Discover my models** on the Models tab) to load
the fresh stats.

> Open the app at **http://127.0.0.1:8000/** — double-clicking the `.html`
> files shows a blank page, because browsers block the JS bundle from `file://`.

### Streamlit demo

The repo also deploys to Streamlit Cloud as a recreation of this UI
(`streamlit_app.py`; the legacy `dashboard.py` entrypoint forwards there too).
Deploy via share.streamlit.io → New app → this repo, branch `main`, main file
`streamlit_app.py`. Ask runs in the visitor's browser against **their own**
Ollama (`127.0.0.1:11434`, streaming — start Ollama first; if the browser
blocks it, restart Ollama with `OLLAMA_ORIGINS=*` set), with a deterministic
demo extractor as fallback. Search/Models/Reports render the committed
sample benchmark data (`data/sample_results.sqlite`). For the full app
(routing, tools, benchmarks, per-user isolation), use the local install above.

### Streamlit demo

The repo also deploys to Streamlit Cloud as a visual recreation of this UI
over committed sample benchmark data (`data/sample_results.sqlite`): Ask
runs in your browser against **your own** Ollama (`127.0.0.1:11434`, streaming),
falling back to a deterministic demo extractor when Ollama isn't reachable.
Deploy via share.streamlit.io → New app → this repo, branch `main`, main file
`streamlit_app.py` (the legacy `dashboard.py` entrypoint forwards there too).
For the full app (routing, tools, benchmarks, per-user isolation), use the
local install above. For hosting a shared instance (Docker + HTTPS), see
[DEPLOYMENT.md](DEPLOYMENT.md).

## What you can do in Ask

- **Ask anything** — questions, explanations, writing, code, translations:
  answered conversationally by a locally installed model.
- **Paste an invoice** → structured `vendor / invoice_number / date / total`.
- **Paste a support ticket** (or select *Task: Ticket urgency*) → `urgency`.
- **Summarize a paragraph** → source-faithful summary (key sentences are
  selected from your text, compressed, and verified — no invented facts).
- **Today's news, offline** → run `python fetch_news.py` once while online to
  save a dated headline snapshot; news questions are then answered offline
  from that snapshot (the answer states its date).

The **Search** tab plots every measured model by accuracy vs latency with the
Pareto frontier; **Models** lists everything installed locally; **Reports**
shows routing metrics, per-task accuracy certification vs your 90% target, and
news-snapshot freshness. Accuracy figures are always *measured* — unmeasured
models show "—" rather than a made-up percentage.

## Use your own local models (nothing is hard-coded)

Any model in your local Ollama (`ollama list`) becomes a candidate
automatically: the API registers every installed model at startup, and
`benchmark.py` / `search.py` auto-discover them when `--models` is not passed.
Pull a new model at any time, then click **Discover my models** (Models tab) —
no restart needed. Ask/Search/Models then optimize among the models *you*
actually have, per task.

## Scripts

| Script | What it does |
|---|---|
| `setup.ps1` | One-time setup: venv + deps + frontend build |
| `run.ps1` | Build if needed, start server, open browser |
| `run_baseline.py` | M1 — score one pipeline: `python run_baseline.py --model <model> --split val --shots 3` |
| `benchmark.py` | M2 — grid -> SQLite (auto-discovers installed models) |
| `report.py` | M2 — print stored results |
| `search.py` | M3 — multi-objective search: `python search.py --budget 20 --baseline` |
| `compare_seeds.py` | M3 — evolution vs random search |
| `precompute_grid.py` | M3 — evaluate whole space (slow, optional) |
| `optimize_prompt.py` | M4 — prompt rewriting |
| `fetch_news.py` | Save a local news snapshot for offline news answers |
| `dashboard.py` | Streamlit viewer for benchmark results |

Tests: `python -m pytest tests` · Frontend checks (in `frontend/`):
`npm run build`, `npm run lint`, `npm run smoke` (smoke needs a running server).

## Troubleshooting

| Symptom | Fix |
|---|---|
| Blank page | Open `http://127.0.0.1:8000/` (not the `.html` file); hard-refresh `Ctrl+Shift+R` |
| "Backend offline" pill | Server isn't running — start it with `.\run.ps1`; check nothing else uses port 8000 |
| No models found | Is Ollama running (`ollama serve`)? Pull a model (`ollama pull llama3.2:3b`), then Models → **Discover my models** |
| Very slow first answer | The model is loading into memory; later answers are faster. Smaller models are quicker |
| `.exe` launchers blocked | Use `python -m ...` forms (e.g. `python -m uvicorn ...`, `python -m pytest tests`) |

## Notes

- Model names must match `ollama list` (the `-t02` variants have temperature 0.2 baked in; bare names resolve to `:latest`).
- Responses are cached in `results/cache.sqlite`; delete it only for fresh timings.
- Qwen3 models always run with thinking disabled for extraction; calls time out after 90 s and count as wrong answers.
- A local model has no live internet: news answers use your saved snapshot (see above) and always state its date.

## License

MIT — see [LICENSE](LICENSE).
