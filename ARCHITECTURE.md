# ParetoPilot — Architecture, Tools & How It Works

Local-first LLM pipeline optimizer and assistant. Everything runs on one
machine through a local Ollama server: models are discovered from that
machine, benchmarked, and routed to per task — nothing leaves localhost
except the optional, user-triggered news fetches.

---

## 1. System context

```
┌──────────────────────── Browser (user machine) ────────────────────────┐
│ React SPA (Ask / Search / Models / Reports)  ── or ──  Streamlit demo  │
│  · buffered fetch  · SSE token streaming  · visitor-Ollama component   │
└───────────────┬────────────────────────────────────────────────────────┘
                │ same-origin HTTP (local/Docker)  ·  visitor loopback (Streamlit Ask)
                ▼
┌──────────────────────── FastAPI backend (pp/api.py) ───────────────────┐
│ /route  /route/stream  /validate  /route/batch                         │
│ /models  /models/refresh  /registry  /circuit-breaker                  │
│ /pipeline/metrics  /pipeline/prometheus  /news/status  /health  /ready │
│ optional API-key auth · per-key user contexts · rate limiting          │
└───────────────┬────────────────────────────────────────────────────────┘
                ▼
┌──────────────── RoutingPipeline (pp/routing_pipeline.py) ──────────────┐
│ classify → route → execute → verify → record outcome (exactly once)    │
│  ├─ extraction: invoice / ticket (few-shot, schema-constrained)        │
│  ├─ chat: general / short_qa (tools + grounded summarisation + news)   │
│  └─ streaming variant of the same path (decision/token/reset/done)     │
└──┬──────────────┬──────────────────┬──────────────────┬────────────────┘
   ▼              ▼                  ▼                  ▼
TaskClassifier  CostAwareRouter   ModelRegistry     Tools (pp/tools.py)
heuristics+LLM  bandit+breaker    Beta stats per    calculator · sandbox │
                +cost proxy       (model, task)     python · file search │
                                                    file reader · web    │
└───────────────────────────────┬────────────────────────────────────────┘
                                ▼
              OllamaRunner → http://<ollama-host>:11434/api/chat
              (streaming or buffered, response cache, warmup/LRU)
                                ▼
              Ollama models on the host machine (any installed models)
```

### Deployment topologies

| Path | Who runs what | Models used | Guide |
|---|---|---|---|
| **Local install** (default) | Each user runs `setup.ps1` + `run.ps1` | Their own local Ollama models | README Quickstart |
| **Docker host** | One machine runs compose (app + Ollama containers), shared via HTTPS link | Host's models, isolated per API key | `DEPLOYMENT.md` |
| **Streamlit demo** | Streamlit Cloud UI; Ask executes in the visitor's browser against their loopback Ollama | Visitor's models (best-effort) + sample benchmark data | `DEPLOYMENT.md` §C |

---

## 2. Frontend (React, `frontend/`)

- **Stack:** React 18 + Vite + Tailwind CSS. Internal tab state (no router):
  `App.jsx` switches `Ask | Search | Models | Reports`.
- **Serving:** built to `frontend/dist/`; FastAPI serves it at `/` and `/ui`
  with `Cache-Control: no-cache` on the HTML (stale hashed assets were the
  original blank-screen bug). In dev, Vite proxies API paths to `:8000`.
- **API client (`src/lib/api.js`):** same-origin `fetch`. `route()` is the
  buffered call; `routeStream()` consumes the SSE endpoint with a
  `ReadableStream` reader and falls back to `/route` on any failure. Sends
  `X-API-Key` from `localStorage` when set.
- **Ask page:** input card (Task / Accuracy / Latency selects, Run-automatically,
  Analyze and run), streamed live answer with cursor, What-happened timeline,
  Result card (fields or prose, Valid badge, tool chips, Copy JSON/answer,
  Run on bigger model), Why-this-model + Other-options sidebar. Chat quality
  displays *measured* values only: last-run faithfulness (summaries), code
  quality (code), benchmark accuracy (extraction), or "— unmeasured".
- **Search page:** accuracy-vs-latency scatter with Pareto frontier and winner
  highlight from `/registry` data. **Models page:** every discovered model,
  measured or not, with a **Discover my models** button (`POST /models/refresh`).
  **Reports page:** routing metrics, per-task **accuracy certification** vs the
  90% target, news-snapshot freshness, and recent runs from `localStorage`.
- **Header:** mockup tabs + live `/health` status pill + API-key popover
  (multi-tenancy entry point; empty key = local single-user mode).

## 3. Backend request lifecycle

`POST /route` (buffered) and `POST /route/stream` (SSE) share one pipeline:

1. **Validate** — empty/whitespace prompt → 422 (also `min_length` on the schema).
2. **Classify** (`task_classifier.py`) — heuristic first (see §4), slow LLM
   classifier only for genuinely ambiguous prompts.
3. **Route** (`router.py` + pipeline override) — pick a model (see §5).
4. **Execute** by task kind:
   - *Extraction* (invoice/ticket documents): schema-constrained call with
     few-shot examples (§6), fields normalized after the call.
   - *Chat* (general/short_qa): deterministic tools first (§7), then the LLM
     with grounded context; summarization/code get extra verification (§8).
5. **Record outcome exactly once** (`_finish_outcome`): metrics, registry
   stats (measured accuracy when available, latency-only for pure chat),
   bandit + circuit-breaker updates, audit entry.
6. **Respond** — buffered JSON `{decision, result}` or SSE events
   `decision → token* → reset? → done`.

## 4. Classification (instruction vs document)

The classifier's job is to never force a document format onto a conversation:

- **Instruction signals win:** explain / write / summarize / translate / code /
  "in short" / "what are the best…" → `general` chat, even if the prompt mentions
  invoices or errors.
- **Extraction intent:** "extract the vendor…" + an invoice-like text → invoice.
- **Raw documents:** invoice requires structural signals (invoice/ref number
  label, total-due label, recognisable date, money amount; ≥3 *and* an actual
  invoice marker) — a finance paragraph with totals/dates alone is chat.
  Tickets require strong incident signals (≥3 keywords + affected/users/server).
- **Questions** (trailing `?`) → chat, unless they arrived as raw documents.
- Keyword fallback needs ≥2 hits; `short_qa` is never auto-selected without a
  context passage (bare questions are general chat). Word-boundary matching
  prevents traps like "extract" inside `invoice_extraction` or "gist" inside
  "Logistics". Complexity (0–1) is computed from length/structure keywords and
  adjusts routing constraints.

## 5. Routing & the registry

**Registry (`model_registry.py`)** keeps per-(model, task) sufficient statistics:

- Accuracy as a **Beta posterior**: `alpha = 1 + Σaccuracy`, `beta = 1 + Σ(1−accuracy)`;
  mean `alpha/(alpha+beta)`, conservative lower bound ≈ mean − 1.96·sd.
  Latency/cost tracked alongside (separate `lat_n` so latency-only chat records
  don't fabricate accuracy). Cross-task transfer blends sparse stats from
  similar tasks (keyword overlap of task descriptions).
- **Discovery:** `sync_from_ollama()` registers *every* model in `ollama list`
  (any name; `:latest` stripped for display), preserving existing stats;
  `reload_stats()` rebuilds stats from the benchmark DB without double-counting.
  Unknown models are never auto-registered from run outcomes.

**Router (`router.py`)** — candidates filtered by effective accuracy/latency
constraints (complexity-adjusted), circuit-breaker-skipped, then scored by
**Thompson sampling** (`score = BetaSample·1000 − cost`, cost = size × latency ×
memory-penalty proxy) with 15% exploration. If nothing meets constraints it
falls back to the most accurate candidate (**flagged**, never silent). For
general/short_qa chat the pipeline additionally applies a **quality gate**:
among chat-capable installed models it picks the best *measured* lower bound
within the latency budget and flags `fallback` until the target is met.

**Optimization loop:** `benchmark.py` evaluates configs (model × shots × schema)
into SQLite → registry reloads them → routing/Search use the Pareto frontier →
live Ask runs keep feeding measured outcomes back. `search.py` performs the
multi-objective evolutionary search offline over the same space (`space.py`).

## 6. Extraction serving

- 5-shot *similar* examples from the task's train split (TF-IDF nearest
  neighbours, `similar.py`) with the **strict** prompt template — measured on
  val-20: 0-shot 75% → 3-shot 90% → **5-shot strict 100%** (gemma-strict-t02).
- Schema-constrained Ollama calls (`format` JSON schema), then deterministic
  normalization: dates → ISO `YYYY-MM-DD`, totals → plain 2-dp decimals
  (`pp/pipeline.py: normalize_invoice_fields`).
- Correctness = all fields present and valid; recorded per run into the registry.

## 7. Tools (`pp/tools.py`) — deterministic, model-independent

| Tool | Trigger | What it does | Safety |
|---|---|---|---|
| **Calculator** | Pure arithmetic / statistics prompt ("calculate 123*45+7", "average of …") | Safe AST evaluation (no `eval`), math funcs/constants whitelist; statistics via `statistics` | Direct answer, LLM bypassed; code fences and function-call syntax excluded |
| **Python runner** | Fenced code block + run/code intent | Isolated subprocess (`python -I`, temp cwd, stdin closed, 10s timeout, output caps) | AST allowlist of imports, banned calls/dunders; guardrail for model code, not a hostile-code boundary |
| **File search** | "search my files/documents/project…" | Keyword scoring over workspace text files (lockfiles/tests excluded), top snippets injected as context | Read-only, size-capped |
| **File reader** | A `.pdf/.docx/.txt/.md/.csv/.json` path named in the prompt | PDF via pypdf, Docx via stdlib zip/XML, text direct; capped excerpt injected as context | Paths must resolve inside workspace/docs roots (traversal refused) |
| **Web search** | News query or explicit web/latest ask (env `PARETO_WEB_SEARCH`, default on) | Live Google News RSS headlines injected as dated context; falls back to saved snapshot | Read-only network fetch, 20s timeout |

Tool outcomes surface in the API (`tools_used`) and as chips in the UI.
Calculator answers short-circuit the LLM (`quality_kind="tool"`, accuracy 1.0);
other tools are grounded context the model must use.

## 8. Grounded generation for summarization & code

Small local models hallucinate and drop facts, so both paths clamp them:

- **Summarize:** key sentences are selected from the source first (greedy
  coverage: numbers ×10, names ×4, unique-fact bonus, ≥90% key-fact coverage
  target), the LLM may only compress *those*, and the output must pass a
  faithfulness gate (zero invented numbers, ≥90% number recall, ≥80% name
  recall, content overlap). Failure → verbatim extractive summary. The final
  **faithfulness score** (number F1 + name recall + content precision) is what
  gets recorded as accuracy.
- **Code:** "code first" system rules, ≥1024-token budget, explicit
  `think=False` for Qwen (thinking otherwise eats the budget), one retry
  keeping the best attempt by **code-quality score** (fenced block + syntax
  parse + structure + completeness). Low scores are flagged, not hidden.

## 9. Streaming

- `OllamaRunner.chat_stream` yields visible deltas as generated, stripping
  `<think>` blocks incrementally (tags split across chunks handled).
- `RoutingPipeline.execute_stream` emits SSE events: `decision` (model picked,
  immediately), `token` deltas, `reset` (retry/fallback replaced the text),
  `done` (final decision + result, identical shape to buffered `/route`).
  Extraction emits `decision → done` only. Outcome recording happens once.
- Frontend `routeStream()` renders tokens live with a cursor and falls back
  to buffered `/route` on any stream failure. Total generation time is the
  same physics; perceived latency is what streaming fixes.

## 10. Multi-tenancy

- Identity = presented `X-API-Key` hashed to a namespace id; no key = the
  original single-user **local** context (backwards compatible).
- Each namespace lazily gets its **own** pipeline + registry (seeded from the
  shared benchmark DB) + router/bandit/circuit state + runner with its own
  cache DB under `results/users/<id>/`. Benchmark reference data (runs table)
  is shared read-only; learned runtime stats and caches are isolated.
- When `PARETO_API_KEY` is configured, all endpoints require a matching key.
  Frontend: header API-key popover writes `localStorage` (`pareto_api_key`),
  attached automatically to every request.

## 11. Streamlit deployment

`streamlit_app.py` embeds the actual built React frontend full-bleed — no
recreated Streamlit UI. `frontend/embed_streamlit.py` copies `frontend/dist`
into `streamlit_components/pareto_app` and injects the Streamlit component
protocol script (componentReady + dynamic frame height) into the copied
`index.html`; re-run it after every frontend build. Inside the component
(served under `/component/`), `frontend/src/lib/api.js` delegates to
`frontend/src/lib/localApi.js` ("local mode", also `?local=1`): execution
runs **in the visitor's browser against their own Ollama** — model discovery
via `/api/tags`, streamed chat, schema mode for invoices/tickets,
calculator/summarize/code handling mirroring the backend semantics — with
registry/news data from the committed sample snapshot
(`frontend/public/sample.json`) and run records in `localStorage`.
`dashboard.py` is a shim forwarding to it, so either main-file choice
serves the same frontend. The superseded `streamlit_components/ollama_chat`
component is kept for reference only. Known constraint: from a public
HTTPS origin, Chrome's Private Network Access rules can block
browser→loopback calls (Ollama answers CORS but not PNA preflights — verified
403), so on Streamlit Cloud Ask shows an error instead of fake results;
over plain HTTP (local Streamlit) or Firefox it connects directly. Full app
deployment: `DEPLOYMENT.md`.

## 12. Data, storage & configuration

| Store | Contents |
|---|---|
| `results/results.sqlite` | Benchmark `runs` (per-config accuracy/latency) + search `candidates` — the shared evidence base |
| `results/cache.sqlite` | Ollama response cache keyed by full payload (per-user subdirs under multi-tenancy) |
| `data/*.jsonl` | Labeled task datasets (train/val/test splits by spec seed) |
| `tasks/*.yaml` | Task specs: description, fields, validators, constraints |
| `data/news_cache.json` | Dated headline snapshot (generated by `fetch_news.py`, gitignored) |
| Browser `localStorage` | Recent Ask runs (Reports history), API key |

Key env vars (`pp/settings.py`, all paths anchored to the repo root):
`PARETO_OLLAMA_HOST`, `PARETO_OLLAMA_TIMEOUT`, `PARETO_OLLAMA_NUM_CTX`,
`PARETO_API_KEY`, `PARETO_RATE_LIMIT`, `PARETO_DEFAULT_MIN_ACCURACY`,
`PARETO_DEFAULT_MAX_LATENCY_S`, `PARETO_WEB_SEARCH`, `PARETO_DOCS_PATH`,
`PARETO_AUDIT_LOG_PATH`, `PARETO_RESULTS_DB_PATH`, `PARETO_CACHE_DB_PATH`.

## 13. Observability & quality gates

- `/health`, `/ready` (Ollama reachability + model list), Prometheus metrics
  (`/pipeline/prometheus` + `/metrics`), per-decision audit entries (hash,
  task, model, estimates, actuals), circuit-breaker state per task.
- Quality gates in CI/local: `pytest` (unit + API integration with fake
  runners), ESLint `--max-warnings 0`, Vite build, HTTP smoke (`smoke.mjs`),
  browser E2E (`e2e.mjs`, Playwright-core + system Edge: drives Ask end-to-end).

## 14. Scripts (offline / research layer)

`benchmark.py` grid evaluation · `search.py` evolutionary Pareto search ·
`compare_seeds.py` evolution-vs-random · `precompute_grid.py` full-grid cache ·
`run_baseline.py` single-config scoring · `run_cascade.py` small→big cascade ·
`optimize_prompt.py` prompt rewriting (M4) · `export.py` winner export with
held-out audit · `fetch_news.py` news snapshot · `setup.ps1`/`run.ps1` install
& launch · `dashboard.py` legacy Streamlit viewer entry (now a shim).

## 15. Known limitations

- **Model ceiling:** certified ≥90% (lower-bound) accuracy needs larger models
  and/or many measured runs; the system tracks and reports this honestly
  instead of claiming it. Extraction serving is currently measured at 100%
  mean on val-20 with 5-shot strict, but lower-bound certification accumulates.
- **Latency:** local CPU inference takes seconds-to-tens-of-seconds for long
  generations; streaming fixes perceived latency, not total time.
- **Multi-tenancy v1:** runtime stats are in-memory per user (lost on restart);
  benchmark DB is shared; single uvicorn worker serializes inference.
- **Browser-direct Ollama** (Streamlit demo) is subject to each visitor's
  browser CORS/PNA behaviour from HTTPS origins.
- **Mobile layout (QA-02)** intentionally untouched.
- News answers are bounded by snapshot freshness; the date is always stated.
