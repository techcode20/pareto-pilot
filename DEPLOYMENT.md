# Deployment Guide

ParetoPilot can be shared three ways. Pick by who should use whose models:

| Path | Link visitors open | Models used | Best for |
|---|---|---|---|
| **A. Docker (full app)** | Your hosted URL | The host machine's Ollama models | Sharing one working instance with anyone |
| **B. Local install** | `http://127.0.0.1:8000` on their own machine | Each user's own Ollama models | "Everyone uses their own models" (see README Quickstart) |
| **C. Streamlit demo** | `*.streamlit.app` | Sample benchmark data + (best-effort) visitor's browser-local Ollama | Public showcase |

---

## A. Docker deployment (recommended for a shared link)

Prerequisites: Docker Engine + Compose v2 on an always-on machine (your PC or a VPS).

```powershell
cp .env.example .env            # set PARETO_API_KEY to a long random secret
docker compose up -d --build    # app (FastAPI + built frontend) on :8000, Ollama internal-only
docker compose exec ollama ollama pull llama3.2:3b   # pull any model(s) you like
curl http://localhost:8000/health
```

Open `http://<host>:8000`. Models are auto-discovered at startup; pull more
later and click **Discover my models** (Models tab) or run
`docker compose exec pareto python benchmark.py --limit 8 --shots 0 --schema on`
to measure them.

**HTTPS (required for a good public experience):** either

- **Caddy profile (needs a domain pointing at this host):** edit `Caddyfile`
  with your domain, then `docker compose --profile tls up -d`; or
- **Cloudflare Tunnel (no domain needed):**
  `cloudflared tunnel --url http://localhost:8000` and share the `trycloudflare.com` URL.

**Security checklist**

- Ollama (11434) is **not published** by the compose file — keep it that way (it has no auth).
- Set `PARETO_API_KEY` in `.env` before exposing publicly. Each distinct key gets an
  isolated workspace (own routing stats, response cache, metrics). Share one key per user/group.
- Prometheus (9091) binds to `127.0.0.1` only. Keep the app port behind the HTTPS proxy/firewall.
- GPU hosts: uncomment the `deploy.resources` block in `docker-compose.yml` under `ollama`.

**Operate:** logs `docker compose logs -f pareto` · update `docker compose up -d --build` ·
brains/data volumes: `ollama-data` (models) and `./results` (stats/cache — back this up).

## B. Local install (each user, own models)

See README Quickstart (`setup.ps1` → `run.ps1`). Everything runs on their machine;
nothing to host. This is the only path where every visitor truly uses *their own* models
with *their own* benchmarks, tools, and files.

## C. Streamlit demo

`streamlit_app.py` embeds the actual built React frontend full-bleed
(`streamlit_components/pareto_app`, refreshed by `frontend/embed_streamlit.py`
after every frontend build) — identical UI/sizing to localhost. In embedded
local mode Ask executes in the visitor's browser against their local Ollama
(`127.0.0.1:11434`) with live streaming; Search/Models/Reports use the
committed sample snapshot (`frontend/public/sample.json`).

Deploy: [share.streamlit.io](https://share.streamlit.io) → New app → repo
`techcode20/pareto-pilot`, branch `main`, main file `streamlit_app.py`
(the legacy `dashboard.py` entrypoint forwards there too).

Known limitation: from an **HTTPS** origin, Chrome's Private Network Access rules
block fetches to loopback Ollama unless Ollama answers the PNA preflight — current
Ollama builds don't, so on the public Streamlit deployment Ask will report
"Ollama not reachable" in Chrome even when Ollama is running locally. Run the same
Streamlit app locally over HTTP (`streamlit run streamlit_app.py` → `http://localhost:8501`)
for live browser-Ollama, or use the Docker/local paths above for a guaranteed-working
shared link. Where Ollama is unreachable, Ask shows an error — no fake/demo results.
