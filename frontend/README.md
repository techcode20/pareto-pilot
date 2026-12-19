# ParetoPilot

Local-first LLM pipeline optimizer for structured data extraction.

## Overview

ParetoPilot automatically finds the best local AI model (via Ollama) for structured data extraction tasks. Instead of manually testing every model, ParetoPilot systematically searches combinations and finds the Pareto frontier — configurations that are optimal on both accuracy and latency.

## Architecture

- **Backend**: FastAPI (Python)
- **Frontend**: React + Tailwind CSS
- **Models**: Local Ollama models
- **Database**: SQLite for experiment tracking

## Quick Start

### Backend

```bash
# Install dependencies
pip install -r requirements.txt

# Start Ollama
ollama serve
ollama pull gemma3-1b-t02
ollama pull qwen3-0.6b-q4-t02

# Start the API server
python -m pp.server
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### Docker

```bash
docker compose up -d
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `POST /route` | Route and execute a prompt |
| `POST /validate` | Validate against gold label |
| `GET /models` | List registered models |
| `GET /registry` | Full registry export |
| `GET /pipeline/metrics` | Pipeline metrics |
| `GET /pipeline/prometheus` | Prometheus metrics |
| `GET /ui` | Frontend dashboard |

## License

MIT
