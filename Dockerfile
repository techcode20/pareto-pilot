# ParetoPilot production image: frontend build + FastAPI backend.
# Build:  docker build -t pareto-pilot .
# Run:    docker run -p 8000:8000 -e PARETO_OLLAMA_HOST=http://host.docker.internal:11434 pareto-pilot
# (compose deployment with bundled Ollama: see docker-compose.yml / DEPLOYMENT.md)

# ---- Frontend build ----
FROM node:22-slim AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Backend ----
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .
COPY --from=frontend /fe/dist ./frontend/dist

RUN mkdir -p results

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "pp.server"]
