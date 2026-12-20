"""FastAPI production API for ParetoPilot real-time routing.

Endpoints:
  GET  /health          - Liveness probe
  GET  /ready           - Readiness probe (checks Ollama connectivity)
  GET  /metrics         - Prometheus metrics
  GET  /models          - List registered models with stats
  GET  /registry        - Full registry export
  GET  /circuit-breaker - Circuit breaker state per task/model
  POST  /route          - Route + execute a single prompt
  POST  /validate       - Route + execute + validate against gold label
  POST  /route/batch    - Route + execute multiple prompts
"""
import asyncio
import hashlib
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from pp.model_registry import ModelRegistry, clean_model_name
from pp.router import CostAwareRouter, RouteDecision
from pp.routing_pipeline import RoutingPipeline
from pp.runner import OllamaRunner
from pp.settings import settings
from pp.task_classifier import TaskClassifier

logger = logging.getLogger("pareto_pilot")

# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address)

# ---------------------------------------------------------------------------
# API key security
# ---------------------------------------------------------------------------
api_key_header = APIKeyHeader(name=settings.API_KEY_NAME, auto_error=False)


def _require_api_key(api_key: str | None):
    if settings.API_KEY and api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


async def verify_api_key(request: Request, api_key: str | None = Depends(api_key_header)):
    _require_api_key(api_key)
    return api_key


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------
class AppState:
    runner: Any = None
    registry: ModelRegistry | None = None
    router: CostAwareRouter | None = None
    pipeline: RoutingPipeline | None = None
    # Per-user contexts (multi-tenancy): user_id -> (pipeline, registry, router, runner).
    # The default/no-key user maps to the fields above (single-user local mode).
    user_pipelines: dict = {}
    _users_lock = threading.Lock()


app_state = AppState()


def _user_id_for_key(api_key: str | None) -> str:
    """Namespace for a request: 'local' without a key, else a stable hash of
    the presented key. Per-user contexts get isolated registry/bandit/cache —
    one user's prompts and learned stats never leak into another's."""
    if not api_key:
        return "local"
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def _make_pipeline(runner, audit_log_path=None, live_path=None):
    """Build (registry, router, pipeline) for one runner: registry synced
    from *this machine's* Ollama models + benchmark DB stats, task
    descriptions registered for cross-task transfer. Live outcomes are
    persisted (results/live_runs.jsonl, or the per-user path) so learned
    per-task routing stats survive server restarts."""
    registry = ModelRegistry(vram_total_mb=settings.VRAM_TOTAL_MB,
                             persist_live=True, live_path=live_path)
    try:
        added = registry.sync_from_ollama(runner.list_models())
        logger.info("Synced %d locally installed Ollama models (%d new)", len(registry.list_models()), len(added))
    except Exception as e:
        logger.warning("Could not seed registry from Ollama: %s", e)

    from pp.spec import load_spec

    tasks_dir = Path(__file__).resolve().parent.parent / "tasks"
    if tasks_dir.exists():
        for spec_file in tasks_dir.glob("*.yaml"):
            try:
                spec = load_spec(spec_file)
                registry.register_task_description(spec.name, spec.description)
            except Exception as e:
                logger.warning("Failed to load task spec %s: %s", spec_file, e)

    router = CostAwareRouter(
        registry,
        circuit_breaker_threshold=settings.CIRCUIT_BREAKER_THRESHOLD,
        circuit_breaker_cooldown=settings.CIRCUIT_BREAKER_COOLDOWN,
        bandit_enabled=settings.BANDIT_ENABLED,
    )
    pipeline = RoutingPipeline(
        runner,
        load_spec(Path(__file__).resolve().parent.parent / "tasks" / "invoice.yaml"),
        registry=registry,
        classifier_model="gemma3-270m-t02",
        default_min_accuracy=settings.DEFAULT_MIN_ACCURACY,
        default_max_latency_s=settings.DEFAULT_MAX_LATENCY_S,
        default_max_cost=settings.DEFAULT_MAX_COST,
        enable_speculative=settings.ENABLE_SPECULATIVE,
        speculative_confidence_threshold=settings.SPECULATIVE_CONFIDENCE_THRESHOLD,
        audit_log_path=audit_log_path,
        max_warm_models=settings.MAX_WARM_MODELS,
        warmup_every_n=settings.WARMUP_EVERY_N,
    )
    return registry, router, pipeline


def _user_context(api_key: str | None):
    """(pipeline, registry, router, runner) for this API key's namespace."""
    uid = _user_id_for_key(api_key)
    if uid == "local":
        return (app_state.pipeline, app_state.registry, app_state.router, app_state.runner)
    with app_state._users_lock:
        ctx = app_state.user_pipelines.get(uid)
        if ctx is None:
            cache_path = str(Path(settings.CACHE_DB_PATH).parent / "users" / uid / "cache.sqlite")
            runner = OllamaRunner(
                host=settings.OLLAMA_HOST,
                cache_path=cache_path,
                timeout=settings.OLLAMA_TIMEOUT,
                num_ctx=settings.OLLAMA_NUM_CTX,
                max_new_tokens=settings.OLLAMA_MAX_NEW_TOKENS,
            )
            registry, router, pipeline = _make_pipeline(
                runner, live_path=str(Path(cache_path).parent / "live_runs.jsonl"))
            ctx = (pipeline, registry, router, runner)
            app_state.user_pipelines[uid] = ctx
        return ctx


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle for the FastAPI app."""
    from pp.runner import OllamaRunner

    logger.info("Starting ParetoPilot API server...")

    # Initialize Ollama runner
    runner = OllamaRunner(
        host=settings.OLLAMA_HOST,
        cache_path=settings.CACHE_DB_PATH,
        timeout=settings.OLLAMA_TIMEOUT,
        num_ctx=settings.OLLAMA_NUM_CTX,
        max_new_tokens=settings.OLLAMA_MAX_NEW_TOKENS,
    )
    app_state.runner = runner

    # Default ("local") user context; per-API-key contexts are built lazily
    # by _user_context with the same recipe (isolated registry/cache).
    registry, router, pipeline = _make_pipeline(
        runner, audit_log_path=settings.AUDIT_LOG_PATH or None)
    app_state.registry = registry
    app_state.router = router
    app_state.pipeline = pipeline

    logger.info("ParetoPilot API server ready")
    yield
    logger.info("Shutting down ParetoPilot API server...")


app = FastAPI(
    title="ParetoPilot API",
    description="Local-first LLM pipeline optimizer for real-time routing",
    version="0.1.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS middleware for frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files (built with Vite)
frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/assets", StaticFiles(directory=str(frontend_dist / "assets")), name="static_assets")


# ---------------------------------------------------------------------------
# Health & readiness
# ---------------------------------------------------------------------------
@app.get("/health", tags=["health"])
async def health():
    return {"status": "ok", "service": "pareto-pilot"}


@app.get("/ready", tags=["health"])
async def ready():
    """Readiness probe: checks that Ollama is reachable."""
    if app_state.runner is None:
        raise HTTPException(status_code=503, detail="Runner not initialized")
    try:
        models = app_state.runner.list_models()
        if not models:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "reason": "No Ollama models installed"},
            )
        return {"status": "ready", "models": list(models.keys())}
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": str(e)},
        )


# ---------------------------------------------------------------------------
# Metrics (Prometheus)
# ---------------------------------------------------------------------------
@app.get("/metrics", tags=["observability"])
async def metrics():
    if not settings.ENABLE_METRICS:
        raise HTTPException(status_code=404, detail="Metrics disabled")
    if app_state.pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return PlainTextResponse(
        content=app_state.pipeline.export_metrics_prometheus(),
        media_type=CONTENT_TYPE_LATEST,
    )


# ---------------------------------------------------------------------------
# Models & registry
# ---------------------------------------------------------------------------
@app.get("/models", tags=["models"])
async def list_models(api_key: str | None = Depends(api_key_header)):
    _require_api_key(api_key)
    _, registry, _, _ = _user_context(api_key)
    if registry is None:
        raise HTTPException(status_code=503, detail="Registry not initialized")
    return registry.list_models()


@app.post("/models/refresh", tags=["models"])
async def refresh_models(api_key: str | None = Depends(api_key_header)):
    """Discover models currently installed in local Ollama and reload benchmark
    stats from the DB — so models pulled/benchmarked after server start show
    up without a restart. Existing per-model stats are preserved."""
    _require_api_key(api_key)
    _, registry, _, runner = _user_context(api_key)
    if registry is None or runner is None:
        raise HTTPException(status_code=503, detail="Registry/runner not initialized")
    try:
        ollama_models = runner.list_models()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {e}")
    added = registry.sync_from_ollama(ollama_models)
    registry.reload_stats()
    return {
        "added": added,
        "ollama_models": sorted(clean_model_name(n) for n in ollama_models),
        "models": registry.list_models(),
    }


@app.get("/registry", tags=["models"])
async def registry_export(api_key: str | None = Depends(api_key_header)):
    _require_api_key(api_key)
    _, registry, _, _ = _user_context(api_key)
    if registry is None:
        raise HTTPException(status_code=503, detail="Registry not initialized")
    return registry.all_stats()


@app.get("/circuit-breaker", tags=["observability"])
async def circuit_breaker_state(task: str | None = None, api_key: str | None = Depends(api_key_header)):
    _require_api_key(api_key)
    _, _, router, _ = _user_context(api_key)
    if router is None:
        raise HTTPException(status_code=503, detail="Router not initialized")
    if task:
        return router.circuit_state(task)
    # Return all tasks
    return {
        task_name: router.circuit_state(task_name)
        for task_name in ["invoice_extraction", "ticket_urgency", "short_qa", "general"]
    }


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------
class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Input text to classify and route")
    task: str | None = Field(None, description="Override task category (bypass classification)")
    min_accuracy: float | None = Field(None, ge=0.0, le=1.0, description="Minimum accuracy")
    max_latency_s: float | None = Field(None, gt=0, description="Max latency seconds")
    max_cost: float | None = Field(None, ge=0, description="Max cost proxy")
    force_model: str | None = Field(None, description="Force a specific model (bypass router)")
    use_lower_bound: bool = Field(True, description="Use Wilson lower bound (conservative)")


class RouteResponse(BaseModel):
    prompt: str
    decision: dict
    result: dict


class ValidateRequest(RouteRequest):
    gold: dict = Field(..., description="Gold label for validation")


class BatchRequest(BaseModel):
    prompts: list[str] = Field(..., description="List of input texts to route")
    task: str | None = None
    min_accuracy: float | None = None
    max_latency_s: float | None = None
    max_cost: float | None = None
    force_model: str | None = None
    use_lower_bound: bool = True


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/route", tags=["routing"], response_model=RouteResponse)
@limiter.limit(settings.RATE_LIMIT)
async def route_prompt(request: Request, body: RouteRequest, api_key: str | None = Depends(verify_api_key)):
    if not body.prompt or not body.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    pipeline = _user_context(api_key)[0]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        pred, decision, meta = pipeline.execute(
            body.prompt,
            min_accuracy=body.min_accuracy,
            max_latency_s=body.max_latency_s,
            max_cost=body.max_cost,
            force_model=body.force_model,
            use_lower_bound=body.use_lower_bound,
            task_override=body.task,
        )
    except Exception as e:
        logger.exception("Routing failed")
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "prompt": body.prompt,
        "decision": {
            "model": decision.model,
            "task_category": decision.task_category,
            "complexity_score": decision.complexity_score,
            "estimated_accuracy": decision.estimated_accuracy,
            "estimated_latency": decision.estimated_latency,
            "estimated_cost": decision.estimated_cost,
            "reason": decision.reason,
            "fallback": decision.fallback,
            "exploration": decision.exploration,
            "candidates_considered": decision.candidates_considered,
            "measured_runs": getattr(decision, "measured_runs", 0),
        },
        "result": {
            "prediction": pred,
            "latency_s": meta["latency_s"],
            "correct": meta.get("correct"),
            "accuracy": meta.get("accuracy"),
            "quality_kind": meta.get("quality_kind"),
            "tools_used": meta.get("tools_used", []),
            "cached": meta.get("cached", False),
            "speculative": meta.get("speculative", False),
            "error": meta.get("error"),
        },
    }


@app.post("/route/stream", tags=["routing"])
@limiter.limit(settings.RATE_LIMIT)
async def route_stream(request: Request, body: RouteRequest, api_key: str | None = Depends(verify_api_key)):
    """SSE token streaming for chat tasks: decision -> token* -> done events.
    Extraction tasks emit decision+done (single structured call)."""
    if not body.prompt or not body.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    pipeline = _user_context(api_key)[0]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    def gen():
        try:
            for event in pipeline.execute_stream(
                    body.prompt,
                    min_accuracy=body.min_accuracy,
                    max_latency_s=body.max_latency_s,
                    max_cost=body.max_cost,
                    force_model=body.force_model,
                    use_lower_bound=body.use_lower_bound,
                    task_override=body.task):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.exception("Streaming route failed")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/validate", tags=["routing"], response_model=RouteResponse)
@limiter.limit(settings.RATE_LIMIT)
async def validate_prompt(request: Request, body: ValidateRequest, api_key: str | None = Depends(verify_api_key)):
    if not body.prompt or not body.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    pipeline = _user_context(api_key)[0]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        pred, decision, meta = pipeline.validate(
            body.prompt,
            body.gold,
            min_accuracy=body.min_accuracy,
            max_latency_s=body.max_latency_s,
            max_cost=body.max_cost,
            force_model=body.force_model,
            use_lower_bound=body.use_lower_bound,
            task_override=body.task,
        )
    except Exception as e:
        logger.exception("Validation failed")
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "prompt": body.prompt,
        "decision": {
            "model": decision.model,
            "task_category": decision.task_category,
            "complexity_score": decision.complexity_score,
            "estimated_accuracy": decision.estimated_accuracy,
            "estimated_latency": decision.estimated_latency,
            "estimated_cost": decision.estimated_cost,
            "reason": decision.reason,
            "fallback": decision.fallback,
            "exploration": decision.exploration,
            "candidates_considered": decision.candidates_considered,
            "measured_runs": getattr(decision, "measured_runs", 0),
        },
        "result": {
            "prediction": pred,
            "latency_s": meta["latency_s"],
            "correct": meta.get("correct"),
            "accuracy": meta.get("accuracy"),
            "quality_kind": meta.get("quality_kind"),
            "tools_used": meta.get("tools_used", []),
            "field_accuracy": meta.get("field_accuracy"),
            "cached": meta.get("cached", False),
            "speculative": meta.get("speculative", False),
            "error": meta.get("error"),
        },
    }


@app.post("/route/batch", tags=["routing"])
@limiter.limit(settings.RATE_LIMIT)
async def route_batch(request: Request, body: BatchRequest, api_key: str | None = Depends(verify_api_key)):
    pipeline = _user_context(api_key)[0]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    results = []
    for prompt in body.prompts:
        if not prompt or not prompt.strip():
            results.append({"prompt": prompt, "error": "prompt must not be empty"})
            continue
        try:
            pred, decision, meta = pipeline.execute(
                prompt,
                min_accuracy=body.min_accuracy,
                max_latency_s=body.max_latency_s,
                max_cost=body.max_cost,
                force_model=body.force_model,
                use_lower_bound=body.use_lower_bound,
                task_override=body.task,
            )
            results.append({
                "prompt": prompt,
                "decision": {
                    "model": decision.model,
                    "task_category": decision.task_category,
                    "complexity_score": decision.complexity_score,
                    "estimated_accuracy": decision.estimated_accuracy,
                    "estimated_latency": decision.estimated_latency,
                    "estimated_cost": decision.estimated_cost,
                    "reason": decision.reason,
                    "fallback": decision.fallback,
                    "measured_runs": getattr(decision, "measured_runs", 0),
                },
                "result": {
                    "prediction": pred,
                    "latency_s": meta["latency_s"],
                    "correct": meta.get("correct"),
                    "accuracy": meta.get("accuracy"),
            "quality_kind": meta.get("quality_kind"),
            "tools_used": meta.get("tools_used", []),
                    "error": meta.get("error"),
                },
            })
        except Exception as e:
            logger.exception("Batch item failed")
            results.append({
                "prompt": prompt,
                "error": str(e),
            })

    return {"results": results}


# ---------------------------------------------------------------------------
# Pipeline metrics
# ---------------------------------------------------------------------------
@app.get("/pipeline/metrics", tags=["observability"])
async def pipeline_metrics(api_key: str | None = Depends(api_key_header)):
    _require_api_key(api_key)
    pipeline = _user_context(api_key)[0]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return pipeline.metrics_summary()


@app.get("/pipeline/prometheus", tags=["observability"])
async def pipeline_prometheus(api_key: str | None = Depends(api_key_header)):
    _require_api_key(api_key)
    pipeline = _user_context(api_key)[0]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return PlainTextResponse(
        content=pipeline.export_metrics_prometheus(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/news/status", tags=["observability"])
async def news_status():
    """Local news snapshot freshness (for offline current-events answers)."""
    from pp.news import DEFAULT_CACHE_PATH, is_stale, load_snapshot, snapshot_age_hours

    snap = load_snapshot(DEFAULT_CACHE_PATH)
    if not snap:
        return {"available": False, "fetched_at": None, "age_hours": None,
                "stale": None, "count": 0, "query": None}
    return {
        "available": True,
        "fetched_at": snap.get("fetched_at"),
        "age_hours": snapshot_age_hours(snap),
        "stale": is_stale(snap),
        "count": len(snap.get("items", [])),
        "query": snap.get("query"),
    }


@app.get("/ui", tags=["ui"], include_in_schema=False)
async def frontend_ui():
    """Serve the built Vite frontend (frontend/dist/index.html)."""
    index_path = Path(__file__).resolve().parent.parent / "frontend" / "dist" / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Frontend not built. Run: cd frontend && npm install && npm run build",
        )
    # no-cache: after a rebuild the hashed asset names change; a cached
    # index.html would reference missing files and render a blank page.
    return FileResponse(
        index_path,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/", include_in_schema=False)
async def root_ui():
    """Serve the frontend at the root URL."""
    return await frontend_ui()


def main():
    """Entry point for `pareto-serve` console script."""
    uvicorn.run(
        "pp.api:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=settings.WORKERS,
        reload=settings.RELOAD,
        log_level="info",
    )


if __name__ == "__main__":
    main()
