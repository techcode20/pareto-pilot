"""API tests for ParetoPilot production REST layer.
Uses FastAPI TestClient with mocked Ollama runner.
"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient

from pp.api import app
from pp.model_registry import ModelRegistry
from pp.router import CostAwareRouter
from pp.routing_pipeline import RoutingPipeline
from pp.settings import settings
from pp.task_classifier import TaskClassifier


class MockOllamaRunner:
    """Mock Ollama runner for API tests."""

    def __init__(self, examples):
        self.lookup = {e["text"]: e["label"] for e in examples}
        self.calls = []

    def chat(self, model, messages, schema=None, options=None, think=None,
             use_cache=True, logprobs=False, **kw):
        self.calls.append((model, messages[-1]["content"] if messages else ""))
        content = messages[-1]["content"] if messages else ""
        lab = dict(self.lookup.get(content, {"vendor": "Acme", "invoice_number": "INV-1",
                                              "date": "2026-01-02", "total": "10.50"}))
        return {"text": json.dumps(lab), "latency_s": 0.5, "tokens_per_s": 10.0,
                "output_tokens": 5, "prompt_tokens": 20, "cached": False, "min_logprob": -0.01}

    def warmup(self, model):
        pass

    def list_models(self):
        return {"gemma3-1b-t02": 1000000000, "qwen3-0.6b-q4-t02": 600000000}

    def model_memory(self, model):
        return {"size_mb": 1000.0, "vram_mb": 0.0}


def setup_test_pipeline():
    """Create a test pipeline with mocked Ollama."""
    from pp.spec import load_spec
    from pp.data import load_jsonl, split

    ROOT = Path(__file__).resolve().parent.parent
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = MockOllamaRunner(examples)
    registry = ModelRegistry(vram_total_mb=8000.0)
    registry.register_model("gemma3-1b-t02", size_mb=1000.0, vram_mb=1000.0)
    registry.register_model("qwen3-0.6b-q4-t02", size_mb=600.0, vram_mb=600.0)
    registry.register_task_description("invoice_extraction",
                                       "Extract vendor, invoice number, date and total from invoice text")

    # Add enough history for routing
    for _ in range(10):
        registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)

    classifier = TaskClassifier(None, model="gemma3-270m-t02")
    router = CostAwareRouter(registry, classifier, bandit_enabled=False)
    pipeline = RoutingPipeline(
        runner, spec, registry=registry,
        classifier_model="gemma3-270m-t02",
        default_min_accuracy=0.90,
        default_max_latency_s=30.0,
    )
    return pipeline


# Override the app's pipeline for testing
test_pipeline = setup_test_pipeline()


def override_pipeline():
    return test_pipeline


# Patch the app to use our test pipeline
from pp.api import app as api_app

# We need to monkeypatch the app_state
import pp.api as api_module

def test_health_endpoint():
    """Health endpoint should return ok."""
    client = TestClient(api_app)
    # Override the app_state for testing
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_endpoint():
    """Ready endpoint should return ready when Ollama has models."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"


def test_route_endpoint():
    """Route endpoint should return a model decision and prediction."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.post(
        "/route",
        json={
            "prompt": "Invoice from Acme Inc, INV-1042, dated 2026-03-14, total $1,234.50",
            "min_accuracy": 0.90,
            "max_latency_s": 30.0,
            "use_lower_bound": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "prompt" in data
    assert "decision" in data
    assert "result" in data
    assert data["decision"]["model"] is not None
    assert "model" in data["decision"]
    assert "task_category" in data["decision"]
    assert "complexity_score" in data["decision"]


def test_route_empty_prompt_rejected():
    """Empty/whitespace prompts are 422, not a wasted 15s LLM call (QA-05)."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    for payload in ({"prompt": ""}, {"prompt": "   "}):
        response = client.post("/route", json=payload)
        assert response.status_code == 422


def test_route_stream_endpoint():
    """SSE endpoint emits decision/token/done JSON events."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    with client.stream("POST", "/route/stream", json={
            "prompt": "Invoice from Acme Inc, INV-1042, dated 2026-03-14, total $1,234.50",
            "min_accuracy": 0.90, "max_latency_s": 30.0, "use_lower_bound": False}) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    assert events[0]["type"] == "decision"
    assert events[-1]["type"] == "done"
    assert events[-1]["result"]["prediction"]["vendor"] == "Acme"


def test_route_endpoint_requires_api_key():
    """Route endpoint should reject requests without API key when configured."""
    import pp.settings as settings_module
    original_key = settings_module.settings.API_KEY
    settings_module.settings.API_KEY = "test-secret-key"

    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.post(
        "/route",
        json={"prompt": "test prompt", "use_lower_bound": False},
    )
    assert response.status_code == 401

    # Restore
    settings_module.settings.API_KEY = original_key


def test_route_endpoint_with_api_key():
    """Route endpoint should accept requests with valid API key."""
    import pp.settings as settings_module
    original_key = settings_module.settings.API_KEY
    settings_module.settings.API_KEY = "test-secret-key"

    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    # Seed this key's isolated context with the mock pipeline (deterministic).
    uid = api_module._user_id_for_key("test-secret-key")
    api_module.app_state.user_pipelines[uid] = (
        test_pipeline, test_pipeline.registry, test_pipeline.router, test_pipeline.runner)

    response = client.post(
        "/route",
        json={"prompt": "test prompt", "use_lower_bound": False},
        headers={"X-API-Key": "test-secret-key"},
    )
    assert response.status_code == 200

    api_module.app_state.user_pipelines.pop(uid, None)
    # Restore
    settings_module.settings.API_KEY = original_key


def test_per_user_pipeline_isolation():
    """Different API keys get isolated pipelines/stats (multi-tenancy)."""
    p1 = setup_test_pipeline()
    p2 = setup_test_pipeline()
    uid1 = api_module._user_id_for_key("user-one-key")
    uid2 = api_module._user_id_for_key("user-two-key")
    api_module.app_state.user_pipelines[uid1] = (p1, p1.registry, p1.router, p1.runner)
    api_module.app_state.user_pipelines[uid2] = (p2, p2.registry, p2.router, p2.runner)
    try:
        client = TestClient(api_app)
        r = client.post("/route", json={
            "prompt": "Invoice from Acme Inc, INV-1042, dated 2026-03-14, total $1,234.50",
            "min_accuracy": 0.90, "max_latency_s": 30.0, "use_lower_bound": False,
        }, headers={"X-API-Key": "user-one-key"})
        assert r.status_code == 200
        m1 = client.get("/pipeline/metrics", headers={"X-API-Key": "user-one-key"}).json()
        m2 = client.get("/pipeline/metrics", headers={"X-API-Key": "user-two-key"}).json()
        assert m1["decisions_total"] >= 1
        assert m2["decisions_total"] == 0
    finally:
        api_module.app_state.user_pipelines.pop(uid1, None)
        api_module.app_state.user_pipelines.pop(uid2, None)


def test_validate_endpoint():
    """Validate endpoint should return validation results."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.post(
        "/validate",
        json={
            "prompt": "Invoice from Acme Inc, INV-1042, total $1,234.50",
            "gold": {"vendor": "Acme", "invoice_number": "INV-1042",
                     "date": "2026-03-14", "total": "1234.50"},
            "min_accuracy": 0.90,
            "max_latency_s": 30.0,
            "use_lower_bound": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert "correct" in data["result"]
    assert "field_accuracy" in data["result"]


def test_models_endpoint():
    """Models endpoint should list available models."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_registry_endpoint():
    """Registry endpoint should return stats."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/registry")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)


def test_circuit_breaker_endpoint():
    """Circuit breaker endpoint should return state."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/circuit-breaker")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)


def test_pipeline_metrics_endpoint():
    """Pipeline metrics endpoint should return metrics."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/pipeline/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "decisions_total" in data


def test_pipeline_prometheus_endpoint():
    """Prometheus endpoint should return text format metrics."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.get("/pipeline/prometheus")
    assert response.status_code == 200
    assert "pareto_router_decisions_total" in response.text


def test_batch_route_endpoint():
    """Batch route endpoint should handle multiple prompts."""
    client = TestClient(api_app)
    api_module.app_state.runner = MagicMock()
    api_module.app_state.runner.list_models.return_value = {"gemma3-1b-t02": 1000000000}
    api_module.app_state.pipeline = test_pipeline
    api_module.app_state.registry = test_pipeline.registry
    api_module.app_state.router = test_pipeline.router

    response = client.post(
        "/route/batch",
        json={
            "prompts": [
                "Invoice from Acme Inc, total $1,234.50",
                "Ticket: server outage affecting customers",
            ],
            "min_accuracy": 0.90,
            "max_latency_s": 30.0,
            "use_lower_bound": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert len(data["results"]) == 2
