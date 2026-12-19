"""M8: additional coverage for cache, cascade, dashdata edge cases, spec validation."""
import json, pathlib, sqlite3, tempfile
import pytest
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.cascade import CascadePipeline, confident
from pp import dashdata as dd
from pp.space import Genome, build_pipeline
from pp.store import ResultsStore
from pp.evaluator import evaluate
from conftest import FakeRunner


ROOT = pathlib.Path(__file__).resolve().parent.parent


class HTTPFakeRunner:
    """Fake OllamaRunner that records calls and returns canned responses for cache tests."""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []
        self.db = None

    def chat(self, model, messages, schema=None, options=None, think=None, use_cache=True, logprobs=False, **kw):
        self.calls.append((model, json.dumps(messages, sort_keys=True)))
        key = json.dumps({"model": model, "messages": messages, "stream": False,
                          "keep_alive": "10m", "format": schema, "options": options or {},
                          "think": think, "logprobs": logprobs}, sort_keys=True)
        if key in self.responses:
            return dict(self.responses[key])
        return {"text": '{"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}',
                "latency_s": 0.5, "tokens_per_s": 10.0, "output_tokens": 5, "prompt_tokens": 20,
                "cached": False}

    def warmup(self, model):
        pass

    def list_models(self):
        return {}

    def model_memory(self, model):
        return {"size_mb": 500.0, "vram_mb": 0.0}


def test_split_tiny_dataset_raises():
    """split() must raise on datasets too small for the requested fractions."""
    examples = [{"text": "doc 0", "label": {"x": "0"}}]  # 1 example can't make 3 splits
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    with pytest.raises(ValueError):
        split(examples, spec.split, spec.seed)


def test_split_tiny_dataset_min_one():
    """split() guarantees at least one example per split when possible."""
    examples = [{"text": f"doc {i}", "label": {"x": str(i)}} for i in range(5)]
    result = split(examples, {"train": 0.4, "val": 0.3, "test": 0.3}, seed=42)
    assert len(result["train"]) >= 1
    assert len(result["val"]) >= 1
    assert len(result["test"]) >= 1
    assert len(result["train"]) + len(result["val"]) + len(result["test"]) == 5


def test_spec_invalid_regex_raises():
    """load_spec must raise on invalid validator regexes."""
    bad = tempfile.mkdtemp() + "/bad.yaml"
    pathlib.Path(bad).write_text("""
name: bad_task
description: test
data: data/invoice.jsonl
input_field: text
output_fields: [vendor]
constraints:
  min_accuracy: 0.9
split: {train: 0.4, val: 0.3, test: 0.3}
seed: 42
validators:
  vendor: "[invalid"
""")
    with pytest.raises(ValueError, match="invalid validator regex"):
        load_spec(bad)


def test_spec_valid_regex_loads():
    """load_spec accepts valid validator regexes."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    assert "vendor" in spec.validators
    assert "date" in spec.validators


def test_confident_with_compiled_validators():
    """confident() works with string validators from spec (not pre-compiled)."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    good = {"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}
    assert confident(good, spec)
    assert not confident({**good, "date": "2 Jan 2026"}, spec)
    assert not confident(None, spec)


def test_cascade_pipeline_escalation():
    """CascadePipeline escalates to big model when small model fails format check."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    # Small pipeline always returns malformed JSON; big pipeline always correct
    class SmallBad:
        def run(self, text):
            return None, {"latency_s": 0.5, "tokens_per_s": 10, "output_tokens": 1,
                          "prompt_tokens": 10, "cached": False}
        def describe(self):
            return {"model": "small", "n_shots": 0, "use_schema": False}

    class BigGood:
        def run(self, text):
            return {"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}, \
                   {"latency_s": 2.0, "tokens_per_s": 10, "output_tokens": 5, "prompt_tokens": 20,
                    "cached": False}
        def describe(self):
            return {"model": "big", "n_shots": 0, "use_schema": False}

    cascade = CascadePipeline(SmallBad(), BigGood(), spec)
    pred, meta = cascade.run("some invoice text")
    assert pred == {"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}
    assert meta["escalated"] is True
    assert cascade.escalation_rate == 1.0


def test_cascade_pipeline_no_escalation_when_confident():
    """CascadePipeline does not escalate when small model is confident."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")

    class SmallGood:
        def run(self, text):
            return {"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}, \
                   {"latency_s": 0.5, "tokens_per_s": 10, "output_tokens": 5, "prompt_tokens": 10,
                    "cached": False}
        def describe(self):
            return {"model": "small", "n_shots": 0, "use_schema": False}

    class BigGood:
        def run(self, text):
            return {"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}, \
                   {"latency_s": 2.0, "tokens_per_s": 10, "output_tokens": 5, "prompt_tokens": 20,
                    "cached": False}
        def describe(self):
            return {"model": "big", "n_shots": 0, "use_schema": False}

    cascade = CascadePipeline(SmallGood(), BigGood(), spec)
    pred, meta = cascade.run("some invoice text")
    assert meta["escalated"] is False
    assert cascade.escalation_rate == 0.0


def test_dashdata_empty_points():
    """dashdata functions handle empty points lists."""
    assert dd.frontier([]) == []
    assert dd.winner([], min_acc=0.5) is None
    assert dd.baseline_point([]) is None


def test_dashdata_all_pruned():
    """dashdata.winner excludes pruned points; frontier includes them (dominance only)."""
    pts = [{"label": "a", "accuracy": 0.9, "latency": 1.0, "mem_mb": 100, "pruned": True,
            "config": {"model": "m"}}]
    assert dd.winner(pts, min_acc=0.5) is None
    # frontier is about dominance, not pruning: a point with latency is still on the frontier
    assert dd.frontier(pts) == [0]


def test_dashdata_tie_in_latency():
    """dashdata.winner breaks latency ties by higher accuracy."""
    pts = [
        {"label": "a", "accuracy": 0.8, "latency": 2.0, "mem_mb": 100, "pruned": False,
         "config": {"model": "m"}},
        {"label": "b", "accuracy": 0.9, "latency": 2.0, "mem_mb": 100, "pruned": False,
         "config": {"model": "m"}},
    ]
    w = dd.winner(pts, min_acc=0.5)
    assert w["label"] == "b"  # higher accuracy wins the tie


def test_dashdata_feasible_excludes_pruned():
    """feasible() returns False for pruned points."""
    p = {"label": "a", "accuracy": 1.0, "latency": 1.0, "mem_mb": 100, "pruned": True,
         "config": {"model": "m"}}
    assert dd.feasible(p, min_acc=0.5, max_lat=10.0, max_mem=1000) is False


def test_evaluator_timed_out_count():
    """evaluate() counts timed-out calls."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)[:3]

    class TimedOutRunner:
        def chat(self, model, messages, **kw):
            return {"text": "", "latency_s": 90.0, "tokens_per_s": 0, "output_tokens": 0,
                    "prompt_tokens": 0, "cached": False, "timed_out": True}
        def warmup(self, model): pass

    from pp.pipeline import SinglePipeline
    pipe = SinglePipeline(TimedOutRunner(), "m", spec, shot_pool=[], n_shots=0)
    res = evaluate(pipe, examples, spec)
    assert res["timed_out_count"] == 3
    assert res["accuracy"] == 0.0

