"""Shared pytest fixtures and configuration."""
import json, pathlib, sys, pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pp.spec import load_spec
from pp.data import load_jsonl, split


def pytest_configure(config):
    config.addinivalue_line("markers", "ollama: marks tests that require a running Ollama server")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--ollama"):
        return
    skip_ollama = pytest.mark.skip(reason="need --ollama flag to run tests requiring a local Ollama server")
    for item in items:
        if "ollama" in item.keywords:
            item.add_marker(skip_ollama)


def pytest_addoption(parser):
    parser.addoption("--ollama", action="store_true", default=False, help="run tests requiring Ollama")


@pytest.fixture
def spec_invoice():
    return load_spec(ROOT / "tasks" / "invoice.yaml")


@pytest.fixture
def spec_tickets():
    return load_spec(ROOT / "tasks" / "tickets.yaml")


@pytest.fixture
def examples_invoice(spec_invoice):
    return load_jsonl(ROOT / spec_invoice.data)


@pytest.fixture
def examples_tickets(spec_tickets):
    return load_jsonl(ROOT / spec_tickets.data)


@pytest.fixture
def split_invoice(spec_invoice, examples_invoice):
    return split(examples_invoice, spec_invoice.split, spec_invoice.seed)


@pytest.fixture
def split_tickets(spec_tickets, examples_tickets):
    return split(examples_tickets, spec_tickets.split, spec_tickets.seed)


class FakeRunner:
    """Deterministic fake Ollama runner for tests.

    Returns gold labels by default. Corrupts every 4th call to simulate
    partial failures for testing accuracy/degradation paths.
    """

    def __init__(self, examples):
        self.lookup = {e["text"]: e["label"] for e in examples}
        self.i = 0
        self.calls = []

    def chat(self, model, messages, schema=None, options=None, think=None, use_cache=True, logprobs=False, **kw):
        self.i += 1
        self.calls.append((model, messages[-1]["content"] if messages else ""))
        lab = dict(self.lookup[messages[-1]["content"]])
        if self.i % 4 == 0 and "total" in lab:
            lab["total"] = "0.00"
        return {
            "text": json.dumps(lab),
            "latency_s": 0.1,
            "tokens_per_s": 50.0,
            "output_tokens": 20,
            "prompt_tokens": 100,
            "cached": False,
            "min_logprob": -0.01,
        }

    def warmup(self, model):
        pass

    def list_models(self):
        return {m: 0 for m in self.lookup.keys()}

    def model_memory(self, model):
        return {"size_mb": 500.0, "vram_mb": 0.0}


@pytest.fixture
def fake_runner(examples_invoice):
    return FakeRunner(examples_invoice)


@pytest.fixture
def fake_runner_tickets(examples_tickets):
    return FakeRunner(examples_tickets)


class CascadeFake:
    """Fake for cascade tests: small model fails every 3rd call, big model always correct."""

    def __init__(self, examples):
        self.lookup = {e["text"]: e["label"] for e in examples}
        self.i = 0

    def chat(self, model, messages, **kw):
        self.i += 1
        lab = dict(self.lookup[messages[-1]["content"].replace("\n/no_think", "")])
        small = "qwen" in model
        lp = -0.01
        if small:
            if self.i % 3 == 0:
                lab["total"] = "1.00"
                lp = -2.5
        return {
            "text": json.dumps(lab),
            "latency_s": 1.0 if small else 3.0,
            "load_s": 0,
            "tokens_per_s": 10,
            "output_tokens": 5,
            "prompt_tokens": 50,
            "cached": False,
            "min_logprob": lp,
        }

    def warmup(self, model):
        pass


@pytest.fixture
def cascade_fake(examples_invoice):
    return CascadeFake(examples_invoice)
