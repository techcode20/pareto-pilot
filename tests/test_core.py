import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import json
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.pipeline import SinglePipeline, parse_json
from pp.evaluator import evaluate, norm, wilson

ROOT = pathlib.Path(__file__).resolve().parent.parent

class FakeRunner:
    """Returns gold labels, corrupting every 4th call."""
    def __init__(self, examples):
        self.lookup = {e["text"]: e["label"] for e in examples}; self.i = 0
    def chat(self, model, messages, schema=None, think=None, **kw):
        self.i += 1
        lab = dict(self.lookup[messages[-1]["content"]])
        if self.i % 4 == 0: lab["total"] = "0.00"
        return {"text": json.dumps(lab), "latency_s": 0.1, "tokens_per_s": 50.0,
                "output_tokens": 20, "prompt_tokens": 100, "cached": False}

def test_norm():
    assert norm("$1,234.5") == norm("1234.50")
    assert norm(" Acme   Ltd ") == norm("acme ltd")
    assert norm("INV-1042") == "inv-1042"
    assert norm("2026-03-14") == "2026-03-14"

def test_parse_json():
    assert parse_json('noise {"a": "1"} tail') == {"a": "1"}
    assert parse_json("no json") is None

def test_split_deterministic():
    spec = load_spec(ROOT / "tasks/invoice.yaml")
    ex = load_jsonl(ROOT / spec.data)
    a, b = split(ex, spec.split, 42), split(ex, spec.split, 42)
    assert a["val"] == b["val"]
    assert len(a["train"]) + len(a["val"]) + len(a["test"]) == len(ex)

def test_end_to_end_with_fake():
    spec = load_spec(ROOT / "tasks/invoice.yaml")
    ex = load_jsonl(ROOT / spec.data)
    sp = split(ex, spec.split, 42)
    pipe = SinglePipeline(FakeRunner(ex), "fake", spec, shot_pool=sp["train"], n_shots=2)
    res = evaluate(pipe, sp["val"], spec)
    assert res["n"] == len(sp["val"]) and 0.7 <= res["accuracy"] <= 0.8
    assert res["field_accuracy"]["vendor"] == 1.0

def test_wilson():
    lo, hi = wilson(27, 30)
    assert lo < 0.9 < hi
