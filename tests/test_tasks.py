import sys, pathlib, json, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.pipeline import SinglePipeline
from pp.evaluator import evaluate
from pp.cascade import confident
from pp.store import ResultsStore
from pp.space import Genome
from pp import dashdata as dd
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

def test_ticket_task_loads_and_is_balanced():
    spec = load_spec(ROOT / "tasks/tickets.yaml"); ex = load_jsonl(ROOT / spec.data)
    assert spec.output_fields == ["urgency"] and len(ex) == 100
    counts = collections.Counter(e["label"]["urgency"] for e in ex)
    assert set(counts) == {"low", "medium", "high", "critical"} and min(counts.values()) == 25
    sp = split(ex, spec.split, spec.seed)
    assert {c for e in sp["test"] for c in [e["label"]["urgency"]]} >= {"low", "critical"}
    assert confident({"urgency": "high"}, spec) and not confident({"urgency": "urgent"}, spec)

class Fake:
    def __init__(self, ex): self.lookup = {e["text"]: e["label"] for e in ex}
    def chat(self, model, messages, **kw):
        return {"text": json.dumps(self.lookup[messages[-1]["content"]]), "latency_s": .1, "tokens_per_s": 1,
                "output_tokens": 3, "prompt_tokens": 40, "cached": False}

def test_pipeline_runs_on_ticket_task():
    spec = load_spec(ROOT / "tasks/tickets.yaml"); ex = load_jsonl(ROOT / spec.data); sp = split(ex, spec.split, spec.seed)
    pipe = SinglePipeline(Fake(ex), "m", spec, shot_pool=sp["train"], n_shots=3)
    res = evaluate(pipe, sp["val"], spec)
    assert res["accuracy"] >= 0.99 and list(res["field_accuracy"]) == ["urgency"]
    assert "urgency" in pipe.messages("x")[0]["content"]

def test_searches_are_separated_by_task():
    db = tempfile.mkdtemp() + "/r.sqlite"; st = ResultsStore(db)
    r = {"accuracy": .9, "latency": 3.0, "n": 10, "pruned": False, "mem_mb": 400}
    st.insert_candidate(1, "evolve", 0, Genome("m", 1, False, "base", False), r, task="ticket_urgency")
    st.insert_candidate(2, "evolve", 0, Genome("m", 1, False, "base", False), r)               # older, untagged search
    assert [s["search_id"] for s in dd.list_searches(db, "ticket_urgency")] == [1]
    assert [s["search_id"] for s in dd.list_searches(db, "invoice_extraction")] == [2]
    assert len(dd.list_searches(db)) == 2
