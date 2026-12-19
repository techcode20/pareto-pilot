import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.similar import TfidfIndex
from pp.pipeline import SinglePipeline
from pp.rewriter import build_template, clean, propose, SEED_RULES
import optimize_prompt as op

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _data():
    spec = load_spec(ROOT / "tasks/invoice.yaml")
    ex = load_jsonl(ROOT / spec.data)
    return spec, ex, split(ex, spec.split, spec.seed)

def test_similar_prefers_same_layout():
    spec, ex, sp = _data()
    pool = sp["train"]; idx = TfidfIndex([e["text"] for e in pool])
    q = sp["val"][0]["text"]
    top = idx.top_k(q, 1)[0]
    first_line = lambda t: t.split("\n")[0].split()[0]
    shape = lambda t: ("INVOICE" in t, "Grand Total" in t, "Bill from" in t, "Invoice No" in t)
    assert shape(pool[top]["text"]) == shape(q)

def test_similar_pipeline_messages():
    spec, ex, sp = _data()
    p = SinglePipeline(None, "m", spec, shot_pool=sp["train"], n_shots=3, shot_select="similar")
    msgs = p.messages(sp["val"][0]["text"])
    assert len(msgs) == 1 + 3 * 2 + 1 and p.describe()["n_shots"] == 3

def test_template_safe_and_clean():
    t = build_template("Use {braces} and } stray {")
    t.format(description="d", fields="a, b")                 # must not raise
    assert clean("```\nRules: do x\n```").startswith("do x")

class FakeRW:
    def __init__(self): self.calls = 0
    def chat(self, model, messages, **kw):
        self.calls += 1
        return {"text": f"Dates must be ISO format YYYY-MM-DD. Totals have two decimals. variant {self.calls}",
                "latency_s": .1, "tokens_per_s": 1, "output_tokens": 1, "prompt_tokens": 1}
    def warmup(self, m): pass

def test_propose_distinct():
    spec, ex, sp = _data()
    c = propose(FakeRW(), "m", SEED_RULES, [{"input": "x", "gold": {"a": "1"}, "pred": None}], spec, n=3)
    assert len(c) == 3 and len(set(c)) == 3

class FakeTarget(FakeRW):
    """Answers correctly only after a rewrite (rules contain "variant")."""
    def __init__(self, ex): super().__init__(); self.lookup = {e["text"]: e["label"] for e in ex}
    def chat(self, model, messages, **kw):
        if "WRONG" in messages[0]["content"]: return FakeRW.chat(self, model, messages, **kw)
        lab = dict(self.lookup[messages[-1]["content"].replace("\n/no_think", "")])
        if "variant" not in messages[0]["content"]: lab["date"] = "bad"
        return {"text": json.dumps(lab), "latency_s": .1, "tokens_per_s": 1, "output_tokens": 1, "prompt_tokens": 1}

def test_optimize_loop_improves():
    spec, ex, sp = _data()
    out = op.run(FakeTarget(ex), spec, sp, "qwen3-x", "rw", 1, "similar", 1, 2, 8, 8, log=lambda m: None)
    assert out["dev_before"] < out["dev_after"] == 1.0 and out["val_after"] > out["val_before"]
