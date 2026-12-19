import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.cascade import confident
import run_cascade as rc

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _data():
    spec = load_spec(ROOT / "tasks/invoice.yaml"); ex = load_jsonl(ROOT / spec.data)
    return spec, ex, split(ex, spec.split, spec.seed)

def test_confident():
    spec, _, _ = _data()
    good = {"vendor": "Acme", "invoice_number": "INV-1", "date": "2026-01-02", "total": "10.50"}
    assert confident(good, spec)
    assert not confident({**good, "date": "2 Jan 2026"}, spec)
    assert not confident({**good, "vendor": " "}, spec)
    assert not confident(None, spec)
    assert not confident(good, spec, {"min_logprob": -2.0}, min_lp=-1.0)     # model unsure -> not confident
    assert confident(good, spec, {"min_logprob": -0.1}, min_lp=-1.0)
    assert confident(good, spec, {"min_logprob": None}, min_lp=-1.0)         # no logprobs available -> ignored

class Fake:
    """Small model: every 3rd call answers a WRONG BUT WELL-FORMED total with low confidence. Big model is always right."""
    def __init__(self, ex): self.lookup = {e["text"]: e["label"] for e in ex}; self.i = 0
    def chat(self, model, messages, **kw):
        lab = dict(self.lookup[messages[-1]["content"].replace("\n/no_think", "")])
        small = "qwen" in model
        lp = -0.01
        if small:
            self.i += 1
            if self.i % 3 == 0: lab["total"] = "1.00"; lp = -2.5
        return {"text": json.dumps(lab), "latency_s": 1.0 if small else 3.0, "load_s": 0, "tokens_per_s": 10,
                "output_tokens": 5, "prompt_tokens": 50, "cached": False, "min_logprob": lp if kw.get("logprobs") else None}
    def warmup(self, m): pass

def test_sweep_uses_logprob_to_escalate():
    spec, ex, sp = _data()
    small, big, rows = rc.run(Fake(ex), spec, sp, "qwen3-x|1|0|terse|1", "gemma-x|2|0|strict|0", "val", 15)
    base = rows[0]                                   # format check only: misses well-formed wrong answers
    strict = [r for r in rows if r["threshold"] == -1.0][0]
    assert base["escalation"] == 0 and base["accuracy"] < 1.0
    assert strict["accuracy"] == 1.0 and 0 < strict["escalation"] < 1
    assert strict["latency"] < sum(r["lat"] for r in big) / len(big) + 1.0 + 1e-9    # cheaper than always escalating
