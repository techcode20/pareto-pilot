"""M5: cascade = fast model first, escalate to a stronger pipeline when the answer looks unreliable."""
import re

def confident(pred, spec, meta=None, min_lp=None):
    """Confidence signal: valid JSON, every field present and non-empty, and each value passes its
    format validator from the task spec (regex). Cheap: no extra model calls."""
    if not pred:
        return False
    if min_lp is not None and meta and meta.get("min_logprob") is not None and meta["min_logprob"] < min_lp:
        return False          # the model itself was unsure of at least one generated token
    for f in spec.output_fields:
        v = pred.get(f)
        if v is None or not str(v).strip():
            return False
        pat = spec.validators.get(f)
        if pat and not re.search(pat, str(v).strip()):
            return False
    return True

class CascadePipeline:
    def __init__(self, small, big, spec, min_lp=None):
        self.small, self.big, self.spec, self.min_lp = small, big, spec, min_lp
        self.calls = self.escalations = 0

    def run(self, text):
        pred, meta = self.small.run(text)
        self.calls += 1
        if confident(pred, self.spec, meta, self.min_lp):
            return pred, {**meta, "escalated": False}
        self.escalations += 1
        pred2, meta2 = self.big.run(text)
        return pred2, {"latency_s": meta["latency_s"] + meta2["latency_s"],       # both models were used
                       "tokens_per_s": meta2["tokens_per_s"],
                       "output_tokens": meta["output_tokens"] + meta2["output_tokens"],
                       "prompt_tokens": meta["prompt_tokens"] + meta2["prompt_tokens"],
                       "cached": meta["cached"] and meta2["cached"], "escalated": True}

    @property
    def escalation_rate(self):
        return self.escalations / self.calls if self.calls else 0.0

    def describe(self):
        a, b = self.small.describe(), self.big.describe()
        return {"structure": "cascade", "model": f"{a['model']}>{b['model']}", "n_shots": a["n_shots"],
                "use_schema": a["use_schema"]}
