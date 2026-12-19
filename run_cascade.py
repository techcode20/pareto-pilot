"""M5: small model vs big model vs cascades, with a confidence-threshold sweep.
The small model's confidence = its lowest token log-probability (needs Ollama >= 0.12.11) plus format checks.
Configs are Genome keys: model|shots|schema(0/1)|prompt|no_think(0/1)
Example: python run_cascade.py"""
import sys, argparse, json, pathlib, statistics
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.space import Genome, build_pipeline
from pp.evaluator import norm
from pp.cascade import confident

THRESHOLDS = [None, -1.0, -0.5, -0.2, -0.1, -0.05, -0.02]    # escalate if min token logprob < threshold

def parse(key):
    m, shots, schema, prompt, nt = key.split("|")
    return Genome(m, int(shots), bool(int(schema)), prompt, bool(int(nt)))

def is_correct(pred, gold, spec):
    return pred is not None and all(f in pred and norm(pred[f]) == norm(gold[f]) for f in spec.output_fields)

def collect(pipe, examples, spec):
    rows = []
    for e in examples:
        pred, meta = pipe.run(e[spec.input_field])
        rows.append({"ok": is_correct(pred, e["label"], spec), "lat": meta["latency_s"],
                     "lp": meta.get("min_logprob"), "fmt": confident(pred, spec), "id": e.get("id")})
    return rows

def sweep(small, big, thresholds=THRESHOLDS):
    n, out = len(small), []
    for t in thresholds:
        esc = [(not s["fmt"]) or (t is not None and s["lp"] is not None and s["lp"] < t) for s in small]
        acc = sum((b["ok"] if x else s["ok"]) for s, b, x in zip(small, big, esc)) / n
        lat = statistics.mean(s["lat"] + (b["lat"] if x else 0.0) for s, b, x in zip(small, big, esc))
        out.append({"threshold": t, "accuracy": acc, "latency": lat, "escalation": sum(esc) / n})
    return out

def run(runner, spec, sp, small_key, big_key, split_name="val", n=30):
    ex = sp[split_name][:n]
    ps = build_pipeline(parse(small_key), runner, spec, sp["train"], logprobs=True)
    pb = build_pipeline(parse(big_key), runner, spec, sp["train"])
    small, big = collect(ps, ex, spec), collect(pb, ex, spec)
    return small, big, sweep(small, big)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--small", default="qwen3-0.6b-q4-t02|1|0|terse|1")
    ap.add_argument("--big", default="gemma-strict-t02|4|0|strict|0")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    runner = OllamaRunner()
    for k in (a.small, a.big): runner.warmup(k.split("|")[0])
    small, big, rows = run(runner, spec, sp, a.small, a.big, "val", a.n)
    n = len(small)
    print(f"\nsmall alone: {sum(r['ok'] for r in small)/n:.0%} accuracy, {statistics.mean(r['lat'] for r in small):.2f}s mean")
    print(f"big alone:   {sum(r['ok'] for r in big)/n:.0%} accuracy, {statistics.mean(r['lat'] for r in big):.2f}s mean")
    lps = [r["lp"] for r in small if r["lp"] is not None]
    if not lps:
        print("\nNo log-probabilities came back: update Ollama (>= 0.12.11) to use the confidence signal.")
    else:
        ok_lp = [r["lp"] for r in small if r["ok"]]; bad = [(r["id"], r["lp"]) for r in small if not r["ok"]]
        print(f"\nsmall model min-logprob: correct answers median {statistics.median(ok_lp):.3f}"
              + (f"; wrong answers {[(i, round(v, 3) if v is not None else None) for i, v in bad]}" if bad else "; no wrong answers"))
    print(f"\n{'escalate if min logprob <':>26} {'accuracy':>9} {'mean latency':>13} {'escalated':>10}")
    for r in rows:
        t = "format check only" if r["threshold"] is None else f"{r['threshold']}"
        print(f"{t:>26} {r['accuracy']:>9.0%} {r['latency']:>12.2f}s {r['escalation']:>10.0%}")
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/cascade.json").write_text(json.dumps({"small": a.small, "big": a.big, "rows": rows}, indent=2))
    print("saved results/cascade.json (shown by the dashboard)")
    print("\nendpoints contacted:", sorted(runner.endpoints))
