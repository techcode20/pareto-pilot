"""M7: export the winning pipeline + report its score on the HELD-OUT test split, with an offline audit.
Examples:
  python export.py                                  # winner of the latest search (accuracy >= task minimum)
  python export.py --config "qwen3-0.6b-q4-t02|1|0|terse|1"
  python export.py --cascade --threshold -0.2       # small->big cascade from results/cascade.json"""
import sys, argparse, json, pathlib, shutil, statistics
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import yaml
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.space import Genome, build_pipeline
from pp.pipeline import json_schema
from pp.evaluator import wilson
from pp.audit import NetworkGuard
from pp import dashdata as dd
from pp.store import ResultsStore
from run_cascade import parse, collect, sweep

HERE = pathlib.Path(__file__).resolve().parent

def metrics_from(ok_flags, latencies, escalation=None):
    n = len(ok_flags); k = sum(ok_flags); lo, hi = wilson(k, n)
    return {"n": n, "accuracy": k / n, "ci95": [lo, hi], "latency_mean_s": statistics.mean(latencies),
            "escalation": escalation}

def evaluate_choice(runner, spec, sp, choice, test):
    """choice: {"small": key, "big": key|None, "threshold": float|None}. Returns metrics on `test`."""
    ps = build_pipeline(parse(choice["small"]), runner, spec, sp["train"], logprobs=True)
    if choice.get("big") is None:
        rows = collect(ps, test, spec)
        return metrics_from([r["ok"] for r in rows], [r["lat"] for r in rows])
    pb = build_pipeline(parse(choice["big"]), runner, spec, sp["train"])
    small, big = collect(ps, test, spec), collect(pb, test, spec)
    r = sweep(small, big, [choice["threshold"]])[0]
    flags = [(b["ok"] if (not s["fmt"]) or (choice["threshold"] is not None and s["lp"] is not None
                                            and s["lp"] < choice["threshold"]) else s["ok"]) for s, b in zip(small, big)]
    return metrics_from(flags, [r["latency"]] * len(flags), escalation=r["escalation"]) | {"latency_mean_s": r["latency"]}

def pipeline_cfg(pipe, spec, logprobs=False):
    return {"model": pipe.model, "system_prompt": pipe.messages("")[0]["content"],
            "shots": [{"input": ex[spec.input_field], "output": ex["label"]} for ex in pipe._shots_for("")],
            "use_schema": pipe.use_schema, "schema": json_schema(spec.output_fields),
            "user_suffix": pipe.user_suffix, "logprobs": logprobs}

def build_config(runner, spec, sp, choice, metrics, baseline):
    ps = build_pipeline(parse(choice["small"]), runner, spec, sp["train"])
    pipes = [pipeline_cfg(ps, spec, logprobs=choice.get("big") is not None)]
    cascade = None
    if choice.get("big") is not None:
        pipes.append(pipeline_cfg(build_pipeline(parse(choice["big"]), runner, spec, sp["train"]), spec))
        cascade = {"min_logprob": choice["threshold"]}
    return {"task": {"name": spec.name, "description": spec.description, "input_field": spec.input_field,
                     "output_fields": spec.output_fields, "validators": spec.validators},
            "ollama_host": "http://localhost:11434", "timeout_s": 90, "pipelines": pipes, "cascade": cascade,
            "selected": choice, "test_metrics": metrics, "baseline_test_metrics": baseline}

def report_md(cfg, base_key, audit):
    m, b, ch = cfg["test_metrics"], cfg["baseline_test_metrics"], cfg["selected"]
    f = lambda x: f"{x['accuracy']:.0%} ({x['ci95'][0]:.0%}-{x['ci95'][1]:.0%})"
    kind = "cascade" if ch.get("big") else "single model"
    lines = [f"# ParetoPilot export: {cfg['task']['name']}", "",
             f"Selected pipeline ({kind}): `{ch['small']}`" + (f" -> `{ch['big']}` when min token logprob < {ch['threshold']}" if ch.get("big") else ""),
             f"Baseline (naive default): `{base_key}`", "",
             f"Held-out test set ({m['n']} examples, never used during search):", "",
             "| pipeline | accuracy (95% CI) | mean latency |", "|---|---|---|",
             f"| baseline | {f(b)} | {b['latency_mean_s']:.2f}s |", f"| exported | {f(m)} | {m['latency_mean_s']:.2f}s |", ""]
    if b["latency_mean_s"]:
        lines.append(f"Latency change vs baseline: {1 - m['latency_mean_s'] / b['latency_mean_s']:+.0%} "
                     f"(accuracy {m['accuracy'] - b['accuracy']:+.0%}).")
    if m.get("escalation") is not None: lines.append(f"Cascade escalated {m['escalation']:.0%} of test examples.")
    lines += ["", "## Offline audit", f"- Endpoints contacted: {', '.join(audit['endpoints']) or 'none'}",
              f"- Non-local connection attempts blocked: {len(audit['blocked'])}", "",
              "## Caveats", f"- With only {m['n']} test examples the confidence interval is wide; differences of a few points are not significant.",
              "- The audit is a process-level guard (Python sockets and DNS), not an operating-system firewall.",
              "- Latency excludes model load time and was measured on this machine only.", "",
              "## Use", "```", 'python pipeline.py "your input text"', "```"]
    return "\n".join(lines) + "\n"

def write_export(out, cfg, base_key, audit):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    shutil.copy(HERE / "pp" / "standalone.py", out / "pipeline.py")
    (out / "report.md").write_text(report_md(cfg, base_key, audit), encoding="utf-8")
    return out

def pick_winner(spec):
    db = "results/results.sqlite"
    searches = dd.list_searches(db, spec.name)
    if not searches: raise SystemExit("No search results found. Run: python search.py --budget 12")
    w = dd.winner(dd.load_candidates(db, searches[0]["search_id"]), spec.min_accuracy)
    if w is None: raise SystemExit(f"No candidate reached {spec.min_accuracy:.0%} accuracy in the latest search.")
    return Genome(**w["config"]).key()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--config", help="single pipeline as model|shots|schema|prompt|no_think")
    ap.add_argument("--cascade", action="store_true", help="use small/big from results/cascade.json")
    ap.add_argument("--threshold", type=float, default=-0.2)
    ap.add_argument("--baseline", default="gemma3-1b-t02|0|0|base|0")
    ap.add_argument("--n", type=int, default=0, help="limit test examples (0 = all)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    test = sp["test"][: a.n or None]
    if a.cascade:
        c = json.loads(pathlib.Path("results/cascade.json").read_text())
        choice = {"small": c["small"], "big": c["big"], "threshold": a.threshold}
    else:
        choice = {"small": a.config or pick_winner(spec), "big": None, "threshold": None}
    print("exporting:", choice)
    runner, guard = OllamaRunner(), NetworkGuard()
    with guard:
        for k in {choice["small"], choice.get("big") or choice["small"], a.baseline}: runner.warmup(k.split("|")[0])
        m = evaluate_choice(runner, spec, sp, choice, test)
        b = evaluate_choice(runner, spec, sp, {"small": a.baseline, "big": None, "threshold": None}, test)
    audit = {"endpoints": sorted(runner.endpoints), "blocked": guard.blocked}
    cfg = build_config(runner, spec, sp, choice, m, b)
    out = write_export(a.out or f"export/{spec.name}", cfg, a.baseline, audit)
    print((out / "report.md").read_text())
    print("files written to", out.resolve())
