"""Final evaluation: baseline vs compiled pipeline on the HELD-OUT test split, for every task.
The compiled pipeline is each task's latest search winner (or an explicit config).
Examples:
  python evaluate_all.py
  python evaluate_all.py --tasks tasks/invoice.yaml tasks/tickets.yaml --n 15
  python evaluate_all.py --config invoice_extraction="qwen3-0.6b-q4-t02|1|0|terse|1" """
import sys, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.audit import NetworkGuard
from pp import dashdata as dd
from export import evaluate_choice, pick_winner

DEFAULT_TASKS = ["tasks/invoice.yaml", "tasks/tickets.yaml", "tasks/qa.yaml"]

def run_task(runner, spec_path, baseline, n=0, config=None):
    spec = load_spec(spec_path)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    test = sp["test"][: n or None]
    key = config or pick_winner(spec)
    comp = evaluate_choice(runner, spec, sp, {"small": key, "big": None, "threshold": None}, test)
    base = evaluate_choice(runner, spec, sp, {"small": baseline, "big": None, "threshold": None}, test)
    searches = dd.list_searches("results/results.sqlite", spec.name)
    return {"task": spec.name, "key": key, "baseline": base, "compiled": comp,
            "searched": searches[0]["n"] if searches else None, "n": comp["n"]}

def fmt(m): return f"{m['accuracy']:.0%} ({m['ci95'][0]:.0%}-{m['ci95'][1]:.0%})"

def to_markdown(rows, baseline, audit):
    out = ["# ParetoPilot final evaluation", "", f"Baseline (naive default): `{baseline}`. Held-out test examples only.", "",
           "| task | baseline accuracy | compiled accuracy | baseline latency | compiled latency | speedup | candidates searched |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        b, c = r["baseline"], r["compiled"]
        sp = b["latency_mean_s"] / c["latency_mean_s"] if c["latency_mean_s"] else float("nan")
        out.append(f"| {r['task']} | {fmt(b)} | {fmt(c)} | {b['latency_mean_s']:.2f}s | {c['latency_mean_s']:.2f}s | "
                   f"{sp:.2f}x | {r['searched'] if r['searched'] is not None else 'n/a'} |")
    out += ["", "Compiled pipelines:"] + [f"- {r['task']}: `{r['key']}`" for r in rows]
    out += ["", f"Offline audit: endpoints {', '.join(audit['endpoints'])}; non-local attempts blocked: {len(audit['blocked'])}.", "",
            "Caveats:", f"- Test sets are small ({', '.join(str(r['n']) for r in rows)} examples), so intervals are wide; "
            "gaps of a few points are not significant.",
            "- All three tasks are synthetic. Latency excludes model load time and applies to this machine only."]
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--baseline", default="gemma3-1b-t02|0|0|base|0")
    ap.add_argument("--n", type=int, default=0, help="limit test examples per task (0 = all)")
    ap.add_argument("--config", nargs="*", default=[], help='task_name="model|shots|schema|prompt|no_think"')
    a = ap.parse_args()
    forced = dict(c.split("=", 1) for c in a.config)
    runner, guard, rows = OllamaRunner(), NetworkGuard(), []
    with guard:
        for path in a.tasks:
            name = load_spec(path).name
            try:
                print(f"== {name}", flush=True)
                rows.append(run_task(runner, path, a.baseline, a.n, forced.get(name)))
                r = rows[-1]; print(f"   baseline {fmt(r['baseline'])} -> compiled {fmt(r['compiled'])}", flush=True)
            except SystemExit as e:
                print(f"   skipped {name}: {e}")
    if rows:
        md = to_markdown(rows, a.baseline, {"endpoints": sorted(runner.endpoints), "blocked": guard.blocked})
        pathlib.Path("results").mkdir(exist_ok=True)
        pathlib.Path("results/final_evaluation.md").write_text(md, encoding="utf-8")
        print("\n" + md + "saved results/final_evaluation.md")
