"""M4: failure-driven prompt rewriting (+ optional similarity-based few-shot selection).
Example: python optimize_prompt.py --target qwen3-0.6b-q4-t02 --shots 1 --select similar"""
import sys, argparse, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.pipeline import SinglePipeline
from pp.evaluator import evaluate
from pp.rewriter import SEED_RULES, build_template, propose

def run(runner, spec, sp, target, rewriter, shots, select, generations, n_cand, dev_n, val_n, log=print):
    pool = sp["train"][:20]                          # few-shot pool
    dev = sp["train"][20:20 + dev_n]                 # prompt-tuning set: disjoint from the pool and from val
    val = sp["val"][:val_n]
    suffix = "\n/no_think" if "qwen" in target.lower() else ""
    def pipe(rules):
        return SinglePipeline(runner, target, spec, shot_pool=pool, n_shots=shots, use_schema=False,
                              system_template=build_template(rules), user_suffix=suffix, shot_select=select)
    runner.warmup(target)
    best_rules, best = SEED_RULES, evaluate(pipe(SEED_RULES), dev, spec)
    base_dev = best["accuracy"]
    log(f"baseline rules: dev accuracy {base_dev:.0%} ({len(best['failures'])} failures)")
    for g in range(1, generations + 1):
        if not best["failures"]:
            log("no failures left on dev set; stopping"); break
        runner.warmup(rewriter)
        cands = propose(runner, rewriter, best_rules, best["failures"], spec, n_cand, seed0=g * 100)
        runner.warmup(target)
        for i, c in enumerate(cands, 1):
            res = evaluate(pipe(c), dev, spec)
            log(f"[gen {g} cand {i}/{len(cands)}] dev accuracy {res['accuracy']:.0%}")
            if res["accuracy"] > best["accuracy"]:
                best_rules, best = c, res
                log("  -> new best")
    base_val = evaluate(pipe(SEED_RULES), val, spec)
    final_val = evaluate(pipe(best_rules), val, spec)
    return {"target": target, "shots": shots, "select": select, "rules": best_rules,
            "dev_before": base_dev, "dev_after": best["accuracy"],
            "val_before": base_val["accuracy"], "val_before_ci": base_val["ci95"],
            "val_after": final_val["accuracy"], "val_after_ci": final_val["ci95"],
            "latency_after_s": final_val["latency_median_s"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--target", default="qwen3-0.6b-q4-t02")
    ap.add_argument("--rewriter", default="gemma3-1b-t02")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--select", default="random", choices=["random", "similar"])
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--dev-n", type=int, default=12)
    ap.add_argument("--val-n", type=int, default=20)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    runner = OllamaRunner()
    out = run(runner, spec, sp, a.target, a.rewriter, a.shots, a.select, a.generations, a.candidates,
              a.dev_n, a.val_n, log=lambda m: print(m, flush=True))
    print(f"\nvalidation accuracy: {out['val_before']:.0%} -> {out['val_after']:.0%}   "
          f"(dev {out['dev_before']:.0%} -> {out['dev_after']:.0%})   latency {out['latency_after_s']:.2f}s")
    print("best rules:\n" + out["rules"])
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/best_prompt.json").write_text(json.dumps(out, indent=2))
    print("endpoints contacted:", sorted(runner.endpoints))
