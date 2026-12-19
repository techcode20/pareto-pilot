"""M3: multi-objective search (accuracy up, latency down) over the pipeline space.
Example: python search.py --budget 20 --baseline"""
import sys, argparse, json, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.evaluator import evaluate as evaluate_pipeline
from pp.space import Space, build_pipeline
from pp.optimizer import evolve, random_search
from pp.pareto import pareto_front, hypervolume
from pp.store import ResultsStore
from benchmark import DEFAULT_MODELS, resolve_models

def make_evaluator(runner, spec, sp, split_name, n, stage1_n, stage1_min):
    examples, state = sp[split_name][:n], {"model": None}
    def evaluate(g):
        if state["model"] != g.model:
            runner.warmup(g.model); state["model"] = g.model
        pipe = build_pipeline(g, runner, spec, sp["train"])
        res = evaluate_pipeline(pipe, examples[:stage1_n], spec)       # cheap first look
        pruned = True
        # Any timed-out call is unreliable: mark pruned so it never reaches the Pareto frontier.
        if res.get("timed_out_count", 0) > 0:
            latency = float(runner.timeout)
            accuracy = 0.0
            pruned = True
        elif res["accuracy"] >= stage1_min and n > stage1_n:
            res = evaluate_pipeline(pipe, examples, spec); pruned = False   # first-stage calls are cached = free
            latency = res["latency_median_s"]
            accuracy = res["accuracy"]
        else:
            latency = res["latency_median_s"]
            accuracy = res["accuracy"]
        mem = runner.model_memory(g.model)
        return {"accuracy": accuracy, "latency": latency, "n": res["n"],
                "pruned": pruned, "mem_mb": (mem or {}).get("size_mb")}
    return evaluate

def summarize(hist, lat_ref, name):
    objs = [(h["accuracy"], h["latency"]) for h in hist]
    front = pareto_front(objs)
    print(f"\n{name}: {len(hist)} candidates, hypervolume {hypervolume(objs, lat_ref):.3f}")
    for i in sorted(front, key=lambda i: objs[i][1]):
        h = hist[i]; g = h["genome"]
        print(f"  acc {h['accuracy']:.1%}  lat {h['latency']:.2f}s  {g.model} shots={g.n_shots} "
              f"schema={int(g.use_schema)} prompt={g.prompt} no_think={int(g.no_think)}"
              f"{'  (stage-1 only)' if h['pruned'] else ''}")
    return front

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--models", nargs="+", default=None,
                    help="models to search over (default: auto-discover every model installed in local Ollama)")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--budget", type=int, default=20, help="number of distinct configs to evaluate")
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-n", type=int, default=20, help="examples per full evaluation")
    ap.add_argument("--stage1-n", type=int, default=6, help="examples in the cheap first stage")
    ap.add_argument("--stage1-min", type=float, default=0.5, help="min stage-1 accuracy to earn a full evaluation")
    ap.add_argument("--baseline", action="store_true", help="also run random search with the same budget")
    a = ap.parse_args()

    spec = load_spec(a.spec)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    runner, store = OllamaRunner(), ResultsStore()
    models = resolve_models(a.models, runner)
    print(f"models ({len(models)}): {', '.join(models)}")
    space = Space(models)
    ev = make_evaluator(runner, spec, sp, a.split, a.eval_n, a.stage1_n, a.stage1_min)
    sid = int(time.time())

    def logger(method):
        def f(h):
            g = h["genome"]
            print(f"[{method} g{h['gen']}] {g.key()} -> acc {h['accuracy']:.1%} lat {h['latency']:.2f}s"
                  f"{' (pruned)' if h['pruned'] else ''}")
            store.insert_candidate(sid, method, h["gen"], g, h, task=spec.name)
        return f

    hist_e = evolve(space, ev, a.budget, a.pop, a.seed, logger("evolve"))
    hist_r = random_search(space, ev, a.budget, a.seed, logger("random")) if a.baseline else []

    lat_ref = max(h["latency"] for h in hist_e + hist_r) * 1.05
    front = summarize(hist_e, lat_ref, "Evolutionary search")
    if hist_r:
        summarize(hist_r, lat_ref, "Random search (baseline)")

    ok = [h for h in hist_e if h["accuracy"] >= spec.min_accuracy and not h["pruned"]]
    print(f"\nTarget: accuracy >= {spec.min_accuracy:.0%}, minimize latency")
    if ok:
        w = min(ok, key=lambda h: h["latency"])
        print("WINNER:", json.dumps(w["genome"].to_dict()), f"acc {w['accuracy']:.1%} lat {w['latency']:.2f}s")
    else:
        print("No candidate reached the target yet. Increase --budget or --eval-n.")
    out = pathlib.Path("results"); out.mkdir(exist_ok=True)
    (out / f"search_{sid}.json").write_text(json.dumps(
        {"search_id": sid, "evolve": [{**h, "genome": h["genome"].to_dict()} for h in hist_e],
         "random": [{**h, "genome": h["genome"].to_dict()} for h in hist_r]}, indent=2))
    print("saved results/results.sqlite (table candidates) and", f"results/search_{sid}.json")
