"""Evaluate EVERY config in the search space once (resumable: finished model calls are cached).
After this, compare_seeds.py runs in seconds for any number of seeds.
Example: python precompute_grid.py --models gemma3-1b-t02 gemma-strict-t02 qwen3-0.6b-q4-t02 qwen3-0.6b-q8-t02"""
import sys, argparse, json, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.space import Space, Genome

def all_genomes(space):
    seen = {}
    for m in space.models:                      # grouped by model: no reload cost between configs
        for shots in range(space.max_shots + 1):
            for schema in (False, True):
                for p in space.prompts:
                    g = space.fix(Genome(m, shots, schema, p))
                    seen.setdefault(g.key(), g)
    return list(seen.values())

if __name__ == "__main__":
    from pp.spec import load_spec
    from pp.data import load_jsonl, split
    from pp.runner import OllamaRunner
    from benchmark import DEFAULT_MODELS, resolve_models
    from search import make_evaluator
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--models", nargs="+", default=None,
                    help="models to evaluate (default: auto-discover every model installed in local Ollama)")
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--stage1-n", type=int, default=6)
    ap.add_argument("--stage1-min", type=float, default=0.5)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    runner = OllamaRunner()
    models = resolve_models(a.models, runner)
    print(f"models ({len(models)}): {', '.join(models)}")
    ev = make_evaluator(runner, spec, sp, "val", a.eval_n, a.stage1_n, a.stage1_min)
    a.models = models
    gs = all_genomes(Space(models))
    out = pathlib.Path("results/grid.jsonl"); out.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with open(out, "a") as f:
        for i, g in enumerate(gs, 1):
            r = ev(g)
            f.write(json.dumps({"key": g.key(), **r}) + "\n"); f.flush()
            el = time.time() - t0
            print(f"[{i}/{len(gs)}] {g.key()} -> acc {r['accuracy']:.0%} lat {r['latency']:.2f}s  "
                  f"(elapsed {el/60:.0f} min, ~{el/i*(len(gs)-i)/60:.0f} min left)", flush=True)
    print("grid complete. Now run: python compare_seeds.py --seeds 0 1 2 3 4 5 6 7 8 9 --budget 20 --pop 6 --models " + " ".join(a.models))
