"""M3 acceptance check: evolution vs random search over several seeds, same budget.
Example: python compare_seeds.py --seeds 0 1 2 --budget 20 --pop 6"""
import argparse, statistics, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.pareto import hypervolume
from pp.optimizer import evolve, random_search

def run_compare(space, evaluate, seeds, budget, pop, log=print):
    runs = []
    def cb(tag, seed, total):
        count = [0]
        def f(h):
            count[0] += 1; g = h["genome"]
            log(f"[seed {seed} {tag} {count[0]}/{total}] {g.key()} -> acc {h['accuracy']:.0%} lat {h['latency']:.2f}s", flush=True)
        return f
    for s in seeds:
        he = evolve(space, evaluate, budget, pop, s, cb("evolve", s, budget))
        hr = random_search(space, evaluate, budget, s, cb("random", s, budget))
        runs.append((s, he, hr))
        r0 = max(h["latency"] for h in he + hr) * 1.05
        hv = lambda hist: hypervolume([(h["accuracy"], h["latency"]) for h in hist], r0)
        log(f"== seed {s} done: evolve HV {hv(he):.3f} | random HV {hv(hr):.3f} (interim, per-seed reference)", flush=True)
    all_lat = [h["latency"] for _, he, hr in runs for h in he + hr]
    ref = max(all_lat) * 1.05                      # one shared reference point for every run
    rows = []
    for s, he, hr in runs:
        f = lambda hist: hypervolume([(h["accuracy"], h["latency"]) for h in hist], ref)
        rows.append((s, f(he), f(hr)))
    return rows

if __name__ == "__main__":
    from pp.spec import load_spec
    from pp.data import load_jsonl, split
    from pp.runner import OllamaRunner
    from pp.space import Space
    from benchmark import DEFAULT_MODELS, resolve_models
    from search import make_evaluator
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--models", nargs="+", default=None,
                    help="models to compare over (default: auto-discover every model installed in local Ollama)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--pop", type=int, default=6)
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
    rows = run_compare(Space(models), ev, a.seeds, a.budget, a.pop)
    print(f"\n{'seed':>4} {'evolve HV':>10} {'random HV':>10}  winner")
    for s, e, r in rows:
        print(f"{s:>4} {e:>10.3f} {r:>10.3f}  {'evolve' if e > r else 'random' if r > e else 'tie'}")
    me, mr = statistics.mean(r[1] for r in rows), statistics.mean(r[2] for r in rows)
    print(f"mean {me:>10.3f} {mr:>10.3f}  -> {'evolve ahead' if me > mr else 'random ahead'}")
