"""M2: benchmark a grid of configs (models x few-shot x schema) into SQLite.
Example: python benchmark.py --split val --limit 30"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.pipeline import SinglePipeline
from pp.evaluator import evaluate
from pp.store import ResultsStore
from pp import hardware

# Fallback only, used when Ollama discovery returns nothing (e.g. in tests
# with a fake runner). Real runs auto-discover whatever is installed locally.
DEFAULT_MODELS = ["gemma3-270m-t02", "gemma3-1b-t02", "qwen3-0.6b-q4-t02",
                  "qwen3-0.6b-q8-t02", "tiny-json-t02", "gemma-strict-t02"]

def discover_local_models(installed):
    """Cleaned names of every model in {ollama_name: size_bytes}, sorted.

    This is what makes the project work on anyone's machine: benchmark and
    search optimize among the models that user actually has installed.
    """
    from pp.model_registry import clean_model_name
    return sorted({clean_model_name(n) for n in (installed or {})})

def resolve_models(requested, runner):
    """Explicit --models wins; otherwise every locally installed model."""
    if requested:
        return list(requested)
    try:
        discovered = discover_local_models(runner.list_models())
    except Exception:
        discovered = []
    return discovered or list(DEFAULT_MODELS)

def print_table(rows):
    print(f"\n{'model':22} {'shots':>5} {'schema':>6} {'acc':>6} {'json':>6} {'lat(s)':>7} {'tok/s':>6} {'mem MB':>7}")
    for r in rows:
        mem = f"{r['mem_mb']:.0f}" if r["mem_mb"] else "-"
        print(f"{r['model'][:22]:22} {r['n_shots']:>5} {('yes' if r['use_schema'] else 'no'):>6} "
              f"{r['accuracy']:>6.1%} {r['valid_json']:>6.0%} {r['latency_median_s']:>7.2f} "
              f"{r['tokens_per_s']:>6.1f} {mem:>7}")

def run_grid(runner, spec, sp, models, shots_list, schema_list, split_name, store, limit=0, hw=None, installed=None, log=print):
    examples = sp[split_name][: limit or None]
    for model in models:                       # one model at a time: no reload cost between configs
        if installed is not None and model not in installed and f"{model}:latest" not in installed:
            log(f"skip {model}: not installed"); continue
        if hw and installed:
            size = installed.get(model) or installed.get(f"{model}:latest", 0)
            if not hardware.fits(size, hw):
                log(f"skip {model}: does not fit in memory"); continue
        runner.warmup(model)
        for n_shots in shots_list:
            for use_schema in schema_list:
                pipe = SinglePipeline(runner, model, spec, shot_pool=sp["train"], n_shots=n_shots, use_schema=use_schema)
                res = evaluate(pipe, examples, spec)
                store.insert(spec.name, split_name, res, mem=runner.model_memory(model))
                log(f"{model} shots={n_shots} schema={use_schema} acc={res['accuracy']:.1%} lat={res['latency_median_s']:.2f}s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="tasks/invoice.yaml")
    ap.add_argument("--models", nargs="+", default=None,
                    help="models to benchmark (default: auto-discover every model installed in local Ollama)")
    ap.add_argument("--shots", nargs="+", type=int, default=[0, 3])
    ap.add_argument("--schema", nargs="+", default=["on", "off"], choices=["on", "off"])
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    sp = split(load_jsonl(spec.data), spec.split, spec.seed)
    runner, store, hw = OllamaRunner(), ResultsStore(), hardware.profile()
    print("hardware:", hw)
    installed = runner.list_models()
    models = a.models or discover_local_models(installed) or list(DEFAULT_MODELS)
    print(f"models ({len(models)}): {', '.join(models)}")
    run_grid(runner, spec, sp, models, a.shots, [s == "on" for s in a.schema], a.split,
             store, a.limit, hw, installed)
    print_table(store.fetch(spec.name, a.split))
    print("endpoints contacted:", sorted(runner.endpoints))
