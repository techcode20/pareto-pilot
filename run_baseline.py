"""M1: score ONE hardcoded pipeline end to end.
Example: python run_baseline.py --model gemma3-1b-t02 --split val --shots 3"""
import sys, argparse, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.pipeline import SinglePipeline
from pp.evaluator import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default="tasks/invoice.yaml")
ap.add_argument("--model", required=True)
ap.add_argument("--split", default="val", choices=["train", "val", "test"])
ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--no-schema", action="store_true", help="disable Ollama JSON-schema constrained output")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--think-off", action="store_true", help="send think=false (Qwen3: removes reasoning, much faster)")
a = ap.parse_args()

spec = load_spec(a.spec)
sp = split(load_jsonl(spec.data), spec.split, spec.seed)
examples = sp[a.split][: a.limit or None]
runner = OllamaRunner()
runner.warmup(a.model)
pipe = SinglePipeline(runner, a.model, spec, shot_pool=sp["train"], n_shots=a.shots, use_schema=not a.no_schema, think=False if a.think_off else None)
res = evaluate(pipe, examples, spec)

lo, hi = res["ci95"]
print(f"\nmodel={a.model} split={a.split} n={res['n']} shots={a.shots}")
print(f"accuracy          {res['accuracy']:.1%}  (95% CI {lo:.1%}-{hi:.1%})")
print(f"valid JSON        {res['valid_json_rate']:.1%}")
print(f"field accuracy    {json.dumps({k: round(v, 2) for k, v in res['field_accuracy'].items()})}")
print(f"median latency    {res['latency_median_s']:.2f}s   tokens/s {res['tokens_per_s_mean']:.1f}")
print(f"endpoints contacted: {sorted(runner.endpoints)}")
out = pathlib.Path("results"); out.mkdir(exist_ok=True)
(out / f"baseline_{a.model.replace('/', '_').replace(':', '_')}_{a.split}.json").write_text(json.dumps(res, indent=2))
