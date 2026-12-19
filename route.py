"""CLI: dynamic cost-aware routing for single prompts.
Example:
  python route.py --prompt "Invoice from Acme Inc, INV-1042, dated 2026-03-14, total $1,234.50"
  python route.py --prompt "Server outage in us-east-1 affecting all customers" --task ticket_urgency
  python route.py --interactive  # REPL mode
"""
import argparse, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.runner import OllamaRunner
from pp.model_registry import ModelRegistry
from pp.routing_pipeline import RoutingPipeline


def main():
    ap = argparse.ArgumentParser(description="Route a prompt to the cheapest capable model")
    ap.add_argument("--prompt", help="Input text to classify and route")
    ap.add_argument("--spec", default="tasks/invoice.yaml", help="Task spec YAML")
    ap.add_argument("--task", help="Override task category (bypass classification)")
    ap.add_argument("--min-accuracy", type=float, default=0.90, help="Minimum accuracy")
    ap.add_argument("--max-latency", type=float, default=30.0, help="Max latency seconds")
    ap.add_argument("--max-cost", type=float, default=float("inf"), help="Max cost proxy")
    ap.add_argument("--force-model", help="Force a specific model (bypass router)")
    ap.add_argument("--gold", help="JSON gold label for validation (e.g. '{\"vendor\":\"Acme\"}')")
    ap.add_argument("--interactive", action="store_true", help="REPL mode")
    ap.add_argument("--classifier-model", default="gemma3-270m-t02",
                    help="Small model for task classification")
    a = ap.parse_args()

    spec = load_spec(a.spec)
    runner = OllamaRunner()
    registry = ModelRegistry()
    rp = RoutingPipeline(
        runner, spec, registry=registry,
        classifier_model=a.classifier_model,
        default_min_accuracy=a.min_accuracy,
        default_max_latency_s=a.max_latency,
        default_max_cost=a.max_cost,
    )

    gold = json.loads(a.gold) if a.gold else None

    if a.interactive:
        print("ParetoPilot Routing REPL. Type 'quit' to exit.")
        print(f"Task spec: {spec.name} | Constraints: acc>={a.min_accuracy}, lat<={a.max_latency}s")
        while True:
            try:
                prompt = input("\n> ").strip()
            except EOFError:
                break
            if prompt.lower() in ("quit", "exit", "q"):
                break
            if not prompt:
                continue
            if gold:
                pred, decision, meta = rp.validate(prompt, gold,
                                                   min_accuracy=a.min_accuracy,
                                                   max_latency_s=a.max_latency,
                                                   max_cost=a.max_cost,
                                                   force_model=a.force_model)
            else:
                pred, decision, meta = rp.execute(
                    prompt, min_accuracy=a.min_accuracy,
                    max_latency_s=a.max_latency, max_cost=a.max_cost,
                    force_model=a.force_model,
                )
            print(f"\n  Routed to: {decision.model} ({decision.task_category}, {decision.complexity})")
            print(f"  Reason: {decision.reason}")
            print(f"  Est. cost: {decision.estimated_cost:.1f} | Est. acc: {decision.estimated_accuracy:.1%}")
            print(f"  Actual latency: {meta['latency_s']:.2f}s | Correct: {meta.get('correct')}")
            print(f"  Prediction: {json.dumps(pred)}")
        return

    if not a.prompt:
        ap.error("--prompt required unless --interactive")

    if gold:
        pred, decision, meta = rp.validate(a.prompt, gold,
                                           min_accuracy=a.min_accuracy,
                                           max_latency_s=a.max_latency,
                                           max_cost=a.max_cost,
                                           force_model=a.force_model)
    else:
        pred, decision, meta = rp.execute(
            a.prompt, min_accuracy=a.min_accuracy,
            max_latency_s=a.max_latency, max_cost=a.max_cost,
            force_model=a.force_model,
        )

    print(json.dumps({
        "prompt": a.prompt,
        "decision": {
            "model": decision.model,
            "task_category": decision.task_category,
            "complexity": decision.complexity,
            "estimated_accuracy": decision.estimated_accuracy,
            "estimated_latency": decision.estimated_latency,
            "estimated_cost": decision.estimated_cost,
            "reason": decision.reason,
            "fallback": decision.fallback,
        },
        "result": {
            "prediction": pred,
            "latency_s": meta["latency_s"],
            "correct": meta.get("correct"),
            "cached": meta.get("cached", False),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
