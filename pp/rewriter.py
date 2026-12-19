"""Failure-driven prompt rewriting: a local LLM reads failed examples and proposes better rules."""
import json, re

SEED_RULES = ("Rules: copy values exactly as written in the input; normalize only what the task asks "
              "(dates, amounts); never invent values.")
HEAD = "You extract structured data.\nTask: {description}\n"
TAIL = "\nReturn ONLY a JSON object with exactly these keys: {fields}. All values must be strings. No explanation."

def build_template(rules):
    safe = rules.replace("{", "(").replace("}", ")")       # keep str.format() valid
    return HEAD + safe + TAIL

META = ("You improve instructions for a small language model that extracts fields from text.\n"
        "Task: {description}\nCurrent rules:\n{rules}\n\n"
        "The model got these examples WRONG:\n{failures}\n\n"
        "Write improved rules (3 to 6 short lines) that would fix these mistakes. "
        "Be specific about formats. Output ONLY the rules text, nothing else.")

def format_failures(failures, spec, k=4):
    out = []
    for f in failures[:k]:
        out.append(f"Input: {f['input']}\nExpected: {json.dumps(f['gold'])}\nModel answered: {json.dumps(f['pred'])}")
    return "\n---\n".join(out)

def clean(text, limit=900):
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    t = re.sub(r"```\w*", "", t).strip()
    t = re.sub(r"^(improved )?(rules|instructions)\s*:\s*", "", t, flags=re.I)
    return t[:limit].strip()

def propose(runner, model, rules, failures, spec, n=3, seed0=0):
    """Return up to n distinct candidate rule texts."""
    meta = META.format(description=spec.description, rules=rules, failures=format_failures(failures, spec))
    cands = []
    for i in range(n):
        r = runner.chat(model, [{"role": "user", "content": meta}],
                        options={"temperature": 0.9, "seed": seed0 + i, "num_predict": 300})
        c = clean(r["text"])
        if len(c) >= 20 and c != rules and c not in cands:
            cands.append(c)
    return cands
