import math, re, statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

NUM_RE = re.compile(r"^[^\d\-]*(-?[\d,]+(?:\.\d+)?)\s*$")

def norm(v):
    s = re.sub(r"\s+", " ", str(v).strip().lower())
    m = NUM_RE.match(s)
    if m and re.search(r"\d", s) and not re.search(r"[a-z]{2,}.*\d.*[a-z]", s):
        # numeric-looking values (amounts) compare by value, e.g. "$1,234.5" == "1234.50"
        try:
            if re.fullmatch(r"[^\d\-]*-?[\d,]+(\.\d+)?", s) and "-" not in s[1:]:
                return f"{float(m.group(1).replace(',', '')):.2f}"
        except ValueError:
            pass
    return s

def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for an accuracy of k/n."""
    if n == 0: return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def evaluate(pipeline, examples, spec, max_workers=1):
    fields = spec.output_fields
    per, failures = [], []
    timed_out_count = 0

    def _run_one(ex):
        pred, meta = pipeline.run(ex[spec.input_field])
        gold = ex["label"]
        ok_fields = {f: (pred is not None and f in pred and norm(pred[f]) == norm(gold[f])) for f in fields}
        correct = all(ok_fields.values())
        return {
            "correct": correct, "valid_json": pred is not None, "fields": ok_fields,
            "latency_s": meta["latency_s"], "tokens_per_s": meta["tokens_per_s"],
            "output_tokens": meta["output_tokens"], "prompt_tokens": meta["prompt_tokens"],
            "timed_out": meta.get("timed_out", False),
            "id": ex.get("id"), "input": ex[spec.input_field], "gold": gold, "pred": pred,
        }

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_one, ex) for ex in examples]
            for f in as_completed(futures):
                r = f.result()
                if r["timed_out"]:
                    timed_out_count += 1
                per.append({k: r[k] for k in ("correct", "valid_json", "fields", "latency_s",
                                               "tokens_per_s", "output_tokens", "prompt_tokens")})
                if not r["correct"]:
                    failures.append({"id": r["id"], "input": r["input"], "gold": r["gold"], "pred": r["pred"]})
    else:
        for ex in examples:
            r = _run_one(ex)
            if r["timed_out"]:
                timed_out_count += 1
            per.append({k: r[k] for k in ("correct", "valid_json", "fields", "latency_s",
                                          "tokens_per_s", "output_tokens", "prompt_tokens")})
            if not r["correct"]:
                failures.append({"id": r["id"], "input": r["input"], "gold": r["gold"], "pred": r["pred"]})
    n = len(per); k = sum(p["correct"] for p in per)
    lo, hi = wilson(k, n)
    return {
        "pipeline": pipeline.describe(), "n": n, "accuracy": k / n if n else 0.0,
        "ci95": [lo, hi],
        "field_accuracy": {f: sum(p["fields"][f] for p in per) / n for f in fields} if n else {},
        "valid_json_rate": sum(p["valid_json"] for p in per) / n if n else 0.0,
        "latency_median_s": statistics.median(p["latency_s"] for p in per) if n else 0.0,
        "tokens_per_s_mean": statistics.mean([min(p["tokens_per_s"], 1000.0) if p["tokens_per_s"] < 1000 else 0.0 for p in per]) if n else 0.0,
        "output_tokens_mean": statistics.mean(p["output_tokens"] for p in per) if n else 0.0,
        "timed_out_count": timed_out_count,
        "failures": failures,
    }
