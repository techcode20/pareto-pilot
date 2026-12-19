"""Data layer for the dashboard (pure Python, no Streamlit): load points, frontier, winner, baseline."""
import json, pathlib, sqlite3
from .pareto import pareto_front
from .space import Genome, build_pipeline

def _conn(db):
    c = sqlite3.connect(db); c.row_factory = sqlite3.Row; return c

def _point(label, kind, method, gen, acc, lat, mem, pruned, config):
    return {"label": label, "kind": kind, "method": method, "gen": gen, "accuracy": acc,
            "latency": lat, "mem_mb": mem, "pruned": pruned, "config": config}

def list_searches(db, task=None):
    """Searches in the database; with `task`, only that task's (older untagged searches count as invoice_extraction)."""
    if not pathlib.Path(db).exists(): return []
    where, args = ("WHERE COALESCE(task, 'invoice_extraction') = ?", (task,)) if task else ("", ())
    with _conn(db) as c:
        try:
            return [dict(r) for r in c.execute(
                f"SELECT search_id, MIN(ts) AS started, COUNT(*) AS n FROM candidates {where} "
                "GROUP BY search_id ORDER BY search_id DESC", args)]
        except sqlite3.OperationalError:
            return []

def load_candidates(db, search_id):
    with _conn(db) as c:
        rows = c.execute("SELECT * FROM candidates WHERE search_id=? ORDER BY id", (search_id,)).fetchall()
    return [_point(r["key"], "search", r["method"], r["gen"], r["accuracy"], r["latency_s"], r["mem_mb"],
                   bool(r["pruned"]), json.loads(r["config"])) for r in rows]

def load_benchmarks(db, task=None):
    """Latest benchmark run per (model, shots, schema, n, split)."""
    if not pathlib.Path(db).exists(): return []
    with _conn(db) as c:
        try:
            rows = c.execute("SELECT * FROM runs ORDER BY ts").fetchall()
        except sqlite3.OperationalError:
            return []
    latest = {}
    for r in rows:
        if task and r["task"] != task: continue
        latest[(r["model"], r["n_shots"], r["use_schema"], r["n"], r["split"])] = r
    out = []
    for r in latest.values():
        cfg = {"model": r["model"], "n_shots": r["n_shots"], "use_schema": bool(r["use_schema"]),
               "prompt": "base", "no_think": False}
        out.append(_point(f"{r['model']}|{r['n_shots']}|{int(r['use_schema'])}|bench", "benchmark", "benchmark", 0,
                          r["accuracy"], r["latency_median_s"], r["mem_mb"], False, cfg))
    return out

def load_cascade(path="results/cascade.json"):
    p = pathlib.Path(path)
    if not p.exists(): return []
    d = json.loads(p.read_text())
    out = []
    for r in d["rows"]:
        t = r["threshold"]
        out.append(_point("cascade@" + ("format" if t is None else str(t)), "cascade", "cascade", 0,
                          r["accuracy"], r["latency"], None, False,
                          {"cascade": {"small": d["small"], "big": d["big"], "threshold": t,
                                       "escalation": r["escalation"]}}))
    return out

def frontier(points, x="latency"):
    """Indices (into points) of non-dominated points: accuracy up, x down. Points without x are skipped."""
    ok = [i for i, p in enumerate(points) if p.get(x) is not None]
    objs = [(points[i]["accuracy"], points[i][x]) for i in ok]
    return [ok[j] for j in pareto_front(objs)]

def feasible(p, min_acc, max_lat, max_mem):
    return (not p["pruned"] and p["accuracy"] >= min_acc and p["latency"] <= max_lat
            and (p["mem_mb"] is None or p["mem_mb"] <= max_mem))

def winner(points, min_acc, max_lat=float("inf"), max_mem=float("inf")):
    ok = [p for p in points if feasible(p, min_acc, max_lat, max_mem)]
    return min(ok, key=lambda p: (p["latency"], -p["accuracy"])) if ok else None

def baseline_point(points):
    """The naive default: biggest model, zero shots (falls back to the most accurate 0-shot point)."""
    zero = [p for p in points if "model" in p["config"] and p["config"].get("n_shots") == 0]
    if not zero: return None
    sized = [p for p in zero if p["mem_mb"]]
    return max(sized, key=lambda p: (p["mem_mb"], p["accuracy"])) if sized else max(zero, key=lambda p: p["accuracy"])

def compare(base, win):
    return {"acc_delta": win["accuracy"] - base["accuracy"],
            "speedup": base["latency"] / win["latency"] if win["latency"] else None,
            "latency_saving": 1 - win["latency"] / base["latency"] if base["latency"] else None}

def prompt_preview(config, spec, train, text):
    """Messages the pipeline would send for `text` (no model call)."""
    g = Genome(**{k: config[k] for k in ("model", "n_shots", "use_schema", "prompt", "no_think")})
    return build_pipeline(g, None, spec, train).messages(text)
