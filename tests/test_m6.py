import sys, pathlib, json, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.space import Genome
from pp.store import ResultsStore
from pp import dashdata as dd

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _db():
    path = tempfile.mkdtemp() + "/r.sqlite"; st = ResultsStore(path)
    for m, shots, acc, lat, mem in [("big", 0, 0.7, 6.0, 900), ("big", 3, 1.0, 9.0, 900), ("small", 1, 0.9, 3.5, 400),
                                    ("small", 3, 0.85, 4.0, 400), ("tiny", 0, 0.3, 3.0, 300)]:
        st.insert_candidate(111, "evolve", 0, Genome(m, shots, False, "base", False),
                            {"accuracy": acc, "latency": lat, "n": 20, "pruned": False, "mem_mb": mem})
    st.insert_candidate(111, "random", 0, Genome("tiny", 5, True, "terse", False),
                        {"accuracy": 0.1, "latency": 3.0, "n": 6, "pruned": True, "mem_mb": 300})
    res = {"pipeline": {"model": "big", "structure": "single", "n_shots": 0, "use_schema": True}, "n": 10, "accuracy": .6,
           "ci95": [.4, .8], "valid_json_rate": 1, "latency_median_s": 6.5, "tokens_per_s_mean": 10, "output_tokens_mean": 5}
    st.insert("invoice_extraction", "val", res, mem={"size_mb": 900, "vram_mb": 0})
    return path

def test_load_and_frontier():
    db = _db()
    assert dd.list_searches(db)[0]["search_id"] == 111
    pts = dd.load_candidates(db, 111)
    assert len(pts) == 6
    fr = {pts[i]["label"] for i in dd.frontier(pts)}
    assert "big|3|0|base|0" in fr and "small|1|0|base|0" in fr and "big|0|0|base|0" not in fr
    assert len(dd.load_benchmarks(db, "invoice_extraction")) == 1

def test_winner_and_baseline():
    pts = dd.load_candidates(_db(), 111)
    w = dd.winner(pts, 0.9)
    assert w["label"] == "small|1|0|base|0"                      # fastest candidate with accuracy >= 90%
    assert dd.winner(pts, 0.9, max_lat=2.0) is None
    assert dd.winner(pts, 0.5, max_mem=350) is None               # memory constraint excludes every feasible point
    assert all(p["label"] != "tiny|5|1|terse|0" for p in [dd.winner(pts, 0.05)])   # pruned points never win
    b = dd.baseline_point(pts)
    assert b["label"] == "big|0|0|base|0"                         # biggest model, zero shots
    c = dd.compare(b, w)
    assert c["acc_delta"] > 0.19 and 1.7 < c["speedup"] < 1.72

def test_cascade_and_preview():
    d = tempfile.mkdtemp(); p = pathlib.Path(d) / "cascade.json"
    p.write_text(json.dumps({"small": "a|1|0|terse|1", "big": "b|4|0|strict|0", "rows": [
        {"threshold": None, "accuracy": .9, "latency": 3.5, "escalation": 0.0},
        {"threshold": -0.2, "accuracy": .97, "latency": 4.4, "escalation": .13}]}))
    pts = dd.load_cascade(str(p))
    assert [x["label"] for x in pts] == ["cascade@format", "cascade@-0.2"]
    spec = load_spec(ROOT / "tasks/invoice.yaml"); sp = split(load_jsonl(ROOT / spec.data), spec.split, spec.seed)
    msgs = dd.prompt_preview({"model": "m", "n_shots": 2, "use_schema": False, "prompt": "strict", "no_think": False},
                             spec, sp["train"], "hello")
    assert len(msgs) == 1 + 4 + 1 and "precise" in msgs[0]["content"]
