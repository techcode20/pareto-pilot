import sys, pathlib, collections
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl
import evaluate_all as ea
from test_tasks import Fake

ROOT = pathlib.Path(__file__).resolve().parent.parent

def test_qa_task():
    spec = load_spec(ROOT / "tasks/qa.yaml"); ex = load_jsonl(ROOT / spec.data)
    assert spec.output_fields == ["answer"] and len(ex) == 100
    assert collections.Counter(e["kind"] for e in ex) == {"city": 25, "job": 25, "year": 25, "who": 25}
    for e in ex:                                                    # the answer is always stated in the context
        assert e["label"]["answer"] in e["text"].split("\nQuestion:")[0]

def test_evaluate_all_with_fake(monkeypatch=None):
    import os; os.chdir(ROOT)
    rows = []
    for path in ("tasks/invoice.yaml", "tasks/tickets.yaml", "tasks/qa.yaml"):
        spec = load_spec(ROOT / path); ex = load_jsonl(ROOT / spec.data)
        rows.append(ea.run_task(Fake(ex), path, "gemma-x|0|0|base|0", n=10, config="gemma-x|2|0|strict|0"))
    assert [r["task"] for r in rows] == ["invoice_extraction", "ticket_urgency", "short_qa"]
    assert all(r["compiled"]["accuracy"] == 1.0 and r["n"] == 10 for r in rows)
    md = ea.to_markdown(rows, "gemma-x|0|0|base|0", {"endpoints": ["http://localhost:11434/api/chat"], "blocked": []})
    assert "short_qa" in md and "blocked: 0" in md and "| task |" in md
