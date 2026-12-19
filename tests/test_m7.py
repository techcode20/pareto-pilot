import sys, pathlib, json, socket, tempfile, importlib.util, threading
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.audit import NetworkGuard
import export as ex
from test_m5 import Fake

ROOT = pathlib.Path(__file__).resolve().parent.parent

def _data():
    spec = load_spec(ROOT / "tasks/invoice.yaml"); e = load_jsonl(ROOT / spec.data)
    return spec, e, split(e, spec.split, spec.seed)

def test_audit_blocks_remote_allows_local():
    """NetworkGuard helpers must classify local vs remote hosts correctly."""
    from pp.audit import is_local, _is_ip, NetworkGuard

    assert is_local("127.0.0.1") and is_local("localhost") and is_local("::1")
    assert not is_local("8.8.8.8") and not is_local("example.com")
    assert _is_ip("8.8.8.8") and not _is_ip("example.com")

    # Guard records blocked/allowed hosts without throwing
    g = NetworkGuard()
    g._check("127.0.0.1")
    g._check("localhost")
    assert g.local == {"127.0.0.1", "localhost"}
    try:
        g._check("8.8.8.8")
    except ConnectionRefusedError:
        pass
    assert "8.8.8.8" in g.blocked

def _export(choice):
    spec, e, sp = _data(); r = Fake(e)
    test = sp["test"][:10]
    m = ex.evaluate_choice(r, spec, sp, choice, test)
    b = ex.evaluate_choice(r, spec, sp, {"small": "gemma-x|0|0|base|0", "big": None, "threshold": None}, test)
    cfg = ex.build_config(r, spec, sp, choice, m, b)
    out = ex.write_export(tempfile.mkdtemp() + "/exp", cfg, "gemma-x|0|0|base|0", {"endpoints": ["http://localhost:11434/api/chat"], "blocked": []})
    return spec, e, out, m, b

def test_export_single_and_report():
    spec, e, out, m, b = _export({"small": "gemma-x|2|0|strict|0", "big": None, "threshold": None})
    for f in ("config.json", "config.yaml", "pipeline.py", "report.md"): assert (out / f).exists()
    rep = (out / "report.md").read_text()
    assert "Held-out test set (10 examples" in rep and "Non-local connection attempts blocked: 0" in rep
    cfg = json.loads((out / "config.json").read_text())
    assert len(cfg["pipelines"]) == 1 and len(cfg["pipelines"][0]["shots"]) == 2 and cfg["cascade"] is None

def _load(out):
    spec = importlib.util.spec_from_file_location("exported_pipeline", out / "pipeline.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_standalone_pipeline_and_cascade():
    spec, e, out, m, b = _export({"small": "qwen3-x|1|0|terse|1", "big": "gemma-x|3|0|strict|0", "threshold": -1.0})
    cfg = json.loads((out / "config.json").read_text())
    assert len(cfg["pipelines"]) == 2 and cfg["cascade"]["min_logprob"] == -1.0 and cfg["pipelines"][0]["user_suffix"] == "\n/no_think"
    mod = _load(out); real_chat = mod._chat; lookup = {x["text"]: x["label"] for x in e}; calls = {"n": 0}
    def fake_chat(model, messages, schema=None, logprobs=False):
        lab = dict(lookup[messages[-1]["content"].replace("\n/no_think", "")])
        if "qwen" in model: calls["n"] += 1
        if "qwen" in model and calls["n"] % 2 == 1: lab["total"] = "1.00"; return json.dumps(lab), -3.0   # unsure + wrong
        return json.dumps(lab), -0.01
    mod._chat = fake_chat
    text = e[0]["text"]
    pred, info = mod.extract(text)
    assert info["escalated"] and pred == e[0]["label"]              # low confidence -> big model fixed it
    pred, info = mod.extract(text)
    assert not info["escalated"] and pred == e[0]["label"]
    try:
        mod.CFG["ollama_host"] = "http://example.com:11434"; real_chat("m", [])
        raise AssertionError("remote host must be refused")
    except RuntimeError: pass
