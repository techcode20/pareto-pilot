import sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.store import ResultsStore
from pp import hardware
from benchmark import run_grid
from test_core import FakeRunner

ROOT = pathlib.Path(__file__).resolve().parent.parent

class FakeRunner2(FakeRunner):
    def warmup(self, model): pass
    def model_memory(self, model): return {"size_mb": 500.0, "vram_mb": 0.0}

def test_grid_to_sqlite():
    spec = load_spec(ROOT / "tasks/invoice.yaml")
    ex = load_jsonl(ROOT / spec.data); sp = split(ex, spec.split, spec.seed)
    store = ResultsStore(tempfile.mkdtemp() + "/r.sqlite")
    installed = {"a:latest": 5e8, "b:latest": 5e8, "huge:latest": 1e13}
    hw = {"ram_free_mb": 8000, "vram_total_mb": None}
    run_grid(FakeRunner2(ex), spec, sp, ["a", "b", "huge", "missing"], [0, 3], [True, False],
             "val", store, hw=hw, installed=installed, log=lambda *_: None)
    rows = store.fetch(spec.name, "val")
    assert len(rows) == 8                      # 2 models x 2 shots x 2 schema; huge+missing skipped
    assert rows[0]["mem_mb"] == 500.0

def test_fits():
    assert hardware.fits(5e8, {"ram_free_mb": 4000})
    assert not hardware.fits(5e9, {"ram_free_mb": 4000})
