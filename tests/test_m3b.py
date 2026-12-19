import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pp.space import Space
from compare_seeds import run_compare
from test_m3 import ACC, synth

def test_run_compare():
    rows = run_compare(Space(list(ACC)), synth, [0, 1], 15, 5, log=lambda *a, **k: None)
    assert len(rows) == 2 and all(e > 0 and r > 0 for _, e, r in rows)
