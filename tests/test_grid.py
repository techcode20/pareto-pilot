import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from pp.space import Space
from precompute_grid import all_genomes

def test_grid_size():
    gs = all_genomes(Space(["gemma3-1b-t02", "qwen3-0.6b-q4-t02"]))
    assert len(gs) == 2 * 7 * 2 * 3
    assert all(g.no_think for g in gs if "qwen" in g.model) and not any(g.no_think for g in gs if "gemma" in g.model)
