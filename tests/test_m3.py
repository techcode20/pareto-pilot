import sys, pathlib, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from pp.pareto import dominates, pareto_front, hypervolume
from pp.space import Space, Genome
from pp.optimizer import evolve, random_search
from pp.store import ResultsStore

def test_dominates_and_front():
    assert dominates((1.0, 1.0), (0.8, 2.0)) and not dominates((0.8, 1.0), (1.0, 2.0))
    objs = [(0.9, 5.0), (0.8, 2.0), (0.7, 3.0), (0.95, 9.0)]
    assert sorted(pareto_front(objs)) == [0, 1, 3]

def test_hypervolume():
    assert abs(hypervolume([(1.0, 1.0)], 2.0) - 1.0) < 1e-9
    assert abs(hypervolume([(0.8, 0.5), (1.0, 1.0)], 2.0) - 1.4) < 1e-9

ACC = {"m1": .2, "m2": .5, "m3": .7, "m4": .85, "m5": .9}
LAT = {"m1": 1, "m2": 2, "m3": 4, "m4": 8, "m5": 16}
def synth(g):
    acc = ACC[g.model] + 0.03 * min(g.n_shots, 4) + (0.05 if g.use_schema else 0) + (0.04 if g.prompt == "strict" else 0)
    return {"accuracy": min(acc, 1.0), "latency": LAT[g.model] * (1 + 0.1 * g.n_shots), "n": 20, "pruned": False}

def test_budget_and_no_duplicates():
    sp = Space(list(ACC))
    h = evolve(sp, synth, budget=25, pop_size=6, seed=1)
    assert len(h) == 25 and len({x["genome"].key() for x in h}) == 25

def test_evolve_competitive_with_random():
    sp = Space(list(ACC)); ev, rd = [], []
    for seed in range(6):
        he, hr = evolve(sp, synth, 25, 6, seed), random_search(sp, synth, 25, seed)
        ref = 40.0
        ev.append(hypervolume([(x["accuracy"], x["latency"]) for x in he], ref))
        rd.append(hypervolume([(x["accuracy"], x["latency"]) for x in hr], ref))
    print("HV evolve", sum(ev) / 6, "random", sum(rd) / 6)
    assert sum(ev) >= 0.95 * sum(rd)      # small synthetic space: random is already strong; evolve must not be much worse

def test_space_normalizes_non_qwen():
    import random
    sp = Space(["gemma3-1b-t02", "qwen3-0.6b-q4-t02"]); rng = random.Random(0)
    for _ in range(50):
        g = sp.random(rng)
        assert not (g.no_think and "qwen" not in g.model)

def test_candidate_store():
    st = ResultsStore(tempfile.mkdtemp() + "/r.sqlite")
    g = Genome("m1", 2, True, "base")
    st.insert_candidate(7, "evolve", 1, g, {"accuracy": .9, "latency": 1.5, "n": 20, "pruned": False})
    assert st.fetch_candidates()[0]["key"] == g.key()
