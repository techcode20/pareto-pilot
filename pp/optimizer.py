import random
from dataclasses import replace
from .pareto import non_dominated_sort, crowding

def _objs(cache, keys):
    return [(cache[k][1]["accuracy"], cache[k][1]["latency"]) for k in keys]

def _rank_crowd(cache, keys):
    objs = _objs(cache, keys); rank, crowd = {}, {}
    for r, front in enumerate(non_dominated_sort(objs)):
        cd = crowding(objs, front)
        for i in front: rank[keys[i]], crowd[keys[i]] = r, cd[i]
    return rank, crowd

def _select(cache, keys, size):
    rank, crowd = _rank_crowd(cache, keys)
    return sorted(keys, key=lambda k: (rank[k], -crowd[k]))[:size]

def random_search(space, evaluate, budget, seed=0, on_eval=None):
    rng, cache, hist, tries = random.Random(seed), {}, [], 0
    while len(cache) < budget and tries < budget * 200:
        tries += 1; g = space.random(rng)
        if g.key() in cache: continue
        res = evaluate(g); cache[g.key()] = (g, res)
        hist.append({"genome": g, "gen": 0, **res})
        if on_eval: on_eval(hist[-1])
    return hist

def evolve(space, evaluate, budget, pop_size=6, seed=0, on_eval=None, p_cross=0.7, p_local=0.5):
    """NSGA-II style search: non-dominated sorting + crowding, crossover + mutation, no duplicate evaluations."""
    rng, cache, hist = random.Random(seed), {}, []

    def ev(g, gen):
        res = evaluate(g); cache[g.key()] = (g, res)
        hist.append({"genome": g, "gen": gen, **res})
        if on_eval: on_eval(hist[-1])

    tries = 0
    # stratified start: one random config per model first, so every model gets a look
    for m in rng.sample(space.models, len(space.models)):
        if len(cache) >= min(pop_size, budget): break
        g = space.fix(replace(space.random(rng), model=m))
        if g.key() not in cache: ev(g, 0)
    while len(cache) < min(pop_size, budget) and tries < budget * 200:
        tries += 1; g = space.random(rng)
        if g.key() not in cache: ev(g, 0)
    pop, gen = list(cache), 1
    while len(cache) < budget:
        rank, crowd = _rank_crowd(cache, pop)
        def tournament():
            a, b = rng.choice(pop), rng.choice(pop)
            return cache[a][0] if (rank[a], -crowd[a]) <= (rank[b], -crowd[b]) else cache[b][0]
        new, tries = [], 0
        n_new = min(pop_size, budget - len(cache))
        while len(new) < n_new and tries < 300 * n_new:
            tries += 1
            if rng.random() < p_local:      # exploit: change ONE gene of a Pareto-front member
                front = [k for k in pop if rank[k] == 0]
                child = space.mutate(cache[rng.choice(front)][0], rng, n=1)
            else:                           # explore: NSGA-II tournament + crossover + mutation
                a, b = tournament(), tournament()
                child = space.crossover(a, b, rng) if rng.random() < p_cross else a
                if child == a or rng.random() < 0.6: child = space.mutate(child, rng)
            if child.key() not in cache and all(child.key() != n.key() for n in new): new.append(child)
        if not new: break
        for g in new: ev(g, gen)
        pop = _select(cache, pop + [g.key() for g in new], pop_size)
        gen += 1
    return hist
