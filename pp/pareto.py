"""Objectives are (accuracy: maximize, latency: minimize)."""

def dominates(a, b):
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])

def non_dominated_sort(objs):
    """Return fronts (lists of indices), best front first."""
    n, dom_by, count = len(objs), [[] for _ in objs], [0] * len(objs)
    for i in range(n):
        for j in range(n):
            if i != j and dominates(objs[i], objs[j]): dom_by[i].append(j)
            elif i != j and dominates(objs[j], objs[i]): count[i] += 1
    fronts, cur = [], [i for i in range(n) if count[i] == 0]
    while cur:
        fronts.append(cur); nxt = []
        for i in cur:
            for j in dom_by[i]:
                count[j] -= 1
                if count[j] == 0: nxt.append(j)
        cur = nxt
    return fronts

def pareto_front(objs):
    return non_dominated_sort(objs)[0] if objs else []

def crowding(objs, front):
    d = {i: 0.0 for i in front}
    for m in range(2):
        order = sorted(front, key=lambda i: objs[i][m])
        lo, hi = objs[order[0]][m], objs[order[-1]][m]
        d[order[0]] = d[order[-1]] = float("inf")
        if hi > lo:
            for k in range(1, len(order) - 1):
                d[order[k]] += (objs[order[k + 1]][m] - objs[order[k - 1]][m]) / (hi - lo)
    return d

def hypervolume(objs, lat_ref):
    """Area dominated by the points against the reference point (accuracy 0, latency lat_ref). Higher is better."""
    pts = sorted((lat_ref - l, a) for a, l in objs if l < lat_ref)      # x = latency headroom, y = accuracy
    suffix = [0.0] * (len(pts) + 1)
    for i in range(len(pts) - 1, -1, -1):
        suffix[i] = max(suffix[i + 1], pts[i][1])
    area, prev_x = 0.0, 0.0
    for i, (x, _) in enumerate(pts):
        area += (x - prev_x) * suffix[i]
        prev_x = x
    return area
