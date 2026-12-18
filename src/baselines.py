"""Classical, non-learned baselines for balanced k-way partitioning."""
import math

import numpy as np

from graphs import bfs_order


def _cap(n, k, eps):
    return math.ceil((1 + eps) * n / k)


def random_balanced(G, k, eps, rng):
    """Shuffle nodes and place each into a random partition that still has room."""
    n = G.number_of_nodes()
    cap = _cap(n, k, eps)
    nodes = list(G.nodes)
    rng.shuffle(nodes)
    loads = np.zeros(k, dtype=int)
    part = {}
    for v in nodes:
        choices = [p for p in range(k) if loads[p] < cap]
        p = int(rng.choice(choices))
        part[v] = p
        loads[p] += 1
    return part


def greedy(G, k, eps, order=None):
    """order: list of nodes to place, default BFS order."""
    """Place nodes in BFS order into the non-full partition holding most of their neighbours."""
    n = G.number_of_nodes()
    cap = _cap(n, k, eps)
    loads = np.zeros(k, dtype=int)
    part = {}
    for v in (order if order is not None else bfs_order(G)):
        counts = np.zeros(k)
        for u in G[v]:
            if u in part:
                counts[part[u]] += 1
        cand = [p for p in range(k) if loads[p] < cap]
        p = max(cand, key=lambda p: (counts[p], -loads[p]))
        part[v] = p
        loads[p] += 1
    return part


def refine(G, k, eps, part, passes=20):
    """Local search: move a node to a partition with more of its neighbours if capacity allows."""
    n = G.number_of_nodes()
    cap = _cap(n, k, eps)
    part = dict(part)
    loads = np.bincount(list(part.values()), minlength=k)
    for _ in range(passes):
        moved = False
        for v in sorted(G.nodes):
            cur = part[v]
            counts = np.zeros(k)
            for u in G[v]:
                counts[part[u]] += 1
            best, best_gain = None, 0
            for p in range(k):
                if p == cur or loads[p] >= cap:
                    continue
                gain = counts[p] - counts[cur]
                if gain > best_gain:
                    best, best_gain = p, gain
            if best is not None:
                part[v] = best
                loads[cur] -= 1
                loads[best] += 1
                moved = True
        if not moved:
            break
    return part


def sequential_fill(G, k, eps, order=None):
    """Diagnostic baseline: place nodes in BFS order (or the given order), filling partition 0 to
    the cap, then partition 1, and so on. Uses no learning and no neighbour information beyond
    the order itself. A barely trained policy that always picks the lowest-index open partition
    produces exactly this assignment."""
    n = G.number_of_nodes()
    cap = _cap(n, k, eps)
    nodes = order if order is not None else bfs_order(G)
    return {v: min(i // cap, k - 1) for i, v in enumerate(nodes)}


def greedy_refine(G, k, eps):
    return refine(G, k, eps, greedy(G, k, eps))
