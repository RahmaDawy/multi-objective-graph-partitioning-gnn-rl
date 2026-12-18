"""Sequential graph-partitioning environment.

Nodes are visited once each, in a fixed order (BFS by default; degree or random for the
node-order study). At step t the agent places node t
into one of k partitions. A hard load cap (ceil((1+eps) * n / k)) is enforced through an
action mask, so every final assignment is feasible.

Reward (multi-objective, weighted):
  per step : -w_cut * (new cut edges created by this placement) / |E|
  terminal : -w_bal * imbalance, where imbalance = max_load * k / n - 1
The two objectives are also reported separately by evaluate_partition().
"""
import math

import networkx as nx
import numpy as np

from graphs import node_order


class PartitionEnv:
    def __init__(self, G, k, eps=0.05, w_cut=1.0, w_bal=0.5, context=True,
                 nbr_counts=False, order="bfs", order_seed=0):
        self.k = k
        self.eps = eps
        self.w_cut = w_cut
        self.w_bal = w_bal
        self.context = context  # False = ablation: hide the partial assignment and loads
        # Contribution: per node, the fraction of its neighbours already in each partition.
        self.nbr_counts = nbr_counts and context

        self.nodes = node_order(G, order, order_seed)
        pos = {v: i for i, v in enumerate(self.nodes)}
        n = self.n = len(self.nodes)
        self.A = np.zeros((n, n), dtype=np.float32)
        for u, v in G.edges():
            i, j = pos[u], pos[v]
            self.A[i, j] = self.A[j, i] = 1.0
        self.m = int(G.number_of_edges())

        deg = self.A.sum(1)
        self.deg = np.maximum(deg, 1.0)[:, None]
        clust = np.array([nx.clustering(G, v) for v in self.nodes], dtype=np.float32)
        self.static = np.stack([deg / max(deg.max(), 1.0), clust], 1).astype(np.float32)
        self.cap = math.ceil((1 + eps) * n / k)
        self.reset()

    @property
    def feat_dim(self):
        if not self.context:
            return 3
        return 2 * self.k + 5 + (self.k if self.nbr_counts else 0)

    def reset(self):
        self.assign = -np.ones(self.n, dtype=np.int64)
        self.loads = np.zeros(self.k, dtype=np.int64)
        self.t = 0
        self.cut = 0
        return self.obs()

    @property
    def done(self):
        return self.t >= self.n

    def mask(self):
        """Partitions that still have room for the current node."""
        return self.loads < self.cap

    def obs(self):
        n, k = self.n, self.k
        cur = np.zeros((n, 1), dtype=np.float32)
        if self.t < n:
            cur[self.t] = 1.0
        if not self.context:
            return np.concatenate([self.static, cur], 1)
        onehot = np.zeros((n, k), dtype=np.float32)
        assigned = self.assign >= 0
        onehot[np.nonzero(assigned)[0], self.assign[assigned]] = 1.0
        flag = assigned.astype(np.float32)[:, None]
        loads = np.broadcast_to((self.loads / self.cap).astype(np.float32), (n, k))
        prog = np.full((n, 1), self.t / n, dtype=np.float32)
        parts = [self.static, onehot, flag, cur, loads, prog]
        if self.nbr_counts:
            parts.append((self.A @ onehot) / self.deg)
        return np.concatenate(parts, 1).astype(np.float32)

    def greedy_action(self):
        """The action the greedy baseline would take now: the non-full partition holding most of
        the current node's already-placed neighbours (ties: lower load, then lower index).
        Used as the teacher for the imitation warm start."""
        nb = np.nonzero(self.A[self.t])[0]
        pa = self.assign[nb]
        counts = np.bincount(pa[pa >= 0], minlength=self.k)
        cand = [p for p in range(self.k) if self.loads[p] < self.cap]
        return max(cand, key=lambda p: (counts[p], -self.loads[p]))

    def step(self, a):
        assert self.loads[a] < self.cap, "masked action chosen"
        v = self.t
        nb = np.nonzero(self.A[v])[0]
        nb_assigned = self.assign[nb]
        nb_assigned = nb_assigned[nb_assigned >= 0]
        new_cut = int(np.sum(nb_assigned != a))
        self.assign[v] = a
        self.loads[a] += 1
        self.cut += new_cut
        self.t += 1
        reward = -self.w_cut * new_cut / max(self.m, 1)
        if self.done:
            reward -= self.w_bal * self.imbalance()
        return reward, self.done

    def imbalance(self):
        return float(self.loads.max() * self.k / self.n - 1)

    def assignment(self):
        return {self.nodes[i]: int(self.assign[i]) for i in range(self.n)}


def evaluate_partition(G, part, k, eps=0.05):
    """Report both objectives separately, plus feasibility, for any assignment dict."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    cut = sum(1 for u, v in G.edges() if part[u] != part[v])
    loads = np.bincount(list(part.values()), minlength=k)
    cap = math.ceil((1 + eps) * n / k)
    return {
        "cut_ratio": cut / max(m, 1),
        "cut_edges": int(cut),
        "imbalance": float(loads.max() * k / n - 1),
        "feasible": bool(loads.max() <= cap),
    }
