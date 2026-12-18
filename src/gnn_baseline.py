"""GNN-based non-RL baseline: unsupervised, transductive graph partitioning.

A GraphSAGE encoder maps each node to a soft assignment over k partitions (softmax).
It is optimised directly on each test graph with a modularity objective plus a
collapse regulariser that discourages all nodes landing in one partition (the
regulariser follows DMoN: Tsitsulin et al., 2023). There is no reinforcement
learning and no training set, so there is no train/test leakage.

After optimisation the soft assignment is converted to a hard one with the same
load cap used by every other method: nodes are placed in order of confidence, each
into its most likely partition that still has room.
"""
import math

import networkx as nx
import numpy as np
import torch
import torch.nn as nn


class SAGEPartitioner(nn.Module):
    def __init__(self, feat_dim, k, hidden=64, layers=2):
        super().__init__()
        self.inp = nn.Linear(feat_dim, hidden)
        self.self_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.nbr_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.out = nn.Linear(hidden, k)

    def forward(self, X, A_mean):
        H = torch.relu(self.inp(X))
        for s, nb in zip(self.self_lin, self.nbr_lin):
            H = torch.relu(s(H) + nb(A_mean @ H))
        return self.out(H)


def capped_assignment(P, cap):
    """Hard assignment from soft probabilities P (n x k), respecting a per-partition cap."""
    n, k = P.shape
    loads = np.zeros(k, dtype=int)
    assign = -np.ones(n, dtype=int)
    for i in np.argsort(-P.max(1)):  # most confident nodes first
        for p in np.argsort(-P[i]):
            if loads[p] < cap:
                assign[i] = p
                loads[p] += 1
                break
    return assign


def dmon_partition(G, k, eps, seed, steps=1000, lr=1e-2, collapse_weight=1.0, hidden=64):
    """Return {node: partition} for graph G."""
    nodes = sorted(G.nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n), dtype=np.float32)
    for u, v in G.edges():
        A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1.0
    m = G.number_of_edges()
    deg = A.sum(1)
    clust = np.array([nx.clustering(G, v) for v in nodes], dtype=np.float32)
    X = np.stack([deg / max(deg.max(), 1.0), clust], 1).astype(np.float32)

    torch.manual_seed(seed)
    At = torch.from_numpy(A)
    Dt = torch.from_numpy(deg)
    A_mean = At / Dt.clamp(min=1.0)[:, None]
    Xt = torch.from_numpy(X)
    model = SAGEPartitioner(X.shape[1], k, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    two_m = 2.0 * m

    for _ in range(steps):
        S = torch.softmax(model(Xt, A_mean), -1)
        vol = S.T @ Dt
        modularity = (S * (At @ S)).sum() / two_m - (vol ** 2).sum() / (two_m ** 2)
        collapse = math.sqrt(k) / n * torch.norm(S.sum(0)) - 1.0
        loss = -modularity + collapse_weight * collapse
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        P = torch.softmax(model(Xt, A_mean), -1).numpy()
    cap = math.ceil((1 + eps) * n / k)
    assign = capped_assignment(P, cap)
    return {v: int(assign[idx[v]]) for v in nodes}

