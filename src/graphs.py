"""Graph generation, loading and node ordering for balanced graph partitioning."""
import gzip
import os
import warnings
from collections import deque

import networkx as nx
import numpy as np


def _largest_cc(G):
    """Return the largest connected component with integer node labels 0..n-1."""
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G, ordering="sorted")


def planted_partition(n, k, p_in, p_out, seed):
    """Synthetic graph with k planted communities of (almost) equal size."""
    rng = np.random.default_rng(seed)
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    G = nx.random_partition_graph(sizes, p_in, p_out, seed=int(rng.integers(2**31 - 1)))
    return _largest_cc(nx.Graph(G))


# Real-world graphs bundled with networkx (no download needed).
REAL_GRAPHS = {
    "karate": nx.karate_club_graph,
    "les_miserables": nx.les_miserables_graph,
    "davis_women": nx.davis_southern_women_graph,
}


def real_graph(name):
    return _largest_cc(nx.Graph(REAL_GRAPHS[name]()))


# Real-world graph from SNAP (must be downloaded by the user; see README, "Data").
# Source: https://snap.stanford.edu/data/email-Eu-core.html
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")
SNAP_FILES = ["email-Eu-core.txt.gz", "email-Eu-core.txt"]
SNAP_URL = "https://snap.stanford.edu/data/email-Eu-core.txt.gz"
SNAP_PAGE = "https://snap.stanford.edu/data/email-Eu-core.html"


def snap_path():
    """Path of the downloaded SNAP email-Eu-core edge list, or None if it is missing."""
    for name in SNAP_FILES:
        path = os.path.join(RAW_DIR, name)
        if os.path.exists(path):
            return path
    return None


def snap_email_eu_core():
    """SNAP email-Eu-core: e-mails between members of a European research institution.
    The directed edge list is made undirected, self-loops are removed, and the largest
    connected component is kept."""
    path = snap_path()
    if path is None:
        raise FileNotFoundError(
            "SNAP email-Eu-core not found. Download email-Eu-core.txt.gz from "
            f"{SNAP_PAGE} and put it in data/raw/")
    opener = gzip.open if path.endswith(".gz") else open
    G = nx.Graph()
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            u, v = line.split()[:2]
            if u != v:
                G.add_edge(int(u), int(v))
    return _largest_cc(G)


def bfs_order(G):
    """Deterministic node order: BFS from the highest-degree unvisited node."""
    visited, order = set(), []
    for s in sorted(G.nodes, key=lambda v: (-G.degree(v), v)):
        if s in visited:
            continue
        visited.add(s)
        queue = deque([s])
        while queue:
            v = queue.popleft()
            order.append(v)
            for u in sorted(G[v], key=lambda u: (-G.degree(u), u)):
                if u not in visited:
                    visited.add(u)
                    queue.append(u)
    return order


def node_order(G, order="bfs", seed=0):
    """Order in which nodes are placed. bfs (default), degree (highest first), or random (seeded)."""
    if order == "bfs":
        return bfs_order(G)
    if order == "degree":
        return sorted(G.nodes, key=lambda v: (-G.degree(v), v))
    if order == "random":
        nodes = sorted(G.nodes)
        np.random.default_rng(seed).shuffle(nodes)
        return nodes
    raise ValueError(f"unknown order {order}")


def build_train_pool(k, n_graphs, seed):
    """Training graphs: planted partitions with 60-120 nodes and varied densities."""
    rng = np.random.default_rng(seed)
    pool = []
    while len(pool) < n_graphs:
        n = int(rng.integers(60, 121))
        p_in = float(rng.uniform(0.2, 0.4))
        p_out = float(rng.uniform(0.01, 0.05))
        pool.append(planted_partition(n, k, p_in, p_out, seed=int(rng.integers(2**31 - 1))))
    return pool


def build_val_set(k, n_graphs=10):
    """Validation graphs (same distribution as training, different seed). Used only for checkpoint selection."""
    return build_train_pool(k, n_graphs, seed=2000)


def build_test_sets(k, seed=12345, per_size=5):
    """Held-out test groups. Synthetic sizes are larger than training (generalisation).
    Real graphs: three small classic graphs (bundled with networkx) and, if downloaded,
    SNAP email-Eu-core (about 1,000 nodes, ten times larger than any training graph)."""
    rng = np.random.default_rng(seed)
    groups = {}
    for n in (100, 200, 300):
        groups[f"synthetic_{n}"] = [
            planted_partition(n, k, 0.3, 0.02, seed=int(rng.integers(2**31 - 1)))
            for _ in range(per_size)
        ]
    for name in REAL_GRAPHS:
        groups[name] = [real_graph(name)]
    if snap_path() is not None:
        groups["snap_email_eu_core"] = [snap_email_eu_core()]
    else:
        warnings.warn("SNAP email-Eu-core not found in data/raw/; it is left out of the test set. "
                      "See README, section Data.", stacklevel=2)
    return groups
