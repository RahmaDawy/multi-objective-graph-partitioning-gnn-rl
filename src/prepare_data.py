"""Export every graph used in the experiments as an edge list, for inspection and sharing.

The experiments generate these graphs deterministically from fixed seeds, so this script is
not needed to run them. It writes:
  data/train/graph_XXX.edgelist      training graphs
  data/val/graph_XXX.edgelist        validation graphs
  data/test/<group>/graph_XXX.edgelist  test graphs (synthetic_100/200/300 and real graphs)
and a manifest.csv with node/edge counts and source for every graph.
"""
import csv
import os

import networkx as nx

from graphs import build_test_sets, build_train_pool, build_val_set

K = 4  # number of partitions used in the experiments (only affects generator arguments)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def write(G, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nx.write_edgelist(G, path, data=False)


def main():
    rows = []
    for split, graphs in [("train", build_train_pool(K, 200, seed=1000)),
                          ("val", build_val_set(K, 10))]:
        for i, G in enumerate(graphs):
            path = os.path.join(OUT, split, f"graph_{i:03d}.edgelist")
            write(G, path)
            rows.append([split, os.path.relpath(path, OUT), G.number_of_nodes(), G.number_of_edges()])
    for group, graphs in build_test_sets(K).items():
        for i, G in enumerate(graphs):
            path = os.path.join(OUT, "test", group, f"graph_{i:03d}.edgelist")
            write(G, path)
            rows.append(["test", os.path.relpath(path, OUT), G.number_of_nodes(), G.number_of_edges()])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "nodes", "edges"])
        w.writerows(rows)
    print(f"wrote {len(rows)} graphs to {OUT}")


if __name__ == "__main__":
    main()
