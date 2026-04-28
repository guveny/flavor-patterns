"""Ingredient co-occurrence graph + PageRank + Louvain (RQ2).

All three functions are small enough to inline in a notebook, but
collecting them here keeps the main notebook clean and makes it
easy to re-use the same graph build across checkpoints.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable

import networkx as nx
import pandas as pd


def build_cooccurrence_graph(
    baskets: Iterable[list[str]],
    min_edge_weight: int = 50,
) -> nx.Graph:
    """Build an undirected weighted graph of ingredient co-occurrences.

    Each node is an ingredient. An edge (i, j) exists if the pair
    appears together in at least ``min_edge_weight`` baskets; the
    edge weight is the raw co-occurrence count.

    The threshold matters: at 0 the graph has roughly 20K edges and
    most are noise. At 50 (used in the deliverable) we keep pairs
    that truly co-appear and the graph is small enough to visualize.
    """
    pair_counts: Counter = Counter()
    for basket in baskets:
        # Use set() to avoid double-counting duplicates within a recipe
        for a, b in combinations(sorted(set(basket)), 2):
            pair_counts[(a, b)] += 1

    G = nx.Graph()
    for (a, b), w in pair_counts.items():
        if w >= min_edge_weight:
            G.add_edge(a, b, weight=w)

    print(f"[graph] nodes: {G.number_of_nodes()}, "
          f"edges: {G.number_of_edges()}, "
          f"density: {nx.density(G):.4f}")
    return G


def run_pagerank(G: nx.Graph, alpha: float = 0.85) -> pd.DataFrame:
    """PageRank on the weighted ingredient graph.

    Uses the standard damping factor (0.85) and edge weights as
    transition probabilities. Returns a DataFrame sorted by score.
    """
    scores = nx.pagerank(G, alpha=alpha, weight="weight")
    return (
        pd.DataFrame(
            {"ingredient": list(scores.keys()),
             "pagerank": list(scores.values())}
        )
        .sort_values("pagerank", ascending=False)
        .reset_index(drop=True)
    )


def run_louvain(
    G: nx.Graph,
    seed: int = 42,
) -> tuple[dict, float]:
    """Louvain community detection on a weighted graph.

    Returns (node -> community_id, modularity). We report
    modularity honestly even when it falls below the 0.3
    "meaningful structure" threshold, that's a finding.
    """
    try:
        import community as community_louvain  # python-louvain
    except ImportError as e:
        raise ImportError(
            "python-louvain is required. Install with: "
            "pip install python-louvain"
        ) from e

    partition = community_louvain.best_partition(
        G, weight="weight", random_state=seed,
    )
    modularity = community_louvain.modularity(
        partition, G, weight="weight",
    )
    n_communities = len(set(partition.values()))
    print(f"[louvain] {n_communities} communities, "
          f"modularity = {modularity:.4f}")
    return partition, modularity


def community_summary(
    partition: dict,
    pagerank_df: pd.DataFrame,
    top_per_community: int = 10,
) -> pd.DataFrame:
    """Return a table of each community's size + top ingredients by PageRank."""
    rows = []
    pr_lookup = dict(zip(pagerank_df["ingredient"], pagerank_df["pagerank"]))
    by_community: dict[int, list[tuple[str, float]]] = {}
    for node, comm in partition.items():
        by_community.setdefault(comm, []).append(
            (node, pr_lookup.get(node, 0.0))
        )
    for comm, members in sorted(by_community.items()):
        members.sort(key=lambda x: -x[1])
        top_names = ", ".join(n for n, _ in members[:top_per_community])
        rows.append({
            "community": comm,
            "size": len(members),
            "top_ingredients": top_names,
        })
    return pd.DataFrame(rows)
