#!/usr/bin/env python3
"""Exhaustive route pool for small N: every customer subset that fits the vehicle, with its shortest tour (Held-Karp) and street segments.

    import exhaustive_pool; exhaustive_pool.install(); then build run_selection.Problem as usual.

With every subset present, set partitioning over this pool is the exact problem except that a subset uses its length-optimal
visiting order (the coupling could prefer another order); at N = 10 that is the only approximation left.
"""
from __future__ import annotations

from itertools import combinations

import route_pool as rp


def exhaustive_columns(entry, graph, seglen):
    import networkx as nx
    nodes = [entry["depot"], *entry["customers"]]
    D = entry["dist_matrix"]
    cap = entry["vehicle_capacity"]
    demand = entry["demands_list"]
    n = len(demand)
    paths = [nx.single_source_dijkstra_path(graph, node, weight="w") for node in nodes]
    columns = []
    for size in range(1, n + 1):
        found = False
        for subset in combinations(range(1, n + 1), size):
            if sum(demand[i - 1] for i in subset) > cap:
                continue
            found = True
            length, order = rp.best_order(D, list(subset))
            stops = [0, *order, 0]
            segments = set()
            for a, b in zip(stops, stops[1:]):
                path = paths[a][nodes[b]]
                segments.update(frozenset(step) for step in zip(path, path[1:]))
            columns.append((frozenset(subset), length, segments))
        if not found:
            break
    return columns


def install():
    rp.road_columns = exhaustive_columns
