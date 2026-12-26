#!/usr/bin/env python3
"""Route pool with several visiting orders per customer subset (small N).

    import multi_order_pool as mo; mo.install(k=3)    # k shortest non-dominated orders per subset
    mo.install(k=None)                                 # every non-dominated order (exact for the coupled objective)

For each customer subset that fits one vehicle every visiting order is enumerated. An order gives a column
(subset, tour length, set of street segments). Orders with the same segment set keep the shortest. A column is dominated
when another column of the same subset is no longer and uses a subset of its segments: the congestion penalty never
decreases with more load, so removing dominated columns does not change the optimum. The rest is sorted by length and the
first k are kept (k = 1 is the pool of exhaustive_pool.py up to ties).
"""
from __future__ import annotations

from itertools import combinations, permutations

import route_pool as rp

K_PER_SUBSET = 1


def multi_columns(entry, graph, seglen, k=None):
    import networkx as nx
    nodes = [entry["depot"], *entry["customers"]]
    D = entry["dist_matrix"]
    cap = entry["vehicle_capacity"]
    demand = entry["demands_list"]
    n = len(demand)
    paths = [nx.single_source_dijkstra_path(graph, node, weight="w") for node in nodes]
    bit, names = {}, []
    leg = {}
    for a in range(n + 1):
        for b in range(n + 1):
            if a == b:
                continue
            path = paths[a][nodes[b]]
            mask = 0
            for step in zip(path, path[1:]):
                s = frozenset(step)
                if s not in bit:
                    bit[s] = len(names)
                    names.append(s)
                mask |= 1 << bit[s]
            leg[a, b] = mask
    columns = []
    for size in range(1, n + 1):
        found = False
        for subset in combinations(range(1, n + 1), size):
            if sum(demand[i - 1] for i in subset) > cap:
                continue
            found = True
            best = {}
            for order in permutations(subset):
                stops = (0, *order, 0)
                length = sum(D[a][b] for a, b in zip(stops, stops[1:]))
                mask = 0
                for a, b in zip(stops, stops[1:]):
                    mask |= leg[a, b]
                if mask not in best or length < best[mask]:
                    best[mask] = length
            kept = []
            for mask, length in sorted(best.items(), key=lambda t: t[1]):
                if any(m & ~mask == 0 for m, _ in kept):
                    continue
                kept.append((mask, length))
            for mask, length in kept[:k]:
                segments = {names[i] for i in range(len(names)) if mask >> i & 1}
                columns.append((frozenset(subset), length, segments))
        if not found:
            break
    return columns


def install(k=None):
    rp.road_columns = lambda entry, graph, seglen: multi_columns(entry, graph, seglen, k)


def pooled_columns(entry, graph, seglen, k=None):
    """The subsets of the ordinary route pool (savings solutions, <= 6 stops), each with its k shortest non-dominated orders."""
    import networkx as nx
    nodes = [entry["depot"], *entry["customers"]]
    D = entry["dist_matrix"]
    paths = [nx.single_source_dijkstra_path(graph, node, weight="w") for node in nodes]
    n = len(nodes) - 1
    bit, names, leg = {}, [], {}

    def leg_mask(a, b):
        if (a, b) not in leg:
            path = paths[a][nodes[b]]
            mask = 0
            for step in zip(path, path[1:]):
                s = frozenset(step)
                if s not in bit:
                    bit[s] = len(names)
                    names.append(s)
                mask |= 1 << bit[s]
            leg[a, b] = mask
        return leg[a, b]

    columns = []
    for subset, _, _ in rp.make_pool(entry, rp.savings_solutions(entry, 200, 2), {}):
        best = {}
        for order in permutations(sorted(subset)):
            stops = (0, *order, 0)
            length = sum(D[a][b] for a, b in zip(stops, stops[1:]))
            mask = 0
            for a, b in zip(stops, stops[1:]):
                mask |= leg_mask(a, b)
            if mask not in best or length < best[mask]:
                best[mask] = length
        kept = []
        for mask, length in sorted(best.items(), key=lambda t: t[1]):
            if any(m & ~mask == 0 for m, _ in kept):
                continue
            kept.append((mask, length))
        for mask, length in kept[:k]:
            columns.append((frozenset(subset), length, {names[i] for i in range(len(names)) if mask >> i & 1}))
    return columns


def install_pooled(k=None):
    rp.road_columns = lambda entry, graph, seglen: pooled_columns(entry, graph, seglen, k)
