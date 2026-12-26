"""Recombine routes from finished annealer runs (offline, no tokens, no quota).

Every route that appears in a logged solution becomes a column; the best subset of
columns that serves each customer exactly once with at most K vehicles is chosen by
an exact set-partitioning solver (HiGHS through scipy). The same step is applied to
routes from a randomized Clarke-Wright heuristic, which is the control: a gain only
counts for the annealers if their routes beat the classical ones.

    python route_pool.py                     # recombination and controls
    python route_pool.py --coupling          # selection with a shared-street penalty

Needs numpy, scipy, pandas; --coupling also needs networkx and the road graph.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "experiments/ising_pilot/scaling"
INSTANCES = ROOT / "data/instances/center4km_scaling"
GRAPH = ROOT / "almaty_graph_data/almaty_center_4km.graphml"
SIZES = (30, 50, 70)


def load(logs: Path, instances: Path):
    entries = {(n, e["instance_idx"]): e for n in SIZES
               for e in json.loads((instances / f"N{n}.json").read_text())}
    best: dict = {}
    for line in (instances / "reference_hgs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["feasible"]:
            key = (r["size"], r["instance"])
            best[key] = min(best.get(key, np.inf), r["length_m"])
    runs = {}
    for seconds in (2, 10):
        for line in (logs / f"scaling_{seconds}000ms.jsonl").read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                runs[seconds, r["solver"], r["size"], r["instance"]] = r
    return entries, best, runs


def annealer_solutions(run: dict) -> list:
    raw = [s["routes"] for s in run["solutions"]]
    return raw + [s["repaired_routes"] for s in run["solutions"] if s["repaired_routes"]]


def best_order(D, stops) -> tuple[float, list[int]]:
    """Shortest depot tour through `stops` (Held-Karp)."""
    stops = sorted(stops)
    n = len(stops)
    table = {(1 << j, j): (D[0][stops[j]], None) for j in range(n)}
    for mask in range(1, 1 << n):
        ends = [j for j in range(n) if mask >> j & 1]
        if len(ends) < 2:
            continue
        for j in ends:
            prev = mask ^ (1 << j)
            table[mask, j] = min((table[prev, i][0] + D[stops[i]][stops[j]], i)
                                 for i in range(n) if prev >> i & 1)
    full = (1 << n) - 1
    length, last = min((table[full, j][0] + D[stops[j]][0], j) for j in range(n))
    order, mask, j = [], full, last
    while j is not None:
        order.append(stops[j])
        j, mask = table[mask, j][1], mask ^ (1 << j)
    return float(length), order[::-1]


def make_pool(entry: dict, solutions: list, cache: dict) -> list:
    """Distinct capacity-feasible customer sets as (set, length, order)."""
    pool = {}
    for solution in solutions:
        for route in solution:
            s = frozenset(route)
            if not s or len(s) > 10 or sum(entry["demands_list"][i - 1] for i in s) > entry["vehicle_capacity"]:
                continue
            if s not in cache:
                cache[s] = best_order(entry["dist_matrix"], s)
            pool[s] = (s, *cache[s])
    return list(pool.values())


def savings_solutions(entry: dict, count: int, seed: int, max_stops: int = 6) -> list:
    """Clarke-Wright with each saving multiplied by uniform(0.7, 1.3)."""
    D, demand, capacity = entry["dist_matrix"], entry["demands_list"], entry["vehicle_capacity"]
    n = len(demand)
    pairs = [(i, j, D[i][0] + D[0][j] - D[i][j]) for i in range(1, n + 1) for j in range(1, n + 1) if i != j]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        noisy = np.array([s for _, _, s in pairs]) * rng.uniform(0.7, 1.3, len(pairs))
        route = {i: [i] for i in range(1, n + 1)}
        for k in np.argsort(-noisy):
            i, j, _ = pairs[k]
            a, b = route[i], route[j]
            if (a is not b and a[-1] == i and b[0] == j and len(a) + len(b) <= max_stops
                    and sum(demand[c - 1] for c in a + b) <= capacity):
                a.extend(b)
                for c in b:
                    route[c] = a
        out.append(list({id(r): r for r in route.values()}.values()))
    return out


def partition(entry: dict, pool: list, limit: float = 30.0):
    """Exact set partitioning over the pool. Returns (length or None, seconds, solver status)."""
    n, m = len(entry["demands_list"]), len(pool)
    A = sparse.lil_matrix((n + 1, m))
    for j, (s, _, _) in enumerate(pool):
        for i in s:
            A[i - 1, j] = 1
        A[n, j] = 1
    start = time.perf_counter()
    res = milp([length for _, length, _ in pool],
               constraints=LinearConstraint(A.tocsr(), np.r_[np.ones(n), 0], np.r_[np.ones(n), entry["num_vehicles"]]),
               integrality=np.ones(m), bounds=Bounds(0, 1), options={"time_limit": limit})
    wall = time.perf_counter() - start
    if res.x is None:
        return None, wall, res.status
    chosen = [pool[j] for j in np.flatnonzero(res.x > 0.5)]
    assert sorted(i for s, _, _ in chosen for i in s) == list(range(1, n + 1))
    assert len(chosen) <= entry["num_vehicles"]
    return sum(length for _, length, _ in chosen), wall, res.status


def recombine(entries, best, runs, out: Path) -> None:
    rows = []
    for key, entry in entries.items():
        cache: dict = {}
        sources = {}
        for seconds in (2, 10):
            for solver in ("ae", "sqbm"):
                if (seconds, solver, *key) in runs:
                    sources[f"{solver} {seconds}s"] = annealer_solutions(runs[seconds, solver, *key])
        both = [runs[10, s, *key] for s in ("ae", "sqbm") if (10, s, *key) in runs]
        annealed = [x for r in both for x in annealer_solutions(r)]
        count = sum(len(r["solutions"]) for r in both)
        base = savings_solutions(entry, 200, 2)
        sources.update({
            "ae 10s + sqbm 10s": annealed,
            "savings, as many as ae+sqbm": savings_solutions(entry, count, 3),
            "savings 200": base,
            "savings 200 + annealer routes": base + annealed,
            "savings 200 + equal number of extra savings": base + savings_solutions(entry, count, 7),
        })
        for name, solutions in sources.items():
            pool = make_pool(entry, solutions, cache)
            length, wall, status = partition(entry, pool)
            rows.append({"N": key[0], "instance": key[1], "source": name, "pool": len(pool),
                         "gap_pct": np.nan if length is None else 100 * (length / best[key] - 1),
                         "milp_s": round(wall, 3), "status": status})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"N={key[0]} instance {key[1]} done", flush=True)
    table = pd.DataFrame(rows)
    print(table.pivot_table(index="source", columns="N", values="gap_pct").round(3).to_string())


# ---------------------------------------------------------------- shared-street penalty

def road_columns(entry: dict, graph, seglen: dict) -> list:
    """Savings routes with their length and the set of street segments they drive."""
    import networkx as nx
    nodes = [entry["depot"], *entry["customers"]]
    paths = [nx.single_source_dijkstra_path(graph, node, weight="w") for node in nodes]
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i != j:
                driven = sum(graph[u][v]["w"] for u, v in zip(paths[i][b], paths[i][b][1:]))
                assert abs(driven - entry["dist_matrix"][i][j]) < 1.0, "graph does not match the instance"
    columns = []
    for s, length, order in make_pool(entry, savings_solutions(entry, 200, 2), {}):
        stops = [0, *order, 0]
        segments = set()
        for a, b in zip(stops, stops[1:]):
            path = paths[a][nodes[b]]
            segments.update(frozenset(step) for step in zip(path, path[1:]))
        columns.append((s, length, segments))
    return columns


def select(entry: dict, columns: list, seglen: dict, lam: float, limit: float):
    """Minimise length + lam * sum over segments of length_e * C(vehicles on e, 2).

    The penalty is convex in the number of vehicles on a segment, so it is written
    as z >= w * (k * load - k(k+1)/2) for k = 1..K-1, a strong linearisation.
    """
    n, m, K = len(entry["demands_list"]), len(columns), entry["num_vehicles"]
    A = sparse.lil_matrix((n + 1, m))
    users: dict = {}
    for j, (s, _, segments) in enumerate(columns):
        for i in s:
            A[i - 1, j] = 1
        A[n, j] = 1
        for seg in segments:
            users.setdefault(seg, []).append(j)
    groups: dict = {}
    if lam:
        for seg, js in users.items():
            if len(js) > 1:
                groups[tuple(js)] = groups.get(tuple(js), 0.0) + seglen[seg]
    g = len(groups)
    rows, cols, vals, lower = [], [], [], []
    for q, (js, w) in enumerate(groups.items()):
        for k in range(1, min(K, len(js))):
            r = len(lower)
            rows += [r] * (len(js) + 1)
            cols += [*js, m + q]
            vals += [-w * lam * k / 1000] * len(js) + [1.0]
            lower.append(-w * lam * k * (k + 1) / 2 / 1000)
    constraints = [LinearConstraint(sparse.hstack([A.tocsr(), sparse.csr_matrix((n + 1, g))]),
                                    np.r_[np.ones(n), 0], np.r_[np.ones(n), K])]
    if lower:
        matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(lower), m + g))
        constraints.append(LinearConstraint(matrix, np.array(lower), np.full(len(lower), np.inf)))
    start = time.perf_counter()
    res = milp(np.r_[[length / 1000 for _, length, _ in columns], np.ones(g)], constraints=constraints,
               integrality=np.r_[np.ones(m), np.zeros(g)],
               bounds=Bounds(0, np.r_[np.ones(m), np.full(g, np.inf)]), options={"time_limit": limit})
    return res, time.perf_counter() - start


def evaluate(columns: list, chosen, seglen: dict, lam: float) -> tuple[float, float, float]:
    load: dict = {}
    for j in chosen:
        for seg in columns[j][2]:
            load[seg] = load.get(seg, 0) + 1
    length = sum(columns[j][1] for j in chosen) / 1000
    shared = sum(seglen[seg] * k * (k - 1) / 2 for seg, k in load.items()) / 1000
    return length, shared, length + lam * shared


def coupling(entries, out: Path, graph_file: Path, limit: float) -> None:
    import networkx as nx
    raw = nx.read_graphml(graph_file)
    graph, seglen = nx.DiGraph(), {}
    for u, v, d in raw.edges(data=True):
        w = float(d["length"])
        if not graph.has_edge(u, v) or w < graph[u][v]["w"]:
            graph.add_edge(u, v, w=w)
        seg = frozenset((u, v))
        seglen[seg] = min(seglen.get(seg, np.inf), w)
    rows = []
    for key, entry in entries.items():
        if key[0] == 30:
            continue
        columns = road_columns(entry, graph, seglen)
        first, _ = select(entry, columns, seglen, 0.0, limit)
        ignoring = np.flatnonzero(first.x[:len(columns)] > 0.5)
        for lam in (0.1, 0.5):
            res, wall = select(entry, columns, seglen, lam, limit)
            row = {"N": key[0], "instance": key[1], "lam": lam, "columns": len(columns),
                   "milp_s": round(wall, 2), "status": res.status,
                   "total_ignoring": evaluate(columns, ignoring, seglen, lam)[2]}
            if res.x is not None:
                chosen = np.flatnonzero(res.x[:len(columns)] > 0.5)
                length, shared, total = evaluate(columns, chosen, seglen, lam)
                row.update(length_km=length, shared_km=shared, total=total, bound=res.mip_dual_bound,
                           mip_gap_pct=100 * (total - res.mip_dual_bound) / total,
                           gain_vs_ignoring_pct=100 * (row["total_ignoring"] - total) / row["total_ignoring"])
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(row, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("--instances", type=Path, default=INSTANCES)
    parser.add_argument("--graph", type=Path, default=GRAPH)
    parser.add_argument("--out", type=Path, default=LOGS)
    parser.add_argument("--coupling", action="store_true")
    parser.add_argument("--limit", type=float, default=10.0, help="MILP time limit for --coupling, seconds")
    args = parser.parse_args()
    entries, best, runs = load(args.logs, args.instances)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.coupling:
        coupling(entries, args.out / "route_pool_coupling.csv", args.graph, args.limit)
    else:
        recombine(entries, best, runs, args.out / "route_pool_recombination.csv")


if __name__ == "__main__":
    main()
