#!/usr/bin/env python3
"""Strong classical solvers for route selection with the shared-street penalty. Offline, no cloud jobs.

    python run_classics.py build                       # compile alns.cpp
    python run_classics.py run  --solvers alns cpsat scip highs --sizes 50 70 --lams 0.5 2 8 \
                                --seconds 10 60 --instances 0-23 [--out DIR]
    python run_classics.py report [--out DIR]

Solvers (same objective: length + lam * sum_e len_e * C(vehicles on e, 2), at most K routes):
  alns        C++ adaptive large neighbourhood search on customers, no route pool (alns.cpp), capacity only
  alns6       the same with at most 6 stops per route (the limit the savings pool has)
  cpsat       OR-Tools CP-SAT on the pool model of route_pool.select
  scip        OR-Tools SCIP on the pool model
  highs       HiGHS through scipy on the pool model
Every selection is re-evaluated here from street paths, so solver rounding never reaches a result.
Finished jobs (instance, lam, solver, seconds, seed) are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route_pool as rp
import run_selection as rs
import classic_solvers as cs

ROOT = rs.ROOT
CONFIRM = ROOT / "data/instances/center4km_confirm"
GRAPH = rp.GRAPH
DEFAULT_OUT = ROOT / "experiments/classics_2026-12-08"


def city_paths(city):
    """(instance folder, graph file) of a city; almaty keeps the original confirm set."""
    if city == "almaty":
        return CONFIRM, GRAPH
    if city.endswith("_small"):          # N = 10..40 instances of a city (gen_small_instances.py), same graph
        base = city[:-len("_small")]
        return ROOT / "data/instances" / f"{base}4km_small", ROOT / "city_graph_data" / f"{base}_center_4km.graphml"
    return ROOT / "data/instances" / f"{city}4km_confirm", ROOT / "city_graph_data" / f"{city}_center_4km.graphml"


BIN = HERE / "alns"


def build():
    subprocess.run(["g++", "-O2", "-std=c++17", "-o", str(BIN), str(HERE / "alns.cpp")], check=True)


DEFAULT_LANES = {"motorway": 2, "motorway_link": 1, "trunk": 2, "primary": 2}     # lanes per direction when OSM has no `lanes`; 1 otherwise


def lanes_per_direction(d):
    """Lanes in one direction of an OSM edge: `lanes` (total for a two-way street) halved, else a default by road class."""
    import re
    h = d.get("highway", "residential")
    h = h[0] if isinstance(h, (list, tuple)) else str(h).strip("[]'\" ").split("'")[0]
    found = re.findall(r"\d+", str(d.get("lanes", "")))
    if not found:
        return DEFAULT_LANES.get(h, 1)
    n = max(map(int, found))
    return max(1, n if str(d.get("oneway", "False")).lower() == "true" else round(n / 2))


def load_graph(graph_file=GRAPH, lanes=False):
    """Street graph and segment weights. With lanes=True the penalty weight of a segment is its length divided by its lanes per
    direction (capacity-scaled congestion: a wide street costs less per shared vehicle pair); the routing lengths stay physical."""
    import networkx as nx
    raw = nx.read_graphml(graph_file)
    graph, seglen, nlanes = nx.DiGraph(), {}, {}
    for u, v, d in raw.edges(data=True):
        w = float(d["length"])
        if not graph.has_edge(u, v) or w < graph[u][v]["w"]:
            graph.add_edge(u, v, w=w)
        seg = frozenset((u, v))
        seglen[seg] = min(seglen.get(seg, np.inf), w)
        nlanes[seg] = max(nlanes.get(seg, 1), lanes_per_direction(d))
    if lanes:
        seglen = {seg: w / nlanes[seg] for seg, w in seglen.items()}
    return graph, seglen


def street_legs(entry, graph):
    """Shortest-path street segments for every ordered pair of nodes (depot = 0)."""
    import networkx as nx
    nodes = [entry["depot"], *entry["customers"]]
    paths = [nx.single_source_dijkstra_path(graph, node, weight="w") for node in nodes]
    index: dict = {}
    legs = {}
    for a in range(len(nodes)):
        for b in range(len(nodes)):
            if a != b:
                p = paths[a][nodes[b]]
                legs[a, b] = [index.setdefault(frozenset(s), len(index)) for s in zip(p, p[1:])]
    return legs, index


def export(entry, graph, seglen, lam, maxstops, path: Path):
    legs, index = street_legs(entry, graph)
    n = len(entry["demands_list"])
    w = np.zeros(len(index))
    for seg, i in index.items():
        w[i] = seglen[seg] / 1000
    D = np.asarray(entry["dist_matrix"]) / 1000
    with path.open("w") as f:
        f.write(f"{n} {int(entry['num_vehicles'])} {int(entry['vehicle_capacity'])} {len(index)} {lam} {maxstops}\n")
        f.write(" ".join(f"{x:.9g}" for x in w) + "\n")
        f.write(" ".join(str(int(x)) for x in entry["demands_list"]) + "\n")
        for row in D:
            f.write(" ".join(f"{x:.9g}" for x in row) + "\n")
        for a in range(n + 1):
            for b in range(n + 1):
                if a != b:
                    ids = legs[a, b]
                    f.write(f"{len(ids)} " + " ".join(map(str, ids)) + "\n")
    return legs, index


def evaluate_routes(entry, legs, index, seglen, lam, routes):
    """Independent check: feasibility and the objective of a list of customer-id routes."""
    n, K, Q = len(entry["demands_list"]), int(entry["num_vehicles"]), entry["vehicle_capacity"]
    D = entry["dist_matrix"]
    seen = sorted(c for r in routes for c in r)
    ok = seen == list(range(1, n + 1)) and len(routes) <= K
    ok = ok and all(sum(entry["demands_list"][c - 1] for c in r) <= Q for r in routes)
    length, load = 0.0, {}
    inv = {i: seg for seg, i in index.items()}
    for r in routes:
        stops = [0, *r, 0]
        used = set()
        for a, b in zip(stops, stops[1:]):
            length += D[a][b]
            used.update(legs[a, b])
        for e in used:
            load[e] = load.get(e, 0) + 1
    shared = sum(seglen[inv[e]] * k * (k - 1) / 2 for e, k in load.items())
    length, shared = length / 1000, shared / 1000
    return ok, length, shared, length + lam * shared


def run_alns(entry, legs, index, seglen, lam, seconds, seed, maxstops):
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "d.txt"
        # the legs were built once for this entry; rewrite the file only for lam / maxstops
        n = len(entry["demands_list"])
        w = np.zeros(len(index))
        for seg, i in index.items():
            w[i] = seglen[seg] / 1000
        D = np.asarray(entry["dist_matrix"]) / 1000
        with data.open("w") as f:
            f.write(f"{n} {int(entry['num_vehicles'])} {int(entry['vehicle_capacity'])} {len(index)} {lam} {maxstops}\n")
            f.write(" ".join(f"{x:.9g}" for x in w) + "\n")
            f.write(" ".join(str(int(x)) for x in entry["demands_list"]) + "\n")
            for row in D:
                f.write(" ".join(f"{x:.9g}" for x in row) + "\n")
            for a in range(n + 1):
                for b in range(n + 1):
                    if a != b:
                        ids = legs[a, b]
                        f.write(f"{len(ids)} " + " ".join(map(str, ids)) + "\n")
        t = time.perf_counter()
        out = subprocess.run([str(BIN), str(data), str(seconds), str(seed)], capture_output=True, text=True, timeout=seconds + 120)
        wall = time.perf_counter() - t
    if out.returncode:
        return None, wall, {"error": out.stderr[-200:]}
    lines = out.stdout.strip().splitlines()
    head = lines[0].split()
    routes = [[int(x) for x in ln.split()] for ln in lines[1:]]
    return routes, wall, {"alns_obj": float(head[0]), "iters": int(head[3])}


def run_hgs(entry, seconds, seed):
    """PyVRP HGS on plain CVRP length (no street penalty); the caller evaluates the routes at the requested lam."""
    import numpy as np
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime
    D = np.asarray(entry["dist_matrix"])
    n = len(entry["demands_list"])
    m = Model()
    locs = [m.add_location(x=0, y=0) for _ in range(n + 1)]
    depot = m.add_depot(locs[0])
    clients = [m.add_client(locs[i + 1], delivery=int(d)) for i, d in enumerate(entry["demands_list"])]
    m.add_vehicle_type(num_available=int(entry["num_vehicles"]), capacity=int(entry["vehicle_capacity"]), start_depot=depot, end_depot=depot)
    for a in range(n + 1):
        for b in range(n + 1):
            if a != b:
                m.add_edge(locs[a], locs[b], distance=int(round(D[a][b])))
    t = time.perf_counter()
    res = m.solve(stop=MaxRuntime(seconds), seed=int(seed), display=False)
    wall = time.perf_counter() - t
    if not res.is_feasible():
        return None, wall, {"error": "HGS found no feasible solution"}
    routes = [[int(v.idx) + 1 for v in r.schedule() if v.is_client()] for r in res.best.routes()]
    return routes, wall, {"hgs_cost_km": res.cost() / 1000}


def jobs_done(path: Path):
    if not path.is_file():
        return set()
    return {(r["size"], r["instance"], r["lam"], r["solver"], r["seconds"], r.get("seed", 0))
            for r in map(json.loads, path.read_text().splitlines()) if "error" not in r}


def parse_range(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    done = jobs_done(path)
    hgs_cache: dict = {}
    instdir, graphfile = city_paths(args.city)
    graph, seglen = load_graph(graphfile, lanes=args.lanes)
    instances = set(parse_range(args.instances))
    if any(s.startswith("alns") for s in args.solvers) and not BIN.is_file():
        build()
    for size in args.sizes:
        for entry in json.loads((instdir / f"N{size}.json").read_text()):
            i = entry["instance_idx"]
            if i not in instances:
                continue
            legs, index = street_legs(entry, graph)
            for lam in args.lams:
                p = None
                for seconds in args.seconds:
                    for solver in args.solvers:
                        seed = args.seed
                        key = (size, i, lam, solver, float(seconds), seed)
                        if key in done:
                            continue
                        rec = dict(size=size, instance=i, lam=lam, solver=solver, seconds=float(seconds), seed=seed, lanes=bool(args.lanes))
                        try:
                            if solver == "hgs":
                                hkey = (size, i, seconds, seed)
                                if hkey not in hgs_cache:           # the HGS solution does not depend on lam
                                    hgs_cache[hkey] = run_hgs(entry, seconds, seed)
                                routes, wall, extra = hgs_cache[hkey]
                                rec.update(extra)
                            elif solver.startswith("alns"):
                                routes, wall, extra = run_alns(entry, legs, index, seglen, lam, seconds, seed, 6 if solver == "alns6" else 0)
                                rec.update(extra)
                            else:
                                if p is None:
                                    p = rs.Problem(entry, graph, seglen, lam)
                                t = time.perf_counter()
                                chosen, bound, status = getattr(cs, solver)(p, seconds) if solver != "cpsat" else cs.cpsat(p, seconds, workers=args.workers, seed=seed)
                                wall = time.perf_counter() - t
                                rec.update(status=status, bound=bound, columns=len(p.columns))
                                routes = None
                                if chosen is not None:
                                    routes = [[int(c) + 1 for c in np.flatnonzero(p.M[j])] for j in chosen]
                                    # order inside a route does not matter for the pool: use its stored tour
                                    routes = [list(order) for (_, _, order) in [_tour(entry, set(r)) for r in routes]]
                            rec["wall_s"] = round(wall, 2)
                            if routes is None:
                                rec["total"] = None
                            else:
                                ok, length, shared, total = evaluate_routes(entry, legs, index, seglen, lam, routes)
                                rec.update(feasible=bool(ok), length_km=length, shared_km=shared, total=total, routes=len(routes))
                        except Exception as exc:  # keep the night going
                            rec["error"] = repr(exc)[:300]
                        with path.open("a") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(f"N{size} #{i} lam={lam} {solver} {seconds}s -> {rec.get('total')}", flush=True)


def _tour(entry, customers):
    length, order = rp.best_order(entry["dist_matrix"], customers)
    return customers, length, order


def report(args):
    import pandas as pd
    rows = [json.loads(x) for x in (Path(args.out) / "results.jsonl").read_text().splitlines()]
    df = pd.DataFrame([r for r in rows if "error" not in r and r.get("total") is not None and r.get("feasible")])
    best = df.groupby(["size", "instance", "lam"])["total"].min().rename("best")
    df = df.join(best, on=["size", "instance", "lam"])
    df["gap"] = 100 * (df["total"] / df["best"] - 1)
    table = df.groupby(["size", "lam", "solver", "seconds"]).agg(n=("gap", "size"), gap=("gap", "mean")).round(2)
    print(table.to_string())
    table.to_csv(Path(args.out) / "summary.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("--solvers", nargs="+", default=["alns", "alns6", "cpsat", "scip", "highs"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[50, 70])
    ap.add_argument("--lanes", action="store_true", help="penalty weight of a street segment = length / lanes per direction")
    ap.add_argument("--lams", nargs="+", type=float, default=[0.5, 2.0, 8.0])
    ap.add_argument("--seconds", nargs="+", type=float, default=[10, 60])
    ap.add_argument("--instances", default="0-23")
    ap.add_argument("--workers", type=int, default=2, help="CP-SAT threads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--city", default="almaty", help="almaty | newyork | london | tokyo")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    {"build": lambda a: build(), "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
