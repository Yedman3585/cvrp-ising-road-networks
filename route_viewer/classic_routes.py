#!/usr/bin/env python3
"""Classical routes for the viewer: OR-Tools and HGS (PyVRP) re-runs that KEEP the routes, and the large scenes.

The experiment logs store only lengths for OR-Tools (ortools_m) and, for HGS, routes only at the 10 s reference. The viewer needs the
routes, so the solvers are run again on the stored instances with the same calls as in the experiments:

    OR-Tools   benchmark_ortools.solve_ortools(parse_instance(entry, i), seconds)           (path-cheapest-arc + guided local search)
    HGS        reference_hgs.solve(entry, seconds, None, 3)                                   (PyVRP, no stop limit, seed 3)

Both are limited by wall-clock time, so a re-run on another machine gives a slightly different result than the logged one;
every record keeps the length of the routes it stores, and the exporter prints the difference from the logged value.

    python route_viewer/classic_routes.py rerun --city almaty newyork        # about 12 min per two cities on two cores
    python route_viewer/classic_routes.py large --city almaty                # N = 200 and 500, 1 instance, HGS and OR-Tools, 60 s

Output: experiments/cities_cvrp/<city>/viewer_routes/{classic_routes,large}.jsonl  (resumes; one JSON line per solve)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CITIES = ("almaty", "newyork", "london", "tokyo")
SIZES = (20, 30, 50, 70)
TIMES_S = (1, 2, 5, 10)
LIMIT = 8                          # instances 0-7, as in the anytime experiment
LARGE_SIZES = (200, 500)
LARGE_SECONDS = 60
CAPACITY = 60
LARGE_SEED = {"almaty": 41261208, "newyork": 51261208, "london": 61261208, "tokyo": 71261208}   # same base seeds as build_city.py


def gen_dir(city):
    return ROOT / "data" / "instances" / f"{city}4km_gen"


def out_dir(city):
    return ROOT / "experiments" / "cities_cvrp" / city / "viewer_routes"


def graph_file(city):
    return ROOT / ("almaty_graph_data/almaty_center_4km.graphml" if city == "almaty" else f"city_graph_data/{city}_center_4km.graphml")


def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def route_length(entry, routes):
    D = entry["dist_matrix"]
    return float(sum(D[a][b] for r in routes for a, b in zip([0, *r], [*r, 0])))


def check(entry, routes):
    n = len(entry["demands_list"])
    assert sorted(c for r in routes for c in r) == list(range(1, n + 1)), "customers not visited exactly once"
    assert len(routes) <= entry["num_vehicles"], "too many vehicles"
    assert all(sum(entry["demands_list"][c - 1] for c in r) <= entry["vehicle_capacity"] for r in routes), "capacity"


def run_ortools(entry, index, seconds):
    from benchmark_ortools import parse_instance, solve_ortools
    started = time.perf_counter()
    r = solve_ortools(parse_instance(entry, index), seconds)
    if r.get("status") != "feasible":
        return None
    routes = [[x for x in route["nodes"] if x != 0] for route in r["routes"]]
    return [x for x in routes if x], time.perf_counter() - started


def run_hgs(entry, seconds):
    from reference_hgs import solve
    started = time.perf_counter()
    r = solve(entry, seconds, None, 3)
    if not r["feasible"]:
        return None
    return r["routes"], time.perf_counter() - started


def record(city, size, instance, method, seconds, entry, routes, elapsed, **extra):
    check(entry, routes)
    return {"city": city, "size": size, "instance": instance, "method": method, "seconds": seconds,
            "length_m": route_length(entry, routes), "routes": routes, "elapsed_s": round(elapsed, 3),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), **extra}


def rerun(args):
    import importlib.metadata as md
    versions = {"ortools": md.version("ortools"), "pyvrp": md.version("pyvrp")}
    for city in args.city:
        path = out_dir(city) / "classic_routes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["size"], r["instance"], r["method"], r["seconds"]) for r in read_jsonl(path)}
        with path.open("a") as log:
            for size in SIZES:
                entries = {e["instance_idx"]: e for e in json.loads((gen_dir(city) / f"N{size}.json").read_text())}
                for instance in range(LIMIT):
                    entry = entries[instance]
                    for seconds in TIMES_S:
                        for method in ("ortools", "hgs"):
                            if method == "hgs" and seconds == 10:
                                continue                                  # 10 s HGS routes are in reference_hgs.jsonl (matched_10s)
                            if (size, instance, method, seconds) in done:
                                continue
                            out = run_ortools(entry, instance, seconds) if method == "ortools" else run_hgs(entry, seconds)
                            if out is None:
                                print(city, size, instance, method, seconds, "no feasible solution", flush=True)
                                continue
                            rec = record(city, size, instance, method, seconds, entry, out[0], out[1], versions=versions)
                            log.write(json.dumps(rec) + "\n")
                            log.flush()
                            print(f"{city} N={size} #{instance} {method} {seconds} s: {rec['length_m']:.0f} m", flush=True)


# ------------------------------------------------------------------ large scenes (classical only)
def build_large_instance(city, size, index=0):
    """The protocol of build_city.py: depot = node nearest the mean position of the largest strongly connected part, customers = uniform sample
    of the other nodes, demands uniform 5..20 (capacity 60, K = ceil(N/4)), distances = shortest road length in metres."""
    import networkx as nx
    import numpy as np
    from src.graph_loader import has_feasible_capacity_assignment
    graph = nx.read_graphml(graph_file(city))
    for _, _, e in graph.edges(data=True):
        e["length"] = float(e.get("length", 100.0))
    scc = sorted(max(nx.strongly_connected_components(graph), key=len))
    coords = {v: (float(graph.nodes[v]["y"]), float(graph.nodes[v]["x"])) for v in scc}
    lat = float(np.mean([c[0] for c in coords.values()]))
    lon = float(np.mean([c[1] for c in coords.values()]))
    depot = min(coords, key=lambda v: (coords[v][0] - lat) ** 2 + (coords[v][1] - lon) ** 2)
    candidates = [v for v in scc if v != depot]
    vehicles = max(2, math.ceil(size / 4))
    seed = LARGE_SEED[city] + size * 100_000 + 5_000 + index                 # 5000: a seed range of its own, disjoint from the gen/confirm sets
    rng = random.Random(seed)
    customers = rng.sample(candidates, size)
    for _ in range(1000):
        demands = [rng.randint(5, 20) for _ in range(size)]
        if has_feasible_capacity_assignment(demands, vehicles, CAPACITY):
            break
    else:
        raise RuntimeError("no feasible demand vector")
    nodes = [depot] + customers
    dist = {s: nx.single_source_dijkstra_path_length(graph, s, weight="length") for s in nodes}
    matrix = [[0.0 if s == t else float(dist[s][t]) for t in nodes] for s in nodes]
    return {"instance_idx": index, "n_customers": size, "num_vehicles": vehicles, "vehicle_capacity": CAPACITY, "seed": seed, "depot": depot,
            "customers": customers, "demands": {str(c): d for c, d in zip(customers, demands)}, "demands_list": demands,
            "dist_matrix": matrix, "capacity_audit_feasible": True}


def large(args):
    import importlib.metadata as md
    versions = {"ortools": md.version("ortools"), "pyvrp": md.version("pyvrp")}
    for city in args.city:
        folder = out_dir(city)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "large.jsonl"
        done = {(r["size"], r["method"]) for r in read_jsonl(path)}
        for size in LARGE_SIZES:
            inst_path = ROOT / "data" / "instances" / f"{city}4km_large" / f"N{size}.json"
            if inst_path.is_file():
                entry = json.loads(inst_path.read_text())[0]
            else:
                entry = build_large_instance(city, size)
                inst_path.parent.mkdir(parents=True, exist_ok=True)
                inst_path.write_text(json.dumps([entry]))
            with path.open("a") as log:
                for method in ("hgs", "ortools"):
                    if (size, method) in done:
                        continue
                    out = run_hgs(entry, args.seconds) if method == "hgs" else run_ortools(entry, 0, args.seconds)
                    if out is None:
                        print(city, size, method, "no feasible solution", flush=True)
                        continue
                    rec = record(city, size, 0, method, args.seconds, entry, out[0], out[1], versions=versions)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(f"{city} N={size} {method} {args.seconds} s: {rec['length_m']:.0f} m, {len(out[0])} routes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["rerun", "large"])
    p.add_argument("--city", nargs="+", default=list(CITIES), choices=CITIES)
    p.add_argument("--seconds", type=float, default=LARGE_SECONDS, help="large: time limit per solver")
    args = p.parse_args()
    {"rerun": rerun, "large": large}[args.cmd](args)


if __name__ == "__main__":
    main()
