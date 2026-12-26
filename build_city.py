#!/usr/bin/env python3
"""Road graphs and CVRP instances for more cities, by the same protocol as the Almaty centre sets.

    # on a machine with internet (the Mac): pip install osmnx
    python build_city.py graph     --city newyork          # OSM drive network within 4 km of road distance from the centre, largest strongly connected part
    python build_city.py instances --city newyork          # 24 instances per N in 50, 70 (capacity 60, K = ceil(N/4), demands 5..20)
    python build_city.py check     --city newyork          # sizes and a few sanity numbers, no network
    python build_city.py graph --city all ; python build_city.py instances --city all

Protocol (copied from generate_scaling_data.py, which only runs for graphs of Almaty's size because it
caches shortest paths from every node): depot = node nearest to the mean position of the largest strongly
connected component; customers = uniform sample of the other nodes; demands uniform 5..20 with a
feasible capacity assignment; distances = shortest road length in metres. Here shortest paths are
computed only from the depot and the sampled customers, so Tokyo and London work too.
Note: how almaty_center_4km.graphml was cut is not recorded in the repository. Its extent (7.1 x 7.0 km, 1314 nodes)
is what a 4 km NETWORK radius gives, so that is what is used here; check the node counts printed by `check` against it.
Outputs: city_graph_data/<city>_center_4km.graphml and data/instances/<city>4km_confirm/{N50,N70,manifest}.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CITIES = {
    # name: (latitude, longitude, instance seed, remark)
    "newyork": (40.7527, -73.9772, 51261208, "Midtown Manhattan around Grand Central: grid, one-way streets, rivers cut the area"),
    "london": (51.5080, -0.1281, 61261208, "Charing Cross: irregular, dense, many short links"),
    "tokyo": (35.6812, 139.7671, 71261208, "Tokyo Station: very dense network of narrow streets"),
    # Almaty: the graph already exists (almaty_graph_data), so `graph` is refused; `instances` works with the same protocol and a new seed
    "almaty": (43.2389, 76.9455, 41261208, "Almaty centre, the graph of the original experiments"),
}
RADIUS_M = 4000
SIZES = (50, 70)
CAPACITY = 60


def graph_file(city):
    if city == "almaty":
        return ROOT / "almaty_graph_data" / "almaty_center_4km.graphml"
    return ROOT / "city_graph_data" / f"{city}_center_4km.graphml"


def instance_dir(city):
    return ROOT / "data/instances" / f"{city}4km_confirm"


def build_graph(city):
    import osmnx as ox
    lat, lon, _, _ = CITIES[city]
    G = ox.graph_from_point((lat, lon), dist=RADIUS_M, dist_type="network", network_type="drive", simplify=True)
    G = ox.truncate.largest_component(G, strongly=True)
    out = graph_file(city)
    out.parent.mkdir(exist_ok=True)
    ox.save_graphml(G, out)
    print(f"{city}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {out}")


def feasible_demands(rng, n, vehicles):
    from src.graph_loader import has_feasible_capacity_assignment
    for _ in range(1000):
        demands = [rng.randint(5, 20) for _ in range(n)]
        if has_feasible_capacity_assignment(demands, vehicles, CAPACITY):
            return demands
    raise RuntimeError(f"no feasible demand vector for N={n}")


def build_instances(city, count, sizes, offset=0):
    import networkx as nx
    import numpy as np
    seed0 = CITIES[city][2]
    graph = nx.read_graphml(graph_file(city))
    for _, _, edge in graph.edges(data=True):
        edge["length"] = float(edge.get("length", 100.0))
    scc = sorted(max(nx.strongly_connected_components(graph), key=len))
    coords = {v: (float(graph.nodes[v]["y"]), float(graph.nodes[v]["x"])) for v in scc}
    lat = float(np.mean([c[0] for c in coords.values()]))
    lon = float(np.mean([c[1] for c in coords.values()]))
    depot = min(coords, key=lambda v: (coords[v][0] - lat) ** 2 + (coords[v][1] - lon) ** 2)
    candidates = [v for v in scc if v != depot]
    out = instance_dir(city)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"graph": str(graph_file(city).relative_to(ROOT)), "depot": depot, "sizes": list(sizes),
                "instances_per_size": count, "vehicle_capacity": CAPACITY, "seed": seed0, "seed_offset": offset, "datasets": {}}
    for n in sizes:
        vehicles = max(2, math.ceil(n / 4))
        rows = []
        for idx in range(count):
            seed = seed0 + n * 100_000 + offset + idx
            rng = random.Random(seed)
            customers = rng.sample(candidates, n)
            demands = feasible_demands(rng, n, vehicles)
            nodes = [depot] + customers
            dist = {s: nx.single_source_dijkstra_path_length(graph, s, weight="length") for s in nodes}
            matrix = [[0.0 if s == t else float(dist[s][t]) for t in nodes] for s in nodes]
            rows.append({"instance_idx": idx, "n_customers": n, "num_vehicles": vehicles, "vehicle_capacity": CAPACITY,
                         "seed": seed, "depot": depot, "customers": customers,
                         "demands": {str(c): d for c, d in zip(customers, demands)}, "demands_list": demands,
                         "dist_matrix": matrix, "capacity_audit_feasible": True})
        path = out / f"N{n}.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        manifest["datasets"][str(n)] = str(path.relative_to(ROOT))
        print(f"{city} N={n} K={vehicles}: {len(rows)} instances -> {path}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def check(city):
    import networkx as nx
    import numpy as np
    G = nx.read_graphml(graph_file(city))
    L = [float(d.get("length", 0)) for _, _, d in G.edges(data=True)]
    scc = max(nx.strongly_connected_components(G), key=len)
    xs = [float(G.nodes[v]["x"]) for v in G]
    ys = [float(G.nodes[v]["y"]) for v in G]
    print(f"{city}: nodes {G.number_of_nodes()}, edges {G.number_of_edges()}, strongly connected share {len(scc) / G.number_of_nodes():.3f}, "
          f"mean edge {np.mean(L):.0f} m, median {np.median(L):.0f} m, extent {(max(xs) - min(xs)) * 111320 * math.cos(math.radians(np.mean(ys))) / 1000:.1f} x {(max(ys) - min(ys)) * 110540 / 1000:.1f} km")
    for n in SIZES:
        f = instance_dir(city) / f"N{n}.json"
        if f.is_file():
            rows = json.loads(f.read_text())
            D = np.asarray(rows[0]["dist_matrix"])
            print(f"  N{n}: {len(rows)} instances, K={rows[0]['num_vehicles']}, instance 0 mean leg {D[D > 0].mean() / 1000:.2f} km, "
                  f"total demand {sum(rows[0]['demands_list'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["graph", "instances", "check"])
    ap.add_argument("--city", default="all", help="newyork | london | tokyo | all")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--offset", type=int, default=0, help="instances: start of the seed range (a disjoint set for tuning)")
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    args = ap.parse_args()
    cities = list(CITIES) if args.city == "all" else [args.city]
    for city in cities:
        if city not in CITIES:
            ap.error(f"unknown city {city}")
        if city == "almaty" and args.cmd == "graph":
            continue                                    # the Almaty graph is part of the repository
        {"graph": lambda c: build_graph(c), "instances": lambda c: build_instances(c, args.count, args.sizes, args.offset),
         "check": check}[args.cmd](city)


if __name__ == "__main__":
    main()
