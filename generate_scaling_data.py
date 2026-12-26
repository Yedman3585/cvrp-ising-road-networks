#!/usr/bin/env python3
"""Generate held-out, capacity-feasible CVRP test sets for scaling studies."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import networkx as nx
import numpy as np

from src.graph_loader import has_feasible_capacity_assignment


def parse_sizes(value: str) -> list[int]:
    sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("sizes must be a comma-separated list of positive integers")
    return sizes


def sample_demands(rng: random.Random, n_customers: int, vehicles: int, capacity: int) -> list[int]:
    for _ in range(1_000):
        demands = [rng.randint(5, 20) for _ in range(n_customers)]
        if has_feasible_capacity_assignment(demands, vehicles, capacity):
            return demands
    raise RuntimeError(f"Could not sample a feasible demand vector for N={n_customers}, K={vehicles}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate held-out CVRP scaling datasets")
    parser.add_argument(
        "--graph", type=Path,
        default=Path("almaty_graph_data/almaty_small_1km.graphml"),
        help="GraphML road graph; the repository ships almaty_small_1km.graphml",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/scaling"))
    parser.add_argument("--sizes", type=parse_sizes, default=[5, 10, 15, 20, 25, 30])
    parser.add_argument("--instances-per-size", type=int, default=50)
    parser.add_argument("--vehicle-capacity", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    if args.instances_per_size <= 0 or args.vehicle_capacity <= 0:
        parser.error("instances-per-size and vehicle-capacity must be positive")

    if not args.graph.is_file():
        raise FileNotFoundError(
            f"Road graph not found: {args.graph}. Pass an existing GraphML path with --graph."
        )
    graph = nx.read_graphml(args.graph)
    for _, _, edge in graph.edges(data=True):
        edge["length"] = float(edge.get("length", 100.0))
    scc = sorted(max(nx.strongly_connected_components(graph), key=len))
    coords = {node: (float(graph.nodes[node]["y"]), float(graph.nodes[node]["x"]))
              for node in scc if "x" in graph.nodes[node] and "y" in graph.nodes[node]}
    if not coords:
        raise RuntimeError("No coordinates found in largest strongly connected component")
    latitude = float(np.mean([point[0] for point in coords.values()]))
    longitude = float(np.mean([point[1] for point in coords.values()]))
    depot = min(coords, key=lambda node: (coords[node][0] - latitude) ** 2 +
                      (coords[node][1] - longitude) ** 2)
    candidates = [node for node in scc if node != depot and node in coords]

    print(f"Graph: {args.graph} | SCC nodes: {len(scc)} | depot: {depot}")
    print("Caching all-pairs source distances in the SCC...")
    shortest_paths = {
        source: nx.single_source_dijkstra_path_length(graph, source, weight="length")
        for source in scc
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "graph": str(args.graph), "depot": depot, "sizes": args.sizes,
        "instances_per_size": args.instances_per_size,
        "vehicle_capacity": args.vehicle_capacity, "seed": args.seed,
        "datasets": {},
    }
    for n_customers in args.sizes:
        if n_customers > len(candidates):
            raise ValueError(f"N={n_customers} exceeds available road nodes")
        vehicles = max(2, math.ceil(n_customers / 4))
        rows = []
        for instance_idx in range(args.instances_per_size):
            instance_seed = args.seed + n_customers * 100_000 + instance_idx
            rng = random.Random(instance_seed)
            customers = rng.sample(candidates, n_customers)
            demands_list = sample_demands(rng, n_customers, vehicles, args.vehicle_capacity)
            nodes = [depot] + customers
            matrix = [[0.0 if source == target else float(shortest_paths[source][target])
                       for target in nodes] for source in nodes]
            rows.append({
                "instance_idx": instance_idx,
                "n_customers": n_customers,
                "num_vehicles": vehicles,
                "vehicle_capacity": args.vehicle_capacity,
                "seed": instance_seed,
                "depot": depot,
                "customers": customers,
                "demands": {str(customer): demand for customer, demand in zip(customers, demands_list)},
                "demands_list": demands_list,
                "dist_matrix": matrix,
                "capacity_audit_feasible": True,
            })
        output_path = args.output_dir / f"N{n_customers}.json"
        output_path.write_text(json.dumps(rows), encoding="utf-8")
        manifest["datasets"][str(n_customers)] = str(output_path)
        print(f"N={n_customers:2d} K={vehicles}: wrote {len(rows)} instances -> {output_path}")
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
