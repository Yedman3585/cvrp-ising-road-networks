"""
Load Almaty road network graphs and prepare them for CVRP experiments.

Converts OSMnx GraphML to NetworkX, computes shortest-path distance matrices
on customer subsets, and generates CVRP instances.
"""

from __future__ import annotations

import json
import random
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

try:
    import networkx as nx
except ImportError:  # Lightweight validation tooling does not need NetworkX.
    nx = None


def _require_networkx() -> None:
    if nx is None:
        raise ImportError(
            "NetworkX is required for road-graph operations. Install project dependencies with: "
            "python -m pip install -r requirements.txt"
        )


@dataclass
class CVRPInstance:
    """A single CVRP problem instance on a road network subgraph."""
    graph: nx.DiGraph                    # full road network
    depot: int                           # depot node id
    customers: list[int]                 # customer node ids
    demands: dict[int, float]            # node -> demand
    vehicle_capacity: float              # Q
    num_vehicles: int                    # K
    dist_matrix: np.ndarray              # (N+1) x (N+1) shortest-path distances
    node_list: list[int]                 # [depot] + customers, index matches dist_matrix
    coords: dict[int, tuple[float, float]]  # node -> (lat, lon)

    @property
    def n_customers(self) -> int:
        return len(self.customers)

    @property
    def total_demand(self) -> float:
        return sum(self.demands[c] for c in self.customers)

    def __repr__(self):
        return (f"CVRPInstance(customers={self.n_customers}, vehicles={self.num_vehicles}, "
                f"capacity={self.vehicle_capacity}, total_demand={self.total_demand:.1f})")


def has_feasible_capacity_assignment(
    demands: list[float],
    num_vehicles: int,
    capacity: float,
) -> bool:
    """Return whether demands admit a capacity-feasible vehicle assignment.

    This exact, symmetry-pruned bin-packing check is intentionally used only
    during instance generation/auditing, not within the annealer loop.  It
    prevents a dataset from labelling intrinsically infeasible CVRP instances as
    annealer failures.
    """
    if num_vehicles <= 0 or capacity <= 0:
        return False
    tolerance = 1e-9
    ordered = sorted((float(demand) for demand in demands), reverse=True)
    if any(demand < -tolerance or demand > capacity + tolerance for demand in ordered):
        return False
    if sum(ordered) > num_vehicles * capacity + tolerance:
        return False

    loads = [0.0] * num_vehicles

    def place(position: int) -> bool:
        if position == len(ordered):
            return True
        demand = ordered[position]
        seen_loads: set[float] = set()
        for vehicle in range(num_vehicles):
            # Vehicles with equal current loads are symmetric branches.
            key = round(loads[vehicle], 9)
            if key in seen_loads:
                continue
            seen_loads.add(key)
            if loads[vehicle] + demand <= capacity + tolerance:
                loads[vehicle] += demand
                if place(position + 1):
                    return True
                loads[vehicle] -= demand
        return False

    return place(0)


def load_graphml(path: str) -> nx.DiGraph:
    """Load an OSMnx-saved GraphML file."""
    _require_networkx()
    G = nx.read_graphml(path)
    # Convert edge lengths to float
    for u, v, data in G.edges(data=True):
        if 'length' in data:
            data['length'] = float(data['length'])
        else:
            data['length'] = 100.0  # default 100m if missing
    # Store coordinates
    for node, data in G.nodes(data=True):
        if 'x' in data and 'y' in data:
            data['x'] = float(data['x'])
            data['y'] = float(data['y'])
    return G


def compute_distance_matrix(G: nx.DiGraph, nodes: list[int]) -> np.ndarray:
    """
    Compute shortest-path distance matrix between a subset of nodes.
    Uses Dijkstra on the full graph with 'length' edge weights.
    Returns matrix in meters. Unreachable pairs get a large penalty (1e8).
    """
    _require_networkx()
    n = len(nodes)
    node_set = set(nodes)
    dist = np.full((n, n), 1e8)
    np.fill_diagonal(dist, 0.0)

    for i, src in enumerate(nodes):
        try:
            lengths = nx.single_source_dijkstra_path_length(G, src, weight='length')
            for j, tgt in enumerate(nodes):
                if tgt in lengths:
                    dist[i, j] = lengths[tgt]
        except nx.NetworkXError:
            pass  # isolated node

    return dist


def generate_cvrp_instance(
    G: nx.DiGraph,
    n_customers: int = 10,
    num_vehicles: int = 3,
    capacity: float = 50.0,
    demand_range: tuple[float, float] = (5.0, 20.0),
    seed: int = 42,
) -> CVRPInstance:
    """
    Generate a random CVRP instance on the graph.

    Picks a depot near the graph centroid and random customer nodes
    from the largest strongly connected component.
    """
    _require_networkx()
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)

    # Work on largest SCC for connectivity
    sccs = list(nx.strongly_connected_components(G))
    largest_scc = max(sccs, key=len)
    scc_nodes = list(largest_scc)

    # Find centroid for depot
    coords = {}
    for n in scc_nodes:
        data = G.nodes[n]
        if 'x' in data and 'y' in data:
            coords[n] = (data['y'], data['x'])  # lat, lon

    if not coords:
        raise ValueError("Graph nodes have no coordinates")

    lats = [c[0] for c in coords.values()]
    lons = [c[1] for c in coords.values()]
    centroid = (np.mean(lats), np.mean(lons))

    # Depot = node closest to centroid
    depot = min(coords.keys(),
                key=lambda n: (coords[n][0] - centroid[0])**2 + (coords[n][1] - centroid[1])**2)

    # Customers = random sample (excluding depot)
    candidates = [n for n in scc_nodes if n != depot and n in coords]
    if len(candidates) < n_customers:
        raise ValueError(f"Not enough nodes: {len(candidates)} < {n_customers}")

    customers = rng.sample(candidates, n_customers)

    # Draw demands until an exact capacity-packing check confirms feasibility.
    # Checking only total demand is not sufficient for a bin-packing CVRP.
    demands = {}
    for _ in range(1_000):
        candidate = {c: round(np_rng.uniform(*demand_range), 1) for c in customers}
        if has_feasible_capacity_assignment(list(candidate.values()), num_vehicles, capacity):
            demands = candidate
            break
    if not demands:
        raise RuntimeError(
            "Could not sample a capacity-feasible demand vector after 1,000 attempts; "
            "increase vehicles/capacity or lower the demand range."
        )

    # Compute distance matrix
    node_list = [depot] + customers
    dist_matrix = compute_distance_matrix(G, node_list)

    return CVRPInstance(
        graph=G,
        depot=depot,
        customers=customers,
        demands=demands,
        vehicle_capacity=capacity,
        num_vehicles=num_vehicles,
        dist_matrix=dist_matrix,
        node_list=node_list,
        coords=coords,
    )


if __name__ == "__main__":
    # Quick test
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "almaty_graph_data/almaty_small_1km.graphml"
    print(f"Loading {path}...")
    G = load_graphml(path)
    print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

    inst = generate_cvrp_instance(G, n_customers=8, num_vehicles=2, capacity=60)
    print(f"  Instance: {inst}")
    print(f"  Distance matrix shape: {inst.dist_matrix.shape}")
    print(f"  Demands: {inst.demands}")
    print(f"  Max distance: {inst.dist_matrix[inst.dist_matrix < 1e7].max():.0f}m")
