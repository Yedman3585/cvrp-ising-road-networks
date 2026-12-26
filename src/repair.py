"""Deterministic capacity repair for complete, slot-valid QUBO routes.

This module is intentionally separate from the raw QUBO decoder.  Experiments
must report raw annealer and annealer+repair results independently.
"""

from __future__ import annotations

from typing import Any

from .graph_loader import CVRPInstance


def _route_distance(route: list[int], instance: CVRPInstance) -> float:
    if not route:
        return 0.0
    distance = instance.dist_matrix
    total = distance[0, route[0] + 1] + distance[route[-1] + 1, 0]
    total += sum(distance[route[pos] + 1, route[pos + 1] + 1] for pos in range(len(route) - 1))
    return float(total)


def _insertion_delta(route: list[int], customer: int, position: int, instance: CVRPInstance) -> float:
    distance = instance.dist_matrix
    previous = 0 if position == 0 else route[position - 1] + 1
    following = 0 if position == len(route) else route[position] + 1
    customer_node = customer + 1
    return float(distance[previous, customer_node] + distance[customer_node, following] - distance[previous, following])


def repair_capacity(decoded: dict[str, Any], instance: CVRPInstance) -> dict[str, Any] | None:
    """Repair capacity only, preserving one visit per customer and all routes.

    The input must already satisfy exactly-once and slot-uniqueness constraints.
    The heuristic greedily relocates customers from overloaded routes to routes
    with spare capacity, using least additional travel distance.  If relocation
    is blocked, it attempts capacity-feasible pairwise swaps.  ``None`` means
    that this conservative repair could not restore capacity.
    """
    if not decoded.get("exactly_once") or not decoded.get("slot_unique"):
        return None
    routes = {vehicle: [stop[1] for stop in decoded["routes"][vehicle]]
              for vehicle in range(instance.num_vehicles)}
    demand = [float(instance.demands[customer]) for customer in instance.customers]
    capacity = float(instance.vehicle_capacity)
    tolerance = 1e-9

    def loads() -> dict[int, float]:
        return {vehicle: sum(demand[customer] for customer in route)
                for vehicle, route in routes.items()}

    route_loads = loads()
    while any(value > capacity + tolerance for value in route_loads.values()):
        overloaded = max((vehicle for vehicle in routes if route_loads[vehicle] > capacity + tolerance),
                         key=lambda vehicle: route_loads[vehicle])
        best_move: tuple[float, int, int, int] | None = None
        for source_position, customer in enumerate(routes[overloaded]):
            for target in routes:
                if target == overloaded or route_loads[target] + demand[customer] > capacity + tolerance:
                    continue
                removal = list(routes[overloaded])
                removal.pop(source_position)
                removal_delta = _route_distance(removal, instance) - _route_distance(routes[overloaded], instance)
                for target_position in range(len(routes[target]) + 1):
                    delta = removal_delta + _insertion_delta(routes[target], customer, target_position, instance)
                    candidate = (delta, source_position, target, target_position)
                    if best_move is None or candidate < best_move:
                        best_move = candidate
        if best_move is not None:
            _, source_position, target, target_position = best_move
            customer = routes[overloaded].pop(source_position)
            routes[target].insert(target_position, customer)
            route_loads = loads()
            continue

        # A direct relocation may be impossible when every non-overloaded route
        # has insufficient residual capacity.  Try a capacity-feasible swap.
        best_swap: tuple[float, int, int, int] | None = None
        for source_position, source_customer in enumerate(routes[overloaded]):
            for target in routes:
                if target == overloaded:
                    continue
                for target_position, target_customer in enumerate(routes[target]):
                    source_new = route_loads[overloaded] - demand[source_customer] + demand[target_customer]
                    target_new = route_loads[target] - demand[target_customer] + demand[source_customer]
                    if source_new > capacity + tolerance or target_new > capacity + tolerance:
                        continue
                    source_route = list(routes[overloaded]); target_route = list(routes[target])
                    source_route[source_position] = target_customer
                    target_route[target_position] = source_customer
                    delta = (_route_distance(source_route, instance) + _route_distance(target_route, instance)
                             - _route_distance(routes[overloaded], instance) - _route_distance(routes[target], instance))
                    candidate = (delta, source_position, target, target_position)
                    if best_swap is None or candidate < best_swap:
                        best_swap = candidate
        if best_swap is None:
            return None
        _, source_position, target, target_position = best_swap
        routes[overloaded][source_position], routes[target][target_position] = (
            routes[target][target_position], routes[overloaded][source_position]
        )
        route_loads = loads()

    return {
        "routes": routes,
        "loads": route_loads,
        "total_distance": sum(_route_distance(route, instance) for route in routes.values()),
    }
