"""Backend-agnostic CVRP model for Ising machines (Amplify AE, Toshiba SQBM+).

Variables: x[t, u, k] = 1 if vehicle k is at node u in position t; u = 0 is the
depot. Every (t, k) holds exactly one node, so on every assignment that satisfies
the constraints the objective equals the driven distance (scaled by max distance).

Constraints are handed to the Amplify SDK as constraints, not as hand-built
penalties, so each backend can take them in its own way:
  * Amplify AE, "Constraint" mode: only x is sent (no capacity slack bits) and
    the engine builds the penalties and their weights itself;
  * QUBO modes (AE "Qubo", SQBM+ "Qubo", local SA/SQA): the SDK adds penalties
    and capacity slack bits; the constraint weight is ours to choose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from amplify import (ConstraintList, Model, ToshibaSQBM2Client, VariableGenerator,
                     einsum, less_equal, one_hot, solve)


def capacity_stop_bound(demands: np.ndarray, capacity: int) -> int:
    """Largest number of customers any capacity-feasible route can serve."""
    return int((np.cumsum(np.sort(demands)) <= capacity).sum())


@dataclass
class IsingCVRP:
    model: Model
    x: Any                    # PolyArray, shape (T, N + 1, K)
    dist: np.ndarray          # (N + 1, N + 1), metres, directed
    demands: np.ndarray       # (N,), integers
    capacity: int
    N: int
    K: int
    T: int
    scale: float              # objective = metres / scale

    @property
    def num_logical(self) -> int:
        return self.T * (self.N + 1) * self.K

    def route_length(self, routes: list[list[int]]) -> float:
        """Metres driven; routes hold node indices 1..N, depot implied."""
        total = 0.0
        for route in routes:
            path = [0, *route, 0]
            total += sum(self.dist[a, b] for a, b in zip(path, path[1:]))
        return float(total)

    def encode(self, routes: list[list[int]]) -> np.ndarray:
        """Routes (node indices 1..N) -> binary array of shape (T, N + 1, K)."""
        if len(routes) > self.K or any(len(r) > self.T for r in routes):
            raise ValueError("routes do not fit into K vehicles with T positions")
        values = np.zeros((self.T, self.N + 1, self.K), dtype=np.int8)
        for k in range(self.K):
            route = routes[k] if k < len(routes) else []
            for t in range(self.T):
                values[t, route[t] if t < len(route) else 0, k] = 1
        return values

    def decode(self, values: np.ndarray) -> dict[str, Any]:
        """Same dictionary layout as QUBOResult.decode_solution (for repair_capacity)."""
        values = np.asarray(values).reshape(self.T, self.N + 1, self.K) > 0.5
        routes = {k: [] for k in range(self.K)}
        visits = values[:, 1:, :].sum(axis=(0, 2))
        slot_unique = bool((values[:, 1:, :].sum(axis=1) <= 1).all())
        for k in range(self.K):
            for t in range(self.T):
                for node in np.flatnonzero(values[t, 1:, k]):
                    routes[k].append((t, int(node), None))
        loads = {k: int(sum(self.demands[s[1]] for s in routes[k])) for k in routes}
        exactly_once = bool((visits == 1).all())
        capacity_ok = all(load <= self.capacity for load in loads.values())
        return {
            "routes": routes,
            "loads": loads,
            "exactly_once": exactly_once,
            "slot_unique": slot_unique,
            "capacity_ok": capacity_ok,
            "model_satisfied": bool(exactly_once and capacity_ok and (values.sum(axis=1) == 1).all()),
            "feasible": bool(exactly_once and slot_unique and capacity_ok),
            "total_distance": self.route_length([[s[1] + 1 for s in routes[k]] for k in range(self.K)]),
        }

    def to_qubo(self) -> tuple[np.ndarray, float]:
        """The QUBO the SDK builds for QUBO-only machines (nothing is sent).

        Returns (upper-triangular Q, constant). The first ``num_logical`` rows are
        x in C order; the remaining rows are the SDK's capacity slack bits.
        """
        converted = solve(self.model, ToshibaSQBM2Client(), dry_run=True).intermediate
        poly = converted.model.to_unconstrained_poly()
        ids = [v.id for v in poly.variables]
        logical = list(range(self.num_logical))
        order = logical + sorted(set(ids) - set(logical))
        position = {var: pos for pos, var in enumerate(order)}
        Q = np.zeros((len(order), len(order)))
        constant = 0.0
        for key, coefficient in poly.as_dict().items():
            if len(key) == 0:
                constant += coefficient
                continue
            a, b = position[key[0]], position[key[-1]]
            Q[min(a, b), max(a, b)] += coefficient
        return Q, constant


def build_model(dist_matrix, demands, capacity, num_vehicles: int,
                max_stops: int | None = None, weight: float | None = None,
                capacity_weight: float = 0.5) -> IsingCVRP:
    """Build the model.

    Args:
        max_stops: positions per vehicle. None = capacity_stop_bound (never cuts
            off a capacity-feasible route).
        weight: penalty of a broken one-hot constraint in QUBO modes, in units of
            the scaled objective. Leave None for AE "Constraint" mode, which sets
            all weights itself.
        capacity_weight: QUBO modes only. Penalty of exceeding a vehicle by one
            average demand. The SDK's capacity penalty is the squared excess in
            demand units, so without this rescaling its coefficients are hundreds
            of times larger than the objective and annealing finds nothing.
    """
    dist = np.asarray(dist_matrix, dtype=float)
    demands_float = np.asarray(demands, dtype=float)
    if not np.allclose(demands_float, np.rint(demands_float)) or abs(capacity - round(capacity)) > 1e-9:
        raise ValueError("demands and capacity must be integers (rescale them first)")
    demands_int = np.rint(demands_float).astype(int)
    capacity = int(round(capacity))
    N, K = len(demands_int), int(num_vehicles)
    if dist.shape != (N + 1, N + 1):
        raise ValueError("distance matrix does not match the demands")
    T = int(max_stops or capacity_stop_bound(demands_int, capacity))
    if T * K < N:
        raise ValueError(f"T={T} positions on K={K} vehicles cannot hold {N} customers")

    scale = float(dist.max())
    D = dist / scale
    np.fill_diagonal(D, 0.0)
    x = VariableGenerator().array("Binary", (T, N + 1, K))   # variable ids 0 .. T(N+1)K-1

    objective = einsum("u,uk->", D[0, :], x[0]) + einsum("u,uk->", D[:, 0], x[T - 1])
    if T > 1:
        objective += einsum("uv,tuk,tvk->", D, x[:-1], x[1:])

    visits = [one_hot(x[:, u, :].sum()) for u in range(1, N + 1)]          # each customer once
    slots = [one_hot(x[t, :, k].sum()) for t in range(T) for k in range(K)]  # one node per position
    loads = [less_equal((x[:, 1:, k] * demands_int).sum(), capacity) for k in range(K)]
    if weight is not None:
        for constraint in (*visits, *slots):
            constraint.weight = float(weight)
        for constraint in loads:
            constraint.weight = float(capacity_weight) / float(demands_int.mean()) ** 2
    constraints = ConstraintList()
    for constraint in (*visits, *slots, *loads):
        constraints += constraint

    return IsingCVRP(model=Model(objective, constraints), x=x, dist=dist, demands=demands_int,
                     capacity=capacity, N=N, K=K, T=T, scale=scale)
