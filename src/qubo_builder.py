"""
QUBO matrix construction for CVRP.

Formulation:
  Binary variables x[i, k, t] = 1 if customer i visited by vehicle k at step t.
  - i in {0..N-1} (customers, 0-indexed within the customer list)
  - k in {0..K-1} (vehicles)
  - t in {0..T-1} (time steps per route)

  Index mapping: var_idx(i, k, t) = i * K * T + k * T + t

Objective:
  Minimize total route distance = sum of distances between consecutive stops.

Constraints (penalty terms):
  C1: Each customer visited exactly once: sum_{k,t} x[i,k,t] = 1  for all i
  C2: At most one customer per (k,t) slot: sum_i x[i,k,t] <= 1    for all k,t
  C3: Vehicle capacity: sum_{i,t} d_i * x[i,k,t] <= Q              for all k

The penalty weights (lambda_1, lambda_2, lambda_3) are the key hyperparameters
that the GNN will learn to predict.
"""

import numpy as np
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from .graph_loader import CVRPInstance


@dataclass
class QUBOResult:
    """Result of QUBO matrix construction."""
    Q: np.ndarray              # QUBO matrix (num_vars x num_vars)
    num_vars: int              # total number of binary variables
    N: int                     # number of customers
    K: int                     # number of vehicles
    T: int                     # max stops per vehicle
    penalties: dict[str, float]  # lambda values used
    instance: CVRPInstance      # original instance
    num_assignment_vars: int    # x[i, k, t] variables before slack variables
    slack_weights: tuple[int, ...]  # integer encoding of unused vehicle capacity
    capacity_scale: int         # demand/capacity multiplier used for integer slack

    def var_idx(self, i: int, k: int, t: int) -> int:
        """Map (customer, vehicle, step) to variable index."""
        return i * self.K * self.T + k * self.T + t

    def slack_idx(self, k: int, bit: int) -> int:
        """Map a vehicle's unused-capacity slack bit to a QUBO index."""
        return self.num_assignment_vars + k * len(self.slack_weights) + bit

    def decode_solution(self, x: np.ndarray) -> dict:
        """
        Decode binary vector x into routes.
        Returns dict with routes, total_distance, feasibility info.
        """
        routes = {k: [] for k in range(self.K)}
        customer_assignment_count = np.zeros(self.N, dtype=np.int64)
        slot_assignment_count = np.zeros((self.K, self.T), dtype=np.int64)

        for k in range(self.K):
            for t in range(self.T):
                for i in range(self.N):
                    idx = self.var_idx(i, k, t)
                    if x[idx] > 0.5:
                        routes[k].append((t, i, self.instance.customers[i]))
                        customer_assignment_count[i] += 1
                        slot_assignment_count[k, t] += 1

            # Sort by time step
            routes[k].sort(key=lambda x: x[0])

        # Compute total distance
        dist = self.instance.dist_matrix
        total_dist = 0.0
        for k in range(self.K):
            if not routes[k]:
                continue
            # Depot -> first customer
            first_cust_idx = routes[k][0][1] + 1  # +1 because depot is index 0
            total_dist += dist[0, first_cust_idx]
            # Between consecutive customers
            for j in range(1, len(routes[k])):
                prev_idx = routes[k][j-1][1] + 1
                curr_idx = routes[k][j][1] + 1
                total_dist += dist[prev_idx, curr_idx]
            # Last customer -> depot
            last_cust_idx = routes[k][-1][1] + 1
            total_dist += dist[last_cust_idx, 0]

        # Check every CVRP constraint explicitly.  A set of visited customers is
        # insufficient: it would accept a solution that visits every customer at
        # least once while duplicating one or more customers in other slots.
        all_visited = bool(np.all(customer_assignment_count >= 1))
        exactly_once = bool(np.all(customer_assignment_count == 1))
        slot_unique = bool(np.all(slot_assignment_count <= 1))
        duplicate_customers = int(np.count_nonzero(customer_assignment_count > 1))
        overloaded_slots = int(np.count_nonzero(slot_assignment_count > 1))
        capacity_ok = True
        for k in range(self.K):
            load = sum(self.instance.demands[self.instance.customers[r[1]]]
                       for r in routes[k])
            if load > self.instance.vehicle_capacity:
                capacity_ok = False

        return {
            'routes': routes,
            'total_distance': total_dist,
            'all_visited': all_visited,
            'exactly_once': exactly_once,
            'slot_unique': slot_unique,
            'capacity_ok': capacity_ok,
            'feasible': exactly_once and slot_unique and capacity_ok,
            'n_visited': int(np.count_nonzero(customer_assignment_count >= 1)),
            'n_assignments': int(customer_assignment_count.sum()),
            'duplicate_customers': duplicate_customers,
            'overloaded_slots': overloaded_slots,
        }


def _capacity_integer_encoding(demands: list[float], capacity: float) -> tuple[list[int], int, int]:
    """Convert decimal demands to exact integer units for a binary slack QUBO."""
    # ``normalize`` removes insignificant trailing zeros, so 60 and 60.0 use
    # the same six-bit slack representation rather than needlessly scaling the
    # latter to 600 integer units.
    values = [Decimal(str(value)).normalize() for value in [*demands, capacity]]
    places = max(max(0, -value.as_tuple().exponent) for value in values)
    scale = 10 ** places
    demand_units = [int(value * scale) for value in values[:-1]]
    capacity_units = int(values[-1] * scale)
    if capacity_units <= 0 or any(value < 0 for value in demand_units):
        raise ValueError("Vehicle capacity must be positive and demands must be non-negative")
    return demand_units, capacity_units, scale


def _bounded_binary_weights(limit: int) -> tuple[int, ...]:
    """Weights that represent every integer in [0, limit] without overshoot."""
    if limit < 0:
        raise ValueError("Slack limit must be non-negative")
    weights: list[int] = []
    covered = 0
    next_weight = 1
    while covered < limit:
        weight = min(next_weight, limit - covered)
        weights.append(weight)
        covered += weight
        next_weight *= 2
    return tuple(weights)


def build_cvrp_qubo(
    instance: CVRPInstance,
    max_steps_per_vehicle: Optional[int] = None,
    lambda_visit: float = 1.0,
    lambda_slot: float = 1.0,
    lambda_capacity: float = 0.5,
    dist_scale: float = 1e-4,
) -> QUBOResult:
    """
    Build the QUBO matrix for a CVRP instance.

    Args:
        instance: CVRPInstance with distance matrix and demands
        max_steps_per_vehicle: T, defaults to N // K + 3
        lambda_visit: penalty weight for "each customer visited once"
        lambda_slot: penalty weight for "at most one customer per slot"
        lambda_capacity: penalty weight for capacity constraints
        dist_scale: scaling factor for distances (to balance with penalties)

    Returns:
        QUBOResult with the Q matrix and metadata
    """
    N = instance.n_customers
    K = instance.num_vehicles
    T = max_steps_per_vehicle or (N // K + 3)

    num_assignment_vars = N * K * T
    raw_demands = [instance.demands[c] for c in instance.customers]
    demand_units, capacity_units, capacity_scale = _capacity_integer_encoding(
        raw_demands, instance.vehicle_capacity
    )
    slack_weights = _bounded_binary_weights(capacity_units)
    num_vars = num_assignment_vars + K * len(slack_weights)
    Q = np.zeros((num_vars, num_vars))

    def idx(i, k, t):
        return i * K * T + k * T + t

    def slack_idx(k, bit):
        return num_assignment_vars + k * len(slack_weights) + bit

    dist = instance.dist_matrix  # (N+1) x (N+1), index 0 = depot

    # === Objective: minimize total route distance ===
    # Distance between consecutive stops within each vehicle route
    for k in range(K):
        for t in range(T - 1):
            for i in range(N):
                for j in range(N):
                    if i == j:
                        continue
                    # x[i,k,t] * x[j,k,t+1] * d(customer_i, customer_j)
                    ci = i + 1  # customer index in dist_matrix (0 = depot)
                    cj = j + 1
                    d = dist[ci, cj] * dist_scale
                    a, b = idx(i, k, t), idx(j, k, t + 1)
                    if a <= b:
                        Q[a, b] += d
                    else:
                        Q[b, a] += d

        # Depot -> first stop
        for i in range(N):
            ci = i + 1
            d = dist[0, ci] * dist_scale
            a = idx(i, k, 0)
            Q[a, a] += d  # linear term

        # Last stop -> depot
        for i in range(N):
            ci = i + 1
            d = dist[ci, 0] * dist_scale
            a = idx(i, k, T - 1)
            Q[a, a] += d

    # === C1: Each customer visited exactly once ===
    # (sum_{k,t} x[i,k,t] - 1)^2 = sum sum x*x - 2*sum x + 1
    for i in range(N):
        vars_i = [idx(i, k, t) for k in range(K) for t in range(T)]
        # Quadratic: x_a * x_b for a != b
        for a_pos in range(len(vars_i)):
            for b_pos in range(a_pos + 1, len(vars_i)):
                a, b = vars_i[a_pos], vars_i[b_pos]
                if a > b:
                    a, b = b, a
                Q[a, b] += 2.0 * lambda_visit
            # Linear: x_a^2 - 2*x_a = -x_a (since x^2 = x for binary)
            a = vars_i[a_pos]
            Q[a, a] -= 1.0 * lambda_visit  # from x^2 - 2x = -x

    # === C2: At most one customer per (k,t) slot ===
    # We use equality with a slack: sum_i x[i,k,t] <= 1
    # Simpler: penalize pairs (sum_i x[i,k,t])*(sum_j x[j,k,t]) for i!=j
    for k in range(K):
        for t in range(T):
            for i in range(N):
                for j in range(i + 1, N):
                    a, b = idx(i, k, t), idx(j, k, t)
                    if a > b:
                        a, b = b, a
                    Q[a, b] += 2.0 * lambda_slot

    # === C3: Vehicle capacity ===
    # Encode load_k <= Q exactly with non-negative binary slack:
    #   (sum_i,t (d_i/Q) x_i,k,t + sum_b (w_b/Q) s_k,b - 1)^2.
    # The bounded weights represent every integer unused capacity from 0 to Q,
    # so any (and only) capacity-feasible assignment can attain zero penalty.
    # Normalising by Q is essential: otherwise terms in demand units dominate
    # visit/slot penalties by orders of magnitude and make their learned
    # weights non-transferable across capacity scales.
    for k in range(K):
        vars_k: list[tuple[int, float]] = []
        for i in range(N):
            for t in range(T):
                vars_k.append((idx(i, k, t), demand_units[i] / capacity_units))
        vars_k.extend((slack_idx(k, bit), weight / capacity_units)
                      for bit, weight in enumerate(slack_weights))

        for a_pos in range(len(vars_k)):
            va, da = vars_k[a_pos]
            Q[va, va] += lambda_capacity * da * (da - 2.0)

            for b_pos in range(a_pos + 1, len(vars_k)):
                vb, db = vars_k[b_pos]
                a, b = min(va, vb), max(va, vb)
                Q[a, b] += lambda_capacity * 2 * da * db

    # Make upper triangular
    for i in range(num_vars):
        for j in range(i):
            Q[j, i] += Q[i, j]
            Q[i, j] = 0.0

    penalties = {
        'lambda_visit': lambda_visit,
        'lambda_slot': lambda_slot,
        'lambda_capacity': lambda_capacity,
        'dist_scale': dist_scale,
    }

    return QUBOResult(
        Q=Q,
        num_vars=num_vars,
        N=N, K=K, T=T,
        penalties=penalties,
        instance=instance,
        num_assignment_vars=num_assignment_vars,
        slack_weights=slack_weights,
        capacity_scale=capacity_scale,
    )
