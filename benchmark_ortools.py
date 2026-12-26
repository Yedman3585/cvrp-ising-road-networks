#!/usr/bin/env python3
"""Benchmark CVRP instances with Google OR-Tools Routing.

This script solves the exact same directed distance matrices, customer demands,
vehicle capacities, and vehicle counts stored in a generated experiment dataset.
It intentionally reports input-capacity-infeasible instances separately rather
than treating them as solver failures.

Example
-------
python benchmark_ortools.py --dataset experiments/training_data_center.json --limit 20
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
except ImportError as exc:  # pragma: no cover - user-environment diagnostic
    raise SystemExit(
        "OR-Tools is required. Install it with: python -m pip install ortools"
    ) from exc

from src.graph_loader import CVRPInstance
from src.qubo_builder import build_cvrp_qubo
from src.solvers.sa_solver import sqa_solve


SQA_CONFIGS = {
    "aggressive": {"lambda_visit": 2.0, "lambda_slot": 0.5,
                   "lambda_capacity": 0.15, "dist_scale": 1e-4},
    "new_best": {"lambda_visit": 1.5, "lambda_slot": 0.3,
                 "lambda_capacity": 0.1, "dist_scale": 1e-4},
    "balanced": {"lambda_visit": 4.0, "lambda_slot": 1.0,
                 "lambda_capacity": 0.3, "dist_scale": 5e-5},
    "heavy": {"lambda_visit": 6.0, "lambda_slot": 2.0,
              "lambda_capacity": 0.5, "dist_scale": 3e-5},
}


def _as_integral(value: Any, name: str) -> int:
    """Convert a demand/capacity to an OR-Tools integer without silent rounding."""
    numeric = float(value)
    rounded = round(numeric)
    if not math.isclose(numeric, rounded, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"{name}={value!r} is not integral. OR-Tools needs integer demands; "
            "regenerate the dataset with integral demands or add an explicit scale."
        )
    return int(rounded)


def parse_instance(entry: dict[str, Any], row_index: int) -> dict[str, Any]:
    """Read and validate one stored CVRP instance."""
    matrix = np.asarray(entry["dist_matrix"], dtype=float)
    customers = entry["customers"]
    n_customers = int(entry.get("n_customers", len(customers)))
    if n_customers != len(customers):
        raise ValueError(f"row {row_index}: n_customers does not match customers")
    if matrix.shape != (n_customers + 1, n_customers + 1):
        raise ValueError(
            f"row {row_index}: distance matrix shape {matrix.shape}; expected "
            f"{(n_customers + 1, n_customers + 1)}"
        )
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError(f"row {row_index}: invalid distance matrix")

    demands_raw = entry.get("demands_list")
    if demands_raw is None:
        demands = entry["demands"]
        demands_raw = [demands.get(str(customer), demands.get(customer)) for customer in customers]
    if len(demands_raw) != n_customers or any(demand is None for demand in demands_raw):
        raise ValueError(f"row {row_index}: demands do not align with customers")

    vehicle_capacity = _as_integral(entry["vehicle_capacity"], "vehicle_capacity")
    num_vehicles = int(entry["num_vehicles"])
    if vehicle_capacity <= 0 or num_vehicles <= 0:
        raise ValueError(f"row {row_index}: capacity and vehicle count must be positive")

    return {
        "row_index": row_index,
        "instance_idx": entry.get("instance_idx", row_index),
        "n_customers": n_customers,
        "num_vehicles": num_vehicles,
        "vehicle_capacity": vehicle_capacity,
        "demands": [_as_integral(demand, "demand") for demand in demands_raw],
        "matrix": matrix,
    }


def capacity_infeasibility(instance: dict[str, Any]) -> str | None:
    demands = instance["demands"]
    capacity = instance["vehicle_capacity"]
    if any(demand > capacity for demand in demands):
        return "customer_demand_exceeds_vehicle_capacity"
    if sum(demands) > instance["num_vehicles"] * capacity:
        return "total_demand_exceeds_fleet_capacity"
    return None


def solve_ortools(instance: dict[str, Any], time_limit_sec: float) -> dict[str, Any]:
    """Solve a directed CVRP and return routes plus an objective on raw meters."""
    matrix = instance["matrix"]
    n_nodes = instance["n_customers"] + 1
    manager = pywrapcp.RoutingIndexManager(n_nodes, instance["num_vehicles"], 0)
    routing = pywrapcp.RoutingModel(manager)

    # Integer metres are only the OR-Tools optimisation representation. The
    # reported route distance below is recomputed from the original float matrix.
    integer_distances = np.rint(matrix).astype(np.int64)

    def distance_callback(from_index: int, to_index: int) -> int:
        return int(integer_distances[manager.IndexToNode(from_index), manager.IndexToNode(to_index)])

    distance_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(distance_callback_index)

    node_demands = [0] + instance["demands"]

    def demand_callback(from_index: int) -> int:
        return node_demands[manager.IndexToNode(from_index)]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        [instance["vehicle_capacity"]] * instance["num_vehicles"],
        True,
        "Capacity",
    )

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    seconds = int(time_limit_sec)
    nanos = int(round((time_limit_sec - seconds) * 1_000_000_000))
    params.time_limit.seconds = seconds
    params.time_limit.nanos = nanos
    params.log_search = False

    started = time.perf_counter()
    assignment = routing.SolveWithParameters(params)
    elapsed_sec = time.perf_counter() - started
    if assignment is None:
        return {"status": "no_solution", "runtime_sec": elapsed_sec}

    routes: list[dict[str, Any]] = []
    raw_distance = 0.0
    for vehicle in range(instance["num_vehicles"]):
        index = routing.Start(vehicle)
        nodes = [manager.IndexToNode(index)]
        while not routing.IsEnd(index):
            index = assignment.Value(routing.NextVar(index))
            nodes.append(manager.IndexToNode(index))
        # Depot-only routes are valid but contribute zero distance.
        route_distance = sum(float(matrix[a, b]) for a, b in zip(nodes, nodes[1:]))
        load = sum(node_demands[node] for node in nodes if node != 0)
        raw_distance += route_distance
        routes.append({"vehicle": vehicle, "nodes": nodes, "load": load,
                       "distance_m": route_distance})

    return {
        "status": "feasible",
        "runtime_sec": elapsed_sec,
        "objective_integer_m": int(assignment.ObjectiveValue()),
        "total_distance_m": raw_distance,
        "routes": routes,
    }


def solve_sqa_baseline(
    entry: dict[str, Any],
    instance: dict[str, Any],
    config: dict[str, float],
    sweeps: int,
    trials: int,
    seed: int,
) -> dict[str, Any]:
    """Run the project's SQA on exactly the OR-Tools input instance.

    SQA remains optional because it is substantially slower than the classical
    reference.  Distances are retained only for strictly decoded feasible
    solutions, so every reported gap compares like with like.
    """
    customers = entry["customers"]
    demands = {customer: demand for customer, demand in zip(customers, instance["demands"])}
    cvrp = CVRPInstance(
        graph=None,
        depot=entry.get("depot", "depot"),
        customers=customers,
        demands=demands,
        vehicle_capacity=float(instance["vehicle_capacity"]),
        num_vehicles=instance["num_vehicles"],
        dist_matrix=instance["matrix"],
        node_list=[entry.get("depot", "depot")] + customers,
        coords={},
    )
    qubo = build_cvrp_qubo(cvrp, **config)
    trial_results: list[dict[str, Any]] = []
    started = time.perf_counter()
    for trial in range(trials):
        result = sqa_solve(
            qubo.Q,
            n_sweeps=sweeps,
            n_trotter=4,
            T_init=0.5,
            T_final=0.1,
            gamma_init=5.0,
            gamma_final=0.01,
            seed=seed + trial,
        )
        decoded = qubo.decode_solution(result.best_x)
        trial_results.append({
            "trial": trial,
            "energy": float(result.best_energy),
            "solver_runtime_sec": float(result.elapsed_sec),
            "feasible": bool(decoded["feasible"]),
            "total_distance_m": float(decoded["total_distance"]) if decoded["feasible"] else None,
            "exactly_once": bool(decoded["exactly_once"]),
            "slot_unique": bool(decoded["slot_unique"]),
            "capacity_ok": bool(decoded["capacity_ok"]),
            "n_assignments": int(decoded["n_assignments"]),
            "duplicate_customers": int(decoded["duplicate_customers"]),
            "overloaded_slots": int(decoded["overloaded_slots"]),
        })
    feasible_distances = [row["total_distance_m"] for row in trial_results if row["feasible"]]
    return {
        "config": config,
        "qubo": {
            "assignment_variables": qubo.num_assignment_vars,
            "capacity_slack_variables": qubo.num_vars - qubo.num_assignment_vars,
            "total_variables": qubo.num_vars,
            "nonzero_terms": int(np.count_nonzero(qubo.Q)),
            "dense_matrix_memory_mib": qubo.Q.nbytes / (1024 ** 2),
        },
        "sweeps": sweeps,
        "trials": trials,
        "runtime_sec": time.perf_counter() - started,
        "feasible": bool(feasible_distances),
        "best_distance_m": min(feasible_distances) if feasible_distances else None,
        "trial_results": trial_results,
    }


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(row["status"] for row in results)
    solved = [row for row in results if row["status"] == "feasible"]
    grouped: dict[str, dict[str, int]] = {}
    for row in results:
        key = str(row["n_customers"])
        grouped.setdefault(key, {"instances": 0, "feasible": 0, "input_infeasible": 0})
        grouped[key]["instances"] += 1
        if row["status"] == "feasible":
            grouped[key]["feasible"] += 1
        if row["status"] == "input_infeasible":
            grouped[key]["input_infeasible"] += 1

    sqa_results = [row["sqa"] for row in solved if row.get("sqa") is not None]
    sqa_feasible = [row for row in solved if row.get("sqa", {}).get("feasible")]
    gaps = [row["sqa_optimality_gap_pct"] for row in sqa_feasible]
    summary = {
        "instances": len(results),
        "status_counts": dict(status_counts),
        "mean_runtime_sec_feasible": float(np.mean([row["runtime_sec"] for row in solved])) if solved else None,
        "mean_distance_m_feasible": float(np.mean([row["total_distance_m"] for row in solved])) if solved else None,
        "by_n_customers": grouped,
    }
    if sqa_results:
        summary["sqa"] = {
            "instances_attempted": len(sqa_results),
            "feasible_instances": len(sqa_feasible),
            "feasibility_rate": len(sqa_feasible) / len(sqa_results),
            "mean_runtime_sec": float(np.mean([row["runtime_sec"] for row in sqa_results])),
            "mean_optimality_gap_pct_on_sqa_feasible": float(np.mean(gaps)) if gaps else None,
            "median_optimality_gap_pct_on_sqa_feasible": float(np.median(gaps)) if gaps else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="OR-Tools CVRP baseline on stored experiment instances")
    parser.add_argument("--dataset", type=Path, required=True, help="JSON dataset produced by a generator")
    parser.add_argument("--output", type=Path, default=Path("experiments/ortools_baseline.json"))
    parser.add_argument("--limit", type=int, default=None, help="solve only the first N instances")
    parser.add_argument("--time-limit-sec", type=float, default=10.0, help="per-instance OR-Tools limit")
    parser.add_argument("--sqa-sweeps", type=int, default=0,
                        help="also run SQA; 0 (default) disables it")
    parser.add_argument("--sqa-trials", type=int, default=3, help="independent SQA runs per instance")
    parser.add_argument("--sqa-config", choices=sorted(SQA_CONFIGS), default="new_best",
                        help="fixed penalty baseline to use when --sqa-sweeps is positive")
    parser.add_argument("--lambda-visit", type=float, default=None,
                        help="override lambda_visit from --sqa-config")
    parser.add_argument("--lambda-slot", type=float, default=None,
                        help="override lambda_slot from --sqa-config")
    parser.add_argument("--lambda-capacity", type=float, default=None,
                        help="override lambda_capacity from --sqa-config")
    parser.add_argument("--dist-scale", type=float, default=None,
                        help="override dist_scale from --sqa-config")
    parser.add_argument("--seed", type=int, default=42, help="base seed for optional SQA")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.time_limit_sec <= 0:
        parser.error("--time-limit-sec must be positive")
    if args.sqa_sweeps < 0:
        parser.error("--sqa-sweeps must be non-negative")
    if args.sqa_trials <= 0:
        parser.error("--sqa-trials must be positive")

    sqa_config = dict(SQA_CONFIGS[args.sqa_config])
    for key, value in {
        "lambda_visit": args.lambda_visit,
        "lambda_slot": args.lambda_slot,
        "lambda_capacity": args.lambda_capacity,
        "dist_scale": args.dist_scale,
    }.items():
        if value is not None:
            if value <= 0:
                parser.error(f"--{key.replace('_', '-')} must be positive")
            sqa_config[key] = value

    with args.dataset.open(encoding="utf-8") as handle:
        entries = json.load(handle)
    if not isinstance(entries, list):
        raise SystemExit("Dataset must be a JSON list of CVRP instances")
    if args.limit is not None:
        entries = entries[:args.limit]

    print(f"Dataset: {args.dataset} ({len(entries)} instances)")
    print(f"OR-Tools time limit: {args.time_limit_sec:.2f}s per instance")
    if args.sqa_sweeps:
        print(f"SQA: {sqa_config}, {args.sqa_sweeps} sweeps, {args.sqa_trials} trials")
    results: list[dict[str, Any]] = []
    for row_index, entry in enumerate(entries):
        instance = parse_instance(entry, row_index)
        result = {key: value for key, value in instance.items() if key not in {"matrix", "demands"}}
        result["total_demand"] = sum(instance["demands"])
        reason = capacity_infeasibility(instance)
        if reason:
            result.update({"status": "input_infeasible", "infeasibility_reason": reason})
        else:
            result.update(solve_ortools(instance, args.time_limit_sec))
            if args.sqa_sweeps and result["status"] == "feasible":
                sqa = solve_sqa_baseline(
                    entry, instance, sqa_config, args.sqa_sweeps,
                    args.sqa_trials, args.seed + row_index * 10_000,
                )
                result["sqa"] = sqa
                if sqa["feasible"]:
                    result["sqa_optimality_gap_pct"] = (
                        100.0 * (sqa["best_distance_m"] - result["total_distance_m"])
                        / result["total_distance_m"]
                    )
        results.append(result)
        suffix = f" distance={result['total_distance_m']:.1f}m" if result["status"] == "feasible" else ""
        print(
            f"[{row_index + 1:3d}/{len(entries)}] id={result['instance_idx']} "
            f"N={result['n_customers']} K={result['num_vehicles']} "
            f"status={result['status']}{suffix}"
        )

    summary = summarise(results)
    payload = {
        "solver": "Google OR-Tools Routing",
        "time_limit_sec_per_instance": args.time_limit_sec,
        "sqa_config": sqa_config if args.sqa_sweeps else None,
        "dataset": str(args.dataset),
        "summary": summary,
        "instances": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("\nSummary")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
