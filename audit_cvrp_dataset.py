#!/usr/bin/env python3
"""Audit stored CVRP instances before solver evaluation.

The audit separates invalid input instances from annealer failures.  It checks
matrix shape, non-negative finite distances, demand alignment, and an exact
capacity-packing witness test.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.graph_loader import has_feasible_capacity_assignment


def audit_entry(entry: dict[str, Any], index: int) -> dict[str, Any]:
    customers = entry.get("customers", [])
    n_customers = int(entry.get("n_customers", len(customers)))
    issues: list[str] = []
    if n_customers != len(customers):
        issues.append("customer_count_mismatch")

    try:
        matrix = np.asarray(entry["dist_matrix"], dtype=float)
        if matrix.shape != (n_customers + 1, n_customers + 1):
            issues.append("distance_matrix_shape_mismatch")
        elif not np.isfinite(matrix).all() or np.any(matrix < 0):
            issues.append("invalid_distance_matrix")
    except (KeyError, TypeError, ValueError):
        issues.append("invalid_distance_matrix")

    raw_demands = entry.get("demands_list")
    if raw_demands is None:
        raw = entry.get("demands", {})
        raw_demands = [raw.get(str(customer), raw.get(customer)) for customer in customers]
    try:
        demands = [float(value) for value in raw_demands]
    except (TypeError, ValueError):
        demands = []
        issues.append("invalid_demands")
    if len(demands) != n_customers or any(value < 0 for value in demands):
        issues.append("invalid_demands")

    try:
        num_vehicles = int(entry["num_vehicles"])
        capacity = float(entry["vehicle_capacity"])
        if num_vehicles <= 0 or capacity <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        num_vehicles, capacity = 0, 0.0
        issues.append("invalid_vehicle_parameters")

    capacity_feasible = False
    if not issues:
        capacity_feasible = has_feasible_capacity_assignment(demands, num_vehicles, capacity)
        if not capacity_feasible:
            issues.append("capacity_infeasible")

    return {
        "row_index": index,
        "instance_idx": entry.get("instance_idx", index),
        "n_customers": n_customers,
        "num_vehicles": num_vehicles,
        "vehicle_capacity": capacity,
        "total_demand": sum(demands),
        "capacity_feasible": capacity_feasible,
        "valid": not issues,
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a JSON CVRP dataset")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("experiments/dataset_audit.json"))
    args = parser.parse_args()

    entries = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise SystemExit("Dataset must be a JSON list")
    instances = [audit_entry(entry, index) for index, entry in enumerate(entries)]
    issue_counts = Counter(issue for row in instances for issue in row["issues"])
    summary = {
        "instances": len(instances),
        "valid": sum(row["valid"] for row in instances),
        "capacity_feasible": sum(row["capacity_feasible"] for row in instances),
        "issue_counts": dict(issue_counts),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"dataset": str(args.dataset), "summary": summary,
                                       "instances": instances}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
