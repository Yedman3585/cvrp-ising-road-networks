#!/usr/bin/env python3
"""Compare reference and JIT SQA on the same stored CVRP instance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.graph_loader import CVRPInstance
from src.qubo_builder import build_cvrp_qubo
from src.solvers.sa_solver import sqa_solve
from src.solvers.sqa_fast import sqa_solve_fast


def load_instance(path: Path, index: int) -> CVRPInstance:
    entries = json.loads(path.read_text(encoding="utf-8"))
    entry = entries[index]
    customers = entry["customers"]
    return CVRPInstance(
        graph=None, depot=entry["depot"], customers=customers,
        demands=dict(zip(customers, entry["demands_list"])),
        vehicle_capacity=float(entry["vehicle_capacity"]), num_vehicles=int(entry["num_vehicles"]),
        dist_matrix=np.asarray(entry["dist_matrix"], dtype=float),
        node_list=[entry["depot"]] + customers, coords={},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark reference vs JIT SQA")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--sweeps", type=int, default=500)
    parser.add_argument("--trotter", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=1,
                        help="independent seeds per backend after JIT warm-up")
    args = parser.parse_args()

    instance = load_instance(args.dataset, args.index)
    config = {"lambda_visit": 1.5, "lambda_slot": 0.3, "lambda_capacity": 0.5, "dist_scale": 1e-4}
    qubo = build_cvrp_qubo(instance, **config)
    common = {"n_sweeps": args.sweeps, "n_trotter": args.trotter, "T_init": 0.5,
              "T_final": 0.1, "gamma_init": 5.0, "gamma_final": 0.01, "seed": args.seed}

    # Compilation warm-up is intentionally excluded from the fast timing.
    sqa_solve_fast(qubo.Q, n_sweeps=1, n_trotter=args.trotter, T_init=0.5,
                   T_final=0.1, gamma_init=5.0, gamma_final=0.01, seed=args.seed)
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    for name, solver in (("reference", sqa_solve), ("jit_fast", sqa_solve_fast)):
        rows = []
        for repetition in range(args.repetitions):
            result = solver(qubo.Q, **{**common, "seed": args.seed + repetition})
            decoded = qubo.decode_solution(result.best_x)
            rows.append({"runtime": result.elapsed_sec, "energy": result.best_energy,
                         "feasible": decoded["feasible"], "distance": decoded["total_distance"]})
            print(f"{name} seed={args.seed + repetition}: {result.elapsed_sec:.3f}s, "
                  f"energy={result.best_energy:.6f}, feasible={decoded['feasible']}, "
                  f"distance={decoded['total_distance']:.1f}m")
        feasible_distances = [row["distance"] for row in rows if row["feasible"]]
        print(f"{name} summary: mean={np.mean([row['runtime'] for row in rows]):.3f}s, "
              f"feasibility={sum(row['feasible'] for row in rows)}/{len(rows)}, "
              f"mean_energy={np.mean([row['energy'] for row in rows]):.6f}, "
              f"mean_feasible_distance={np.mean(feasible_distances) if feasible_distances else None}")


if __name__ == "__main__":
    main()
