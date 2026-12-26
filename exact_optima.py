"""Exact CVRP optima for small instances (N up to about 20), used as the reference for gaps.

Held-Karp gives the shortest depot loop for every capacity-feasible customer subset;
a second subset DP splits all customers into at most K such loops. Distances may be
asymmetric. N=10 and 15 take seconds; N=20 takes several minutes for 16 instances.

    python exact_optima.py --sizes 10 15 20 --out experiments/ising_pilot/exact_optima.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numba import njit, prange

ROOT = Path(__file__).resolve().parent


@njit
def held_karp(D, q, cap, maxlen):
    """tsp[S] = shortest depot loop over subset S; inf if S exceeds capacity or maxlen stops."""
    n = len(q)
    size = 1 << n
    dp = np.full((size, n), np.inf)
    load = np.zeros(size)
    count = np.zeros(size, np.int64)
    tsp = np.full(size, np.inf)
    for S in range(1, size):
        j0 = 0
        while not (S >> j0) & 1:
            j0 += 1
        load[S] = load[S & (S - 1)] + q[j0]
        count[S] = count[S & (S - 1)] + 1
        if load[S] > cap + 1e-9 or count[S] > maxlen:
            continue
        for j in range(n):
            if not (S >> j) & 1:
                continue
            P = S ^ (1 << j)
            if P == 0:
                dp[S, j] = D[0, j + 1]
            else:
                best = np.inf
                for i in range(n):
                    if (P >> i) & 1:
                        v = dp[P, i] + D[i + 1, j + 1]
                        if v < best:
                            best = v
                dp[S, j] = best
            v = dp[S, j] + D[j + 1, 0]
            if v < tsp[S]:
                tsp[S] = v
    tsp[0] = 0.0
    return tsp


@njit
def cover(tsp, previous, S):
    """Best split of S: the loop holding its lowest customer, plus `previous` on the rest."""
    low = S & (-S)
    rest = S ^ low
    sub = rest
    best = np.inf
    while True:
        v = tsp[sub | low] + previous[S ^ (sub | low)]
        if v < best:
            best = v
        if sub == 0:
            break
        sub = (sub - 1) & rest
    return best


@njit(parallel=True)
def layer(tsp, previous):
    new = np.zeros(len(tsp))
    for S in prange(1, len(tsp)):
        new[S] = cover(tsp, previous, S)
    return new


def optimum(dist, demands, capacity, vehicles, max_stops=None) -> float:
    D = np.asarray(dist, np.float64)
    q = np.asarray(demands, np.float64)
    tsp = held_karp(D, q, float(capacity), max_stops or len(q))
    full = len(tsp) - 1
    if vehicles == 1:
        return float(tsp[full])
    previous = tsp
    for _ in range(vehicles - 2):
        previous = layer(tsp, previous)
    return float(cover(tsp, previous, full))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", nargs="+", type=int, default=[10, 15])
    p.add_argument("--instances", default=str(ROOT / "data/instances/center4km_holdout"))
    p.add_argument("--out", default=str(ROOT / "experiments/ising_pilot/exact_optima.csv"))
    args = p.parse_args()
    rows = []
    for n in args.sizes:
        if n > 22:
            raise SystemExit("this exact method is only practical up to about N=20")
        for position, e in enumerate(json.loads((Path(args.instances) / f"N{n}.json").read_text())):
            value = optimum(e["dist_matrix"], e["demands_list"], e["vehicle_capacity"], int(e["num_vehicles"]))
            rows.append({"N": n, "instance": e.get("instance_idx", position), "K": e["num_vehicles"], "optimum_m": value})
            print(f"N={n} #{rows[-1]['instance']}: {value:.1f} m", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved:", out)


if __name__ == "__main__":
    main()
