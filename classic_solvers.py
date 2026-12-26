#!/usr/bin/env python3
"""Classical solvers for route selection with the shared-street penalty (same model as route_pool.select).

    minimise  sum_j L_j x_j + sum_g z_g
    s.t.      every customer in exactly one chosen route, at most K routes,
              z_g >= w_g * lam * (k * sum_{j in g} x_j - k(k+1)/2),   k = 1..min(K, |g|)-1

Groups g are sets of routes that drive exactly the same set of shared street segments; w_g is the
summed length (km) of those segments. L_j is km. Solvers: CP-SAT (OR-Tools), SCIP (OR-Tools), HiGHS (scipy).
Every solver returns (chosen column indices or None, best bound in the problem's own units or None, status text).
The caller re-evaluates the selection with Problem.total, so rounding inside a solver never reaches a result.

Needs ortools >= 9.8 for CP-SAT and SCIP.
"""
from __future__ import annotations

import numpy as np

SCALE = 100_000          # CP-SAT works with integers: 1 unit = 1e-5 km = 1 cm


def groups_of(p):
    """(route index tuple, summed segment length in km) for every set of routes that share segments."""
    users: dict = {}
    for j, segs in enumerate(p.segs):
        for s in segs:
            users.setdefault(int(s), []).append(j)
    groups: dict = {}
    for s, js in users.items():
        if len(js) > 1:
            groups[tuple(js)] = groups.get(tuple(js), 0.0) + float(p.w[s])
    return list(groups.items())


def _cover_lists(p):
    return [np.flatnonzero(p.M[:, i]).tolist() for i in range(p.n)]


def cpsat(p, seconds: float, workers: int = 2, seed: int = 0):
    from ortools.sat.python import cp_model
    m = len(p.columns)
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x{j}") for j in range(m)]
    for js in _cover_lists(p):
        model.AddExactlyOne([x[j] for j in js])
    model.Add(sum(x) <= p.K)
    terms = [int(round(float(p.L[j]) * SCALE)) * x[j] for j in range(m)]
    if p.lam:
        for q, (js, w) in enumerate(groups_of(p)):
            cap = int(np.ceil(w * p.lam * p.K * (p.K + 1) / 2 * SCALE)) + 1
            z = model.NewIntVar(0, cap, f"z{q}")
            terms.append(z)
            for k in range(1, min(p.K, len(js))):
                a = int(round(w * p.lam * k * SCALE))
                b = int(round(w * p.lam * k * (k + 1) / 2 * SCALE))
                model.Add(z + b >= a * sum(x[j] for j in js))
    model.Minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(seconds)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    status = solver.Solve(model)
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, solver.BestObjectiveBound() / SCALE, name
    return [j for j in range(m) if solver.Value(x[j])], solver.BestObjectiveBound() / SCALE, name


def scip(p, seconds: float):
    from ortools.linear_solver import pywraplp
    s = pywraplp.Solver.CreateSolver("SCIP")
    if s is None:
        raise RuntimeError("OR-Tools has no SCIP backend")
    m = len(p.columns)
    x = [s.BoolVar(f"x{j}") for j in range(m)]
    for i, js in enumerate(_cover_lists(p)):
        s.Add(sum(x[j] for j in js) == 1)
    s.Add(sum(x) <= p.K)
    obj = sum(float(p.L[j]) * x[j] for j in range(m))
    if p.lam:
        for q, (js, w) in enumerate(groups_of(p)):
            z = s.NumVar(0.0, s.infinity(), f"z{q}")
            obj = obj + z
            for k in range(1, min(p.K, len(js))):
                s.Add(z >= w * p.lam * (k * sum(x[j] for j in js) - k * (k + 1) / 2))
    s.Minimize(obj)
    s.SetTimeLimit(int(seconds * 1000))
    status = s.Solve()
    name = {pywraplp.Solver.OPTIMAL: "OPTIMAL", pywraplp.Solver.FEASIBLE: "FEASIBLE",
            pywraplp.Solver.INFEASIBLE: "INFEASIBLE", pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"}.get(status, str(status))
    bound = s.Objective().BestBound()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return None, bound, name
    return [j for j in range(m) if x[j].solution_value() > 0.5], bound, name


def highs(p, seconds: float):
    chosen, bound = p.milp(seconds)
    return chosen, bound, "OPTIMAL/FEASIBLE" if chosen is not None else "NO_SOLUTION"
