"""Route selection with a shared-street penalty: Ising machines against classical selectors.

Every selector gets the same route pool and the same objective

    minimise  total length + lam * sum over street segments e of len_e * C(vehicles on e, 2)

such that each customer is served exactly once by at most K routes.

    python run_selection.py --check       # build the models offline sizes only, no jobs
    python run_selection.py --classical   # HiGHS and LNS on this computer, no quota
    python run_selection.py --tune        # SQBM+ penalty weight on separate instances (16 jobs)
    python run_selection.py --cloud       # AE and SQBM+ on the test instances (32 jobs)
    python run_selection.py --cloud --solvers sa   # D-Wave simulated annealing on the same QUBO, local, no quota
    python run_selection.py --summary

Selectors: milp (HiGHS), lns (large neighbourhood search written for this problem),
ae (Fixstars Amplify AE), sqbm (Toshiba SQBM+), sa (D-Wave simulated annealing, dwave-samplers, one core). Finished jobs are skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import route_pool as rp

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments/ising_pilot/selection"
TEST = ROOT / "data/instances/center4km_scaling"
TUNE = ROOT / "data/instances/center4km_tuning"
LAM = 0.5
ALPHAS = (1.0, 2.0, 4.0, 8.0)
DEFAULT_ALPHA = 4.0


class Problem:
    """Route pool of one instance with everything the selectors need."""

    def __init__(self, entry: dict, graph, seglen: dict, lam: float):
        self.entry, self.lam, self.seglen = entry, lam, seglen
        self.n, self.K = len(entry["demands_list"]), int(entry["num_vehicles"])
        columns = rp.road_columns(entry, graph, seglen)
        have = {s for s, _, _ in columns}
        columns += self._singletons(entry, graph, have)      # makes every partial cover completable
        self.columns = columns
        m = len(columns)
        index: dict = {}
        self.segs = [np.array([index.setdefault(s, len(index)) for s in segments], int)
                     for _, _, segments in columns]
        self.w = np.array([seglen[s] for s in index]) / 1000
        self.L = np.array([length for _, length, _ in columns]) / 1000
        self.M = np.zeros((m, self.n), bool)
        for j, (s, _, _) in enumerate(columns):
            self.M[j, [i - 1 for i in s]] = True
        self.bits = [sum(1 << int(i) for i in np.flatnonzero(row)) for row in self.M]
        D = np.asarray(entry["dist_matrix"])[1:, 1:]
        self.near = D
        starts = rp.savings_solutions(entry, 200, 2)         # the same solutions that built the pool
        lookup = {s: j for j, (s, _, _) in enumerate(columns)}
        starts = [[lookup[frozenset(r)] for r in sol] for sol in starts if len(sol) <= self.K]
        self.start = min(starts, key=self.total)

    @staticmethod
    def _singletons(entry, graph, have):
        import networkx as nx
        out = []
        depot = entry["depot"]
        for i, node in enumerate(entry["customers"], 1):
            if frozenset([i]) in have:
                continue
            there = nx.dijkstra_path(graph, depot, node, weight="w")
            back = nx.dijkstra_path(graph, node, depot, weight="w")
            segments = {frozenset(step) for p in (there, back) for step in zip(p, p[1:])}
            out.append((frozenset([i]), entry["dist_matrix"][0][i] + entry["dist_matrix"][i][0], segments))
        return out

    def load(self, chosen) -> np.ndarray:
        load = np.zeros(len(self.w))
        for j in chosen:
            load[self.segs[j]] += 1
        return load

    def parts(self, chosen) -> tuple[float, float]:
        load = self.load(chosen)
        return float(self.L[list(chosen)].sum()), float(self.w @ (load * (load - 1) / 2))

    def total(self, chosen) -> float:
        length, shared = self.parts(chosen)
        return length + self.lam * shared

    def feasible(self, chosen) -> bool:
        return len(chosen) <= self.K and bool((self.M[list(chosen)].sum(0) == 1).all())

    def cover(self, customers: np.ndarray, load: np.ndarray, routes: int, price: np.ndarray,
              nodes: int = 4000):
        """Cheapest way to serve exactly `customers` with at most `routes` columns, given
        the segment load of the routes that stay. Depth-first branch and bound."""
        wanted = np.zeros(self.n, bool)
        wanted[customers] = True
        candidates = np.flatnonzero(~self.M[:, ~wanted].any(1))
        size = self.M[candidates].sum(1)
        unit = price[candidates] / size
        by_customer, share = {}, {}
        for c in customers:
            has = self.M[candidates, c]
            order = np.argsort(unit[has])
            by_customer[int(c)] = candidates[has][order].tolist()
            share[int(c)] = float(unit[has].min()) if has.any() else np.inf
        scarce = sorted(by_customer, key=lambda c: len(by_customer[c]))
        best = [np.inf, None]
        left = [nodes]
        chosen: list = []
        load = load.copy()

        def walk(open_bits: int, cost: float, bound: float):
            if not open_bits:
                if cost < best[0]:
                    best[0], best[1] = cost, list(chosen)
                return
            if len(chosen) >= routes or left[0] <= 0:
                return
            first = next(c for c in scarce if open_bits >> c & 1)
            for j in by_customer[first]:
                bits = self.bits[j]
                if bits & open_bits != bits:
                    continue
                rest = bound - sum(share[int(c)] for c in np.flatnonzero(self.M[j]))
                seg = self.segs[j]
                added = price[j] + self.lam * float(self.w[seg] @ load[seg])
                if cost + added + rest >= best[0]:
                    continue
                left[0] -= 1
                chosen.append(j)
                load[seg] += 1
                walk(open_bits ^ bits, cost + added, rest)
                load[seg] -= 1
                chosen.pop()

        walk(sum(1 << int(c) for c in customers), 0.0, sum(share.values()))
        return best[1]

    def lns(self, seconds: float, seed: int = 0, start=None) -> list:
        rng = np.random.default_rng(seed)
        current = list(start if start is not None else self.start)
        cost = self.total(current)
        best, best_cost = list(current), cost
        end = time.perf_counter() + seconds
        stale = 0
        while time.perf_counter() < end:
            q = min(int(rng.integers(2, 5)), len(current))
            first = int(rng.integers(len(current)))
            mine = np.flatnonzero(self.M[current[first]])
            gaps = [(self.near[np.ix_(mine, np.flatnonzero(self.M[j]))].min(), k)
                    for k, j in enumerate(current) if k != first]
            close = [k for _, k in sorted(gaps)[:6]]
            picked = [first, *rng.choice(close, min(q - 1, len(close)), replace=False).tolist()]
            keep = [j for k, j in enumerate(current) if k not in picked]
            customers = np.flatnonzero(self.M[[current[k] for k in picked]].any(0))
            noisy = rng.random() < 0.5
            price = self.L * rng.uniform(0.85, 1.15, len(self.L)) if noisy else self.L
            new = self.cover(customers, self.load(keep), self.K - len(keep), price)
            if new is None:
                continue
            candidate = keep + new
            value = self.total(candidate)
            if value < cost - 1e-9 or (noisy and value < best_cost * 1.004):
                current, cost = candidate, value
            if value < best_cost - 1e-9:
                best, best_cost, stale = list(candidate), value, 0
            else:
                stale += 1
                if stale > 300:
                    current, cost, stale = list(best), best_cost, 0
        return best

    def repair(self, chosen) -> tuple[list, int]:
        """Make a selection feasible: starting from the classical start selection, force in the
        machine's routes one by one and re-cover the customers this displaces. Returns the
        selection and the number of customers NOT served by one of the machine's own routes."""
        current = list(self.start)
        forced: list = []
        used = np.zeros(self.n, bool)
        for j in sorted(chosen, key=lambda j: self.L[j] / self.M[j].sum()):
            if (self.M[j] & used).any():
                continue
            if j not in current:
                hit = [k for k in current if (self.M[k] & self.M[j]).any()]
                if set(hit) & set(forced):
                    continue
                keep = [k for k in current if k not in hit] + [j]
                freed = np.flatnonzero(self.M[hit].any(0) & ~self.M[j])
                new = self.cover(freed, self.load(keep), self.K - len(keep), self.L, nodes=20000) if len(freed) else []
                if new is None:
                    continue
                current = keep + new
            forced.append(j)
            used |= self.M[j]
        return current, self.n - int(used.sum())

    def milp(self, seconds: float):
        res, _ = rp.select(self.entry, self.columns, self.seglen, self.lam, seconds)
        if res.x is None:
            return None, None
        return np.flatnonzero(res.x[:len(self.columns)] > 0.5).tolist(), res.mip_dual_bound

    def quadratic(self) -> np.ndarray:
        """Upper-triangular pair costs between routes with disjoint customers."""
        from scipy import sparse
        m = len(self.columns)
        rows = np.concatenate([np.full(len(s), j) for j, s in enumerate(self.segs)])
        A = sparse.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(self.segs))), shape=(m, len(self.w)))
        C = self.lam * (A @ sparse.diags(self.w) @ A.T).toarray()
        M = self.M.astype(np.int32)
        C[(M @ M.T) > 0] = 0.0                               # such pairs are excluded by the constraints
        return np.triu(C, 1)

    def model(self, alpha: float):
        import amplify
        from amplify import Model, VariableGenerator, less_equal, one_hot
        gen = VariableGenerator()
        matrix = gen.matrix("Binary", len(self.columns))
        matrix.quadratic = self.quadratic()
        matrix.linear = self.L.copy()
        x = matrix.variable_array
        v = [x[j] for j in range(len(self.columns))]
        weight = alpha * float(np.median(self.L / self.M.sum(1)))
        constraints = less_equal(amplify.sum(v), self.K)
        for i in range(self.n):
            constraints += one_hot(amplify.sum(v[j] for j in np.flatnonzero(self.M[:, i])))
        return Model(matrix, weight * constraints), x


def load_problems(directory: Path, sizes, instances, lam: float, graph_file: Path):
    import networkx as nx
    raw = nx.read_graphml(graph_file)
    graph, seglen = nx.DiGraph(), {}
    for u, v, d in raw.edges(data=True):
        w = float(d["length"])
        if not graph.has_edge(u, v) or w < graph[u][v]["w"]:
            graph.add_edge(u, v, w=w)
        seg = frozenset((u, v))
        seglen[seg] = min(seglen.get(seg, np.inf), w)
    for n in sizes:
        for entry in json.loads((directory / f"N{n}.json").read_text()):
            if instances is None or entry["instance_idx"] in instances:
                yield (n, entry["instance_idx"]), Problem(entry, graph, seglen, lam)


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


def write(path: Path, record: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def record_for(p: Problem, key, selector, seconds, chosen, **extra) -> dict:
    r = {"size": key[0], "instance": key[1], "selector": selector, "time_limit_s": seconds, "lam": p.lam,
         "columns": len(p.columns), "utc": datetime.utcnow().isoformat(timespec="seconds"), **extra}
    if chosen is not None:
        assert p.feasible(chosen)
        length, shared = p.parts(chosen)
        r.update(total=length + p.lam * shared, length_km=length, shared_km=shared,
                 routes=[sorted(p.columns[j][0]) for j in chosen])
    return r


def classical(args) -> None:
    path = args.out / "classical.jsonl"
    done = {(r["size"], r["instance"], r["selector"], r["time_limit_s"]) for r in read(path)}
    for key, p in load_problems(TEST, args.sizes, args.instances, args.lam, args.graph):
        for seconds in (*args.times, args.reference_s):
            for selector in ("milp", "lns"):
                if (*key, selector, seconds) in done:
                    continue
                start = time.perf_counter()
                if selector == "milp":
                    chosen, bound = p.milp(seconds)
                    extra = {"bound": bound}
                else:
                    chosen, extra = p.lns(seconds), {}
                r = record_for(p, key, selector, seconds, chosen, wall_s=time.perf_counter() - start, **extra)
                write(path, r)
                print(f"N={key[0]} #{key[1]} {selector:4s} {seconds:g}s total={r.get('total', float('nan')):.3f}", flush=True)


def qubo_matrix(p: Problem, alpha: float):
    """The selection problem as one explicit QUBO for a local sampler: objective, one-hot penalty per
    customer, and 'at most K routes' with binary slack bits. Upper-triangular, returns (matrix, #route variables)."""
    m, K = len(p.columns), p.K
    weight = alpha * float(np.median(p.L / p.M.sum(1)))
    bits = max(1, int(np.ceil(np.log2(K + 1))))
    slack = [2 ** b for b in range(bits - 1)] + [K - (2 ** (bits - 1) - 1)]
    a = np.r_[np.ones(m), slack].astype(float)
    Q = np.zeros((m + bits, m + bits))
    Q[:m, :m] = p.quadratic()
    Q[np.arange(m), np.arange(m)] += p.L
    M = p.M.astype(np.float64)
    shared = np.triu(M @ M.T, 1)
    Q[:m, :m] += 2 * weight * shared
    Q[np.arange(m), np.arange(m)] -= weight * M.sum(1)
    Q += weight * (2 * np.triu(np.outer(a, a), 1) + np.diag(a * a - 2 * K * a))
    return Q, m


def sa_job(p: Problem, key, seconds: float, alpha: float, args) -> dict:
    """D-Wave simulated annealing (dwave-samplers) on the same QUBO, one CPU core, same time limit."""
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler
    Q, m = qubo_matrix(p, alpha)
    bqm = dimod.BinaryQuadraticModel(Q, "BINARY")
    sampler = SimulatedAnnealingSampler()
    start = time.perf_counter()
    found, raw_feasible, rounds = [], 0, 0
    while time.perf_counter() - start < seconds or not rounds:
        sweeps = args.sa_sweeps
        result = sampler.sample(bqm, num_reads=args.sa_reads, num_sweeps=sweeps, seed=rounds + 1)
        rounds += 1
        for row in result.record:
            chosen = np.flatnonzero(row["sample"][:m] > 0.5).tolist()
            ok = p.feasible(chosen)
            raw_feasible += ok
            fixed, moved = (chosen, 0) if ok else p.repair(chosen)
            found.append((p.total(fixed), moved, ok, fixed))
    wall = time.perf_counter() - start
    total, moved, ok, chosen = min(found, key=lambda f: f[0])
    raw = [f[0] for f in found if f[2]]
    return record_for(p, key, "sa", seconds, chosen, alpha=alpha, solutions=len(found),
                      raw_feasible_solutions=raw_feasible, best_raw_total=min(raw) if raw else None,
                      best_was_raw=ok, customers_moved=moved, start_total=p.total(p.start), wall_s=wall,
                      sweeps=args.sa_sweeps, reads_per_round=args.sa_reads, rounds=rounds)


def cloud_job(p: Problem, key, solver: str, seconds: float, alpha: float, args) -> dict:
    if solver == "sa":
        return sa_job(p, key, seconds, alpha, args)
    from amplify import solve
    from pilot_ising import CLOUD, make_client
    model, x = p.model(alpha)
    client = make_client(solver, int(seconds * 1000), os.environ[CLOUD[solver][0]],
                         args.sqbm_maxout if solver == "sqbm" else 0)
    start = time.perf_counter()
    result = solve(model, client)
    result.filter_solution = False
    wall = time.perf_counter() - start
    found, raw_feasible = [], 0
    for s in result:
        chosen = np.flatnonzero(np.asarray(x.evaluate(s.values)) > 0.5).tolist()
        ok = p.feasible(chosen)
        raw_feasible += ok
        fixed, moved = (chosen, 0) if ok else p.repair(chosen)
        found.append((p.total(fixed), moved, ok, fixed))
    if not found:
        raise RuntimeError("the machine returned no solution")
    total, moved, ok, chosen = min(found, key=lambda f: f[0])
    raw = [f[0] for f in found if f[2]]
    return record_for(p, key, solver, seconds, chosen, alpha=alpha, solutions=len(result),
                      raw_feasible_solutions=raw_feasible, best_raw_total=min(raw) if raw else None,
                      best_was_raw=ok, customers_moved=moved, start_total=p.total(p.start), wall_s=wall,
                      execution_s=result.execution_time.total_seconds(),
                      response_s=result.response_time.total_seconds())


def run_jobs(path: Path, jobs, args) -> None:
    done = {(r["size"], r["instance"], r["selector"], r["time_limit_s"], r["alpha"])
            for r in read(path) if "error" not in r}
    errors = 0
    for key, p, solver, seconds, alpha in jobs:
        if (*key, solver, seconds, alpha) in done:
            continue
        try:
            r = cloud_job(p, key, solver, seconds, alpha, args)
            errors = 0
            print(f"N={key[0]} #{key[1]} {solver:4s} {seconds:g}s alpha={alpha:g} total={r['total']:.3f} "
                  f"raw feasible {r['raw_feasible_solutions']}/{r['solutions']} moved {r['customers_moved']} "
                  f"response {r.get('response_s', r['wall_s']):.0f}s", flush=True)
        except Exception as exc:                              # keep going; the key is never printed
            message = str(exc)
            for name in ("AMPLIFY_AE_TOKEN", "SQBM_TOKEN"):
                if os.environ.get(name):
                    message = message.replace(os.environ[name], "<token>")
            r = {"size": key[0], "instance": key[1], "selector": solver, "time_limit_s": seconds,
                 "alpha": alpha, "error": message[:300]}
            errors += 1
            print(f"N={key[0]} #{key[1]} {solver} FAILED: {message[:200]}", flush=True)
        write(path, r)
        if errors >= 4:
            raise SystemExit("4 jobs in a row failed; stopping. Rerun the same command to resume.")


def chosen_alpha(out: Path) -> float:
    path = out / "selected_alpha.json"
    return json.loads(path.read_text())["alpha"] if path.is_file() else DEFAULT_ALPHA


def tune(args) -> None:
    path = args.out / "tuning.jsonl"
    problems = list(load_problems(TUNE, [50], None, args.lam, args.graph))
    run_jobs(path, ((k, p, "sqbm", 10.0, a) for a in ALPHAS for k, p in problems), args)
    table = pd.DataFrame([r for r in read(path) if "error" not in r])
    wide = table.pivot_table(index="instance", columns="alpha", values="total").dropna()
    if wide.empty:
        raise SystemExit("no instance succeeded for every weight yet; rerun --tune")
    score = wide.div(wide.min(axis=1), axis=0).mean()
    alpha = float(score.idxmin())
    (args.out / "selected_alpha.json").write_text(json.dumps({"alpha": alpha, "instances": len(wide)}))
    print(score.round(4).to_string())
    print(f"selected alpha = {alpha:g} (from {len(wide)} instances)")


def summary(args) -> None:
    rows = [r for name in ("classical.jsonl", "cloud.jsonl") for r in read(args.out / name) if "total" in r]
    if not rows:
        raise SystemExit("nothing to summarise yet")
    t = pd.DataFrame(rows)
    t["best"] = t.groupby(["size", "instance"])["total"].transform("min")
    t["gap_pct"] = 100 * (t["total"] / t["best"] - 1)
    t = t[t["time_limit_s"].isin(args.times)]
    table = t.groupby(["size", "time_limit_s", "selector"]).agg(
        instances=("gap_pct", "count"), mean_gap=("gap_pct", "mean"), max_gap=("gap_pct", "max"),
        wall_s=("wall_s", "median")).round(3)
    print("gap to the best selection found by any method, same pool and objective\n")
    print(table.to_string())
    if "customers_moved" in t:
        repaired = t[t["selector"].isin(["ae", "sqbm", "sa"])]
        if len(repaired):
            print("\nmachine solutions: share of jobs whose best selection was feasible as returned, and median")
            print("number of customers supplied by repair instead of the machine's own routes")
            print(repaired.groupby(["size", "selector"]).agg(
                raw=("best_was_raw", "mean"), customers_repaired=("customers_moved", "median")).round(2).to_string())
    wide = t.pivot_table(index=["size", "time_limit_s", "instance"], columns="selector", values="total")
    for machine in ("ae", "sqbm", "sa"):
        for rival in ("milp", "lns"):
            if machine in wide and rival in wide:
                d = (wide[machine] - wide[rival]).dropna()
                for (size, seconds), x in d.groupby(level=[0, 1]):
                    print(f"{machine} vs {rival}, N={size}, {seconds:g}s: better {(x < -1e-6).sum()}, "
                          f"equal {(x.abs() <= 1e-6).sum()}, worse {(x > 1e-6).sum()}")
    table.to_csv(args.out / "summary.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    for flag in ("check", "classical", "tune", "cloud", "summary"):
        p.add_argument(f"--{flag}", action="store_true")
    p.add_argument("--sizes", type=int, nargs="+", default=[50, 70])
    p.add_argument("--instances", type=int, nargs="+")
    p.add_argument("--times", type=float, nargs="+", default=[10.0], help="time limits, seconds")
    p.add_argument("--reference-s", type=float, default=60.0, help="long classical runs for the reference")
    p.add_argument("--lam", type=float, default=LAM)
    p.add_argument("--solvers", nargs="+", default=["ae", "sqbm"], choices=["ae", "sqbm", "sa"])
    p.add_argument("--alpha", type=float, help="constraint weight factor (default: tuned value)")
    p.add_argument("--sqbm-maxout", type=int, default=100)
    p.add_argument("--sa-sweeps", type=int, default=500, help="sweeps per read for --solvers sa")
    p.add_argument("--sa-reads", type=int, default=10, help="reads per round for --solvers sa")
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--graph", type=Path, default=rp.GRAPH)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if not (args.check or args.classical or args.tune or args.cloud or args.summary):
        p.error("choose one of --check --classical --tune --cloud --summary")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check:
        for key, prob in load_problems(TEST, args.sizes, args.instances or [0], args.lam, args.graph):
            Q = prob.quadratic()
            prob.model(DEFAULT_ALPHA)
            print(f"N={key[0]} #{key[1]}: {len(prob.columns)} route variables, {np.count_nonzero(Q)} pair terms, "
                  f"K={prob.K}, start total {prob.total(prob.start):.3f} km")
    if args.classical:
        classical(args)
    if args.tune or (args.cloud and set(args.solvers) - {"sa"}):
        from run_cloud_tests import load_keys
        print("keys found:", ", ".join(load_keys(Path(args.keys).expanduser())) or "none")
    if args.tune:
        tune(args)
    if args.cloud:
        alpha = args.alpha or chosen_alpha(args.out)
        problems = load_problems(TEST, args.sizes, args.instances, args.lam, args.graph)
        run_jobs(args.out / "cloud.jsonl",
                 ((k, prob, s, t, alpha) for k, prob in problems for t in args.times for s in args.solvers), args)
    if args.summary or args.cloud or args.classical:
        summary(args)


if __name__ == "__main__":
    main()
