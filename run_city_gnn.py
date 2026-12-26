#!/usr/bin/env python3
"""Does the AE-trained penalty GNN transfer to other cities?  The same test in all four cities.

The GNN (experiments/ae_retrain/gnn_ae.pt) was trained on Almaty instances only.  Here it is applied, unchanged, to held-out instances of
Almaty (the existing center4km_holdout) and of New York, London, Tokyo (data/instances/<city>4km_holdout: 16 instances each for N = 10, 15, 20,
capacity 60, K = ceil(N/4), generated like the Almaty holdout but from city graphs and seeds that no training or tuning set uses).
Amplify AE in Qubo mode, 10 s, one run per instance and configuration; three configurations in every city:
  gnn_ae       penalties predicted by the GNN for that instance
  static_best  the best fixed configuration of the AE labels (the same for all instances)
  aggressive   a hand-set fixed configuration from the first overnight run
The reference for every gap is OR-Tools, 2 s (as in ae_gnn_retrain.py); an infeasible answer counts as a gap of 100 pp.

    ~/qubo-env/bin/python run_city_gnn.py check                       # offline: instance sets, model and config are found
    ~/qubo-env/bin/python -u run_city_gnn.py run                      # 3 new cities: 144 AE jobs each (~35 min); Almaty: only the 48 'aggressive' jobs; resumes
    ~/qubo-env/bin/python run_city_gnn.py report                      # per city and N, then pooled paired differences with Holm correction

Results: experiments/cities_gnn/<city>/validate.jsonl.  The Almaty file starts as a copy of the records of experiments/ae_retrain/validate.jsonl
(gnn_ae and static_best from 2026-12-14), so those runs are not repeated; the original file is not touched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import ae_gnn_retrain as ar
import overnight_ae_gnn as oa
from run_cities_cvrp import boot, holm

ROOT = ar.ROOT
CITIES = ("almaty", "newyork", "london", "tokyo")
SIZES = (10, 15, 20)
OUT = ROOT / "experiments" / "cities_gnn"
NAMES = ("gnn_ae", "static_best", "aggressive")
PAIRS = (("gnn_ae", "static_best"), ("gnn_ae", "aggressive"), ("static_best", "aggressive"))


def holdout_dir(city: str) -> Path:
    return ar.HOLDOUT_DIR if city == "almaty" else ROOT / "data" / "instances" / f"{city}4km_holdout"


def log_path(city: str) -> Path:
    return OUT / city / "validate.jsonl"


def set_name(city: str) -> str:
    return "holdout" if city == "almaty" else f"holdout_{city}"


def seed_almaty() -> None:
    target, source = log_path("almaty"), ar.OUT / "validate.jsonl"
    if not target.is_file() and source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        print(f"almaty: copied {source.name} -> {target} (gnn_ae and static_best are already done)")


def check(args) -> None:
    meta = json.loads((ar.OUT / "train_meta.json").read_text())
    print("static_best:", ar.fmt_cfg(meta["static_best"]["cfg"]))
    print("aggressive :", ar.fmt_cfg(oa.FIXED_CONFIGS["aggressive"]))
    print("model file :", (ar.OUT / "gnn_ae.pt").is_file(), "| GNN code importable:", oa.HAS_GNN, "" if oa.HAS_GNN else oa.GNN_IMPORT_ERROR)
    for city in args.city:
        sets = oa.load_instances(holdout_dir(city), list(SIZES))
        print(f"{city:8s}", {n: len(v) for n, v in sets.items()}, "->", log_path(city))


def run(args) -> None:
    meta = json.loads((ar.OUT / "train_meta.json").read_text())
    static_cfg, aggressive = meta["static_best"]["cfg"], oa.FIXED_CONFIGS["aggressive"]
    if args.fake:
        def predict(entry):
            return {**static_cfg, "lambda_capacity": static_cfg["lambda_capacity"] * 1.1}, {}
    else:
        if not oa.HAS_GNN:
            raise SystemExit(f"GNN code not importable: {oa.GNN_IMPORT_ERROR}")
        ar.need_token(args)
        model = ar.load_model(meta, False)

        def predict(entry):
            return ar.predict_cfg(model, entry, meta)
    seed_almaty()
    for city in args.city:
        log = log_path(city)
        log.parent.mkdir(parents=True, exist_ok=True)
        old = ar.read_jsonl(log)
        for r in old:                                           # keep the OR-Tools reference of earlier runs, it is not deterministic
            if r.get("ortools_m"):
                ar._REF[(r["set"], r["size"], r["instance"])] = r["ortools_m"]
        runner = ar.Runner(log, lambda r: (r["size"], r["instance"], r["name"]), args.fake, args.time_ms)
        insts = oa.load_instances(holdout_dir(city), list(SIZES), limit=0)
        total = sum(len(v) for v in insts.values()) * len(NAMES)
        print(f"\n=== {city}: {total} jobs, {len(runner.done)} already done", flush=True)
        for i in range(max(len(v) for v in insts.values())):
            for size, rows in sorted(insts.items()):
                if i >= len(rows):
                    continue
                entry = rows[i]
                number = entry.get("instance_idx", i)
                todo = [n for n in NAMES if (size, number, n) not in runner.done]
                if not todo:
                    continue
                pred, info = predict(entry)
                configs = {"gnn_ae": pred, "static_best": static_cfg, "aggressive": aggressive}
                for name in todo:
                    rec = runner.run(entry, configs[name], {"set": set_name(city), "size": size, "instance": number, "name": name,
                                                            **({"pred": info} if name == "gnn_ae" else {})})
                    if rec:
                        g = ar.gap_of(rec)
                        print(f"  {city} N={size} #{number:<3} {name:<12} gap={'-' if g is None else f'{g:+.1f}%'}", flush=True)


# ------------------------------------------------------------------ report
def sign_p(wins: int, losses: int) -> float:
    return ar._sign_p(wins, losses)


def load(city: str) -> dict:
    """{(size, name): {instance: gap or None}}"""
    series = defaultdict(dict)
    for r in ar.read_jsonl(log_path(city)):
        if "error" not in r and r.get("name") in NAMES:
            series[(r["size"], r["name"])][r["instance"]] = ar.gap_of(r)
    return series


def report(args) -> None:
    data = {city: load(city) for city in args.city}
    print("\nGap to OR-Tools (2 s), %: mean over jobs with a feasible repaired answer | feasible jobs | mean with infeasible = 100 pp")
    print(f"{'city':<9}{'N':>3}" + "".join(f"{n:>26}" for n in NAMES))
    for city in args.city:
        for size in SIZES:
            cells = []
            for name in NAMES:
                gaps = list(data[city].get((size, name), {}).values())
                feasible = [g for g in gaps if g is not None]
                cells.append("-" if not gaps else
                             f"{np.mean(feasible) if feasible else float('nan'):5.1f} | {len(feasible):>2}/{len(gaps):<2} | {np.mean([ar.penalised(g) for g in gaps]):5.1f}")
            print(f"{city:<9}{size:>3}" + "".join(f"{c:>26}" for c in cells))
    tests = []
    for scope in [*SIZES, "all"]:
        for a, b in PAIRS:
            diffs = []
            for city in args.city:
                for size in (SIZES if scope == "all" else (scope,)):
                    ga, gb = data[city].get((size, a), {}), data[city].get((size, b), {})
                    diffs += [ar.penalised(ga[i]) - ar.penalised(gb[i]) for i in ga if i in gb]
            if len(diffs) < 6:
                continue
            d = np.array(diffs)
            m, lo, hi = boot(d)
            wins, losses = int((d < -1e-9).sum()), int((d > 1e-9).sum())
            tests.append([scope, a, b, len(d), m, lo, hi, wins, len(d) - wins - losses, losses, sign_p(wins, losses)])
    if tests:
        adjusted = holm([t[-1] for t in tests])
        print("\nPaired differences, pp, all cities pooled (first minus second; negative = first better; infeasible = 100 pp); "
              "instance = unit, one run per pair:")
        print(f"{'N':>4} {'first':<12}{'second':<12}{'n':>4}{'mean [95% CI]':>24}{'better/equal/worse':>20}{'p (sign)':>10}{'Holm':>8}")
        for t, ph in zip(tests, adjusted):
            print(f"{t[0]!s:>4} {t[1]:<12}{t[2]:<12}{t[3]:>4}{f'{t[4]:+.2f} [{t[5]:+.2f}, {t[6]:+.2f}]':>24}"
                  f"{f'{t[7]}/{t[8]}/{t[9]}':>20}{t[10]:>10.3f}{ph:>8.3f}")
        print(f"Holm correction over all {len(tests)} tests above.")
    for city in args.city:                                      # per-city paired difference gnn_ae - static_best, to see where the transfer breaks
        line = []
        for size in SIZES:
            ga, gb = data[city].get((size, "gnn_ae"), {}), data[city].get((size, "static_best"), {})
            d = [ar.penalised(ga[i]) - ar.penalised(gb[i]) for i in ga if i in gb]
            line.append(f"N={size}: {np.mean(d):+.1f} ({sum(x < -1e-9 for x in d)}/{sum(x > 1e-9 for x in d)})" if d else f"N={size}: -")
        print(f"gnn_ae - static_best, {city:<8} " + "   ".join(line) + "   (mean pp; better/worse instances)")
    OUT.mkdir(parents=True, exist_ok=True)
    import csv
    with (OUT / "gnn_transfer_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["city", "N", "config", "jobs", "feasible", "mean_gap_feasible", "mean_gap_penalised"])
        for city in args.city:
            for size in SIZES:
                for name in NAMES:
                    gaps = list(data[city].get((size, name), {}).values())
                    feasible = [g for g in gaps if g is not None]
                    writer.writerow([city, size, name, len(gaps), len(feasible),
                                     "" if not feasible else round(float(np.mean(feasible)), 2),
                                     "" if not gaps else round(float(np.mean([ar.penalised(g) for g in gaps])), 2)])
    print("\ntable:", OUT / "gnn_transfer_summary.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "run", "report"])
    p.add_argument("--city", nargs="+", default=list(CITIES), choices=list(CITIES))
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--time-ms", type=int, default=10000)
    p.add_argument("--fake", action="store_true", help="offline test with a synthetic solver; sends nothing")
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    {"check": check, "run": run, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
