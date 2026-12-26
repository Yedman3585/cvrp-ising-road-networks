#!/usr/bin/env python3
"""Anytime curves: how does the gap to the best known HGS length change with the time a solver gets?

Same protocol as run_cities_cvrp.py (capacity 60, K = ceil(N/4), road metres, the same instances, SQBM+ fixed weights 0.5 / 0.1),
but with shorter time limits. The 10 s point is NOT run again: it is taken from the finished main experiment
(experiments/cities_cvrp/<city>/fixed_w0.5_c0.1/scaling_per_instance.csv), so the instances, the best known lengths and the
10 s results are exactly those of the paper tables. Each time limit is an independent run: this is a curve of
"result after T seconds", not the trajectory of one run (the cloud solvers do not expose their internal state).

New runs: AE and SQBM+ (cloud, one job per instance and time limit), OR-Tools at the same time limits (local, same call), and
HGS = PyVRP at the same time limits (separate step `hgs`, needs pyvrp: use ~/classics-env/bin/python; on a Mac with an old macOS the
PyVRP binary does not load, then the hgs_<T>ms.jsonl files can be produced on any other machine with the same call and copied in).

    ~/qubo-env/bin/python run_anytime.py plan                       # prints what would be sent and the expected solver time; sends nothing
    ~/qubo-env/bin/python run_anytime.py check                      # offline: builds the models for every city, sends nothing
    caffeinate -i ~/qubo-env/bin/python -u run_anytime.py run --go  # the cloud + OR-Tools part (about 1.5-2 h with the defaults); resumes
    ~/classics-env/bin/python -u run_anytime.py hgs                 # HGS at 1, 2, 5, 10 s on this machine (about 15 min); resumes
    ~/qubo-env/bin/python run_anytime.py summary                    # tables and the figure

Results: experiments/cities_cvrp/<city>/anytime/anytime_<T>ms.jsonl and hgs_<T>ms.jsonl;
experiments/cities_cvrp/anytime_per_instance.csv, anytime_summary.csv, anytime_curves.png.
After an interruption (for example when the plan's quota runs out) run the same command again: finished jobs are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import run_cities_cvrp as rc
from run_scaling import check_routes

ROOT = Path(__file__).resolve().parent
SIZES = (30, 50, 70)
LIMIT = 8                                    # instances 0..7 of each size and city (the 16 of the main experiment are not all repeated)
TIMES_MS = (1000, 2000, 5000)                # new cloud runs; 10 s comes from the main experiment
HGS_TIMES_MS = (1000, 2000, 5000, 10000)
MAIN_S = 10
WEIGHTS = (0.5, 0.1)                         # SQBM+ one-hot / capacity weight of the main (fixed-weight) variant
OVERHEAD_S = 4.5                             # queueing and transfer per cloud job (main run: wall 14.3 s for a 10 s job)
METHODS = ("Amplify AE", "SQBM+", "OR-Tools", "HGS, same time")
NAMES = {"ae": "Amplify AE", "sqbm": "SQBM+"}


def anytime_dir(city: str) -> Path:
    return rc.out_dir(city) / "anytime"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def entries(city: str, size: int) -> dict:
    return {e["instance_idx"]: e for e in json.loads((rc.inst_dir(city) / f"N{size}.json").read_text())}


# ------------------------------------------------------------------ plan
def plan(args) -> None:
    instances = len(args.city) * len(args.sizes) * args.limit
    cloud_jobs = instances * len(args.solvers) * len(args.times)
    solver_s = instances * len(args.solvers) * sum(args.times) / 1000
    classic_s = instances * sum(args.times) / 1000                       # OR-Tools runs once per instance and time limit
    wall_h = (solver_s + cloud_jobs * OVERHEAD_S + classic_s) / 3600
    print(f"cities {', '.join(args.city)}; N = {', '.join(map(str, args.sizes))}; instances 0..{args.limit - 1} of each; "
          f"time limits {', '.join(f'{t / 1000:g}' for t in args.times)} s; solvers {', '.join(args.solvers)}")
    print(f"{instances} instances x {len(args.solvers)} cloud solvers x {len(args.times)} time limits = {cloud_jobs} cloud jobs")
    print(f"cloud solver time requested: {solver_s / 60:.0f} min  (check it against what your Fixstars plan still allows)")
    print(f"OR-Tools, local: {classic_s / 60:.0f} min; expected wall time of the whole run: about {wall_h:.1f} h")
    print(f"the {MAIN_S} s point is taken from the finished main run and costs nothing")


# ------------------------------------------------------------------ run (cloud + OR-Tools)
def run(args) -> None:
    plan(args)
    if args.check:
        found = []
    else:
        if not args.go:
            print("\nnothing sent: add --go to start")
            return
        from run_cloud_tests import load_keys
        found = load_keys(Path(args.keys).expanduser())
        print("keys found:", ", ".join(found) or "none")
        need = {"ae": "AMPLIFY_AE_TOKEN", "sqbm": "SQBM_TOKEN"}
        missing = [need[s] for s in args.solvers if need[s] not in found]
        if missing:
            raise SystemExit("no key of this type in the file: " + ", ".join(missing))
    for t in args.times:                                                 # outer loop = time limit: an interruption leaves whole time limits done
        for city in args.city:
            out = anytime_dir(city) / f"anytime_{t}ms.jsonl"
            cmd = [sys.executable, str(ROOT / "pilot_ising.py"), "--solvers", *args.solvers, "--sizes", *map(str, args.sizes),
                   "--instances", str(rc.inst_dir(city)), "--limit", str(args.limit), "--time-ms", str(t),
                   "--ortools-s", f"{t / 1000:g}", "--weight", str(WEIGHTS[0]), "--capacity-weight", str(WEIGHTS[1]),
                   "--sqbm-maxout", "100"]
            if args.check:
                cmd += ["--dry-run"]
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                cmd += ["--out", str(out), "--resume"]
            print(f"\n=== {t / 1000:g} s, {city}", flush=True)
            try:
                subprocess.run(cmd, check=True, cwd=ROOT)
            except subprocess.CalledProcessError:
                raise SystemExit("\nstopped (see the message above). Fix the cause or wait for the quota, then run the same command again: "
                                 "finished jobs are skipped.")


# ------------------------------------------------------------------ HGS at the same time limits
def hgs(args) -> None:
    from reference_hgs import solve as hgs_solve                         # needs pyvrp
    for t in args.hgs_times:
        for city in args.city:
            path = anytime_dir(city) / f"hgs_{t}ms.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            done = {(r["size"], r["instance"]) for r in read_jsonl(path)}
            with path.open("a") as log:
                for size in args.sizes:
                    for number, entry in sorted(entries(city, size).items()):
                        if number >= args.limit or (size, number) in done:
                            continue
                        r = hgs_solve(entry, t / 1000, None, 3)          # same call as the 'matched' reference: no stop limit, seed 3
                        log.write(json.dumps({"size": size, "instance": number, "seconds": t / 1000, "feasible": r["feasible"],
                                              "length_m": r["length_m"], "seed": 3}) + "\n")
                        log.flush()
                        print(f"{city} N={size} #{number} {t / 1000:g} s: {r['length_m']}", flush=True)


# ------------------------------------------------------------------ summary
def gap(length, best):
    return None if length is None else 100 * (length / best - 1)


def collect(args) -> list[dict]:
    rows = []
    for city in args.city:
        main = rc.variant_dir(city, WEIGHTS) / "scaling_per_instance.csv"
        if not main.is_file():
            raise SystemExit(f"missing {main}: run `run_cities_cvrp.py summary --weights 0.5 0.1` first")
        reference, base = {}, []
        with main.open() as handle:
            for r in csv.DictReader(handle):
                key = (int(r["N"]), int(r["instance"]))
                reference[key] = float(r["best_known_m"])
                if int(r["time_s"]) == MAIN_S and int(r["N"]) in args.sizes and int(r["instance"]) < args.limit:
                    base.append(r)
        for r in base:                                                   # the 10 s point of every method: the main experiment as it is
            method = "HGS, same time" if r["method"].startswith("HGS") else r["method"]
            if method == "HGS, same time":
                continue                                                 # HGS is re-run on this machine for every time limit, 10 s included
            length = float(r["length_m"]) if r["length_m"] not in ("", "nan") else None
            rows.append({"city": city, "N": int(r["N"]), "instance": int(r["instance"]), "time_s": MAIN_S, "method": method,
                         "length_m": length, "best_known_m": reference[(int(r["N"]), int(r["instance"]))],
                         "raw_feasible": r["raw_feasible"], "source": "main run"})
        for t in args.times:
            by_size = {size: entries(city, size) for size in args.sizes}
            ortools_seen = set()
            for rec in read_jsonl(anytime_dir(city) / f"anytime_{t}ms.jsonl"):
                if "error" in rec or rec["size"] not in args.sizes or rec["instance"] >= args.limit:
                    continue
                if rec["solver"] == "sqbm" and (rec.get("weight"), rec.get("capacity_weight")) != WEIGHTS:
                    continue
                key = (rec["size"], rec["instance"])
                entry = by_size[rec["size"]][rec["instance"]]
                lengths = []
                for s in rec["solutions"]:
                    if s.get("repaired_routes"):
                        length = check_routes(entry, s["repaired_routes"])
                        assert abs(length - s["repaired_m"]) < 1e-3, "stored length does not match the routes"
                        lengths.append(length)
                rows.append({"city": city, "N": rec["size"], "instance": rec["instance"], "time_s": t / 1000,
                             "method": NAMES[rec["solver"]], "length_m": min(lengths) if lengths else None,
                             "best_known_m": reference[key], "raw_feasible": rec["best_raw_m"] is not None,
                             "source": "anytime run", "found_at_reported": sum(s.get("found_at_s") is not None for s in rec["solutions"]),
                             "solutions": len(rec["solutions"])})
                if key not in ortools_seen and rec.get("ortools_m") is not None and abs(rec.get("ortools_s", 0) - t / 1000) < 1e-9:
                    ortools_seen.add(key)
                    rows.append({"city": city, "N": key[0], "instance": key[1], "time_s": t / 1000, "method": "OR-Tools",
                                 "length_m": rec["ortools_m"], "best_known_m": reference[key], "raw_feasible": True,
                                 "source": "anytime run"})
        for t in args.hgs_times:
            for rec in read_jsonl(anytime_dir(city) / f"hgs_{t}ms.jsonl"):
                if rec["size"] in args.sizes and rec["instance"] < args.limit:
                    rows.append({"city": city, "N": rec["size"], "instance": rec["instance"], "time_s": t / 1000,
                                 "method": "HGS, same time", "length_m": rec["length_m"] if rec["feasible"] else None,
                                 "best_known_m": reference[(rec["size"], rec["instance"])], "raw_feasible": rec["feasible"],
                                 "source": "hgs_<T>ms.jsonl (PyVRP 0.14.1, seed 3)"})
    for r in rows:
        r["gap_pct"] = gap(r["length_m"], r["best_known_m"])
    return rows


def summary(args) -> None:
    rows = collect(args)
    new = [r for r in rows if r["source"] != "main run"]
    if not new:
        print("no anytime results yet; the table would contain only the 10 s point")
    out = rc.EXPERIMENT
    fields = ["city", "N", "instance", "time_s", "method", "length_m", "best_known_m", "gap_pct", "raw_feasible", "source",
              "found_at_reported", "solutions"]
    with (out / "anytime_per_instance.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    table = []
    for size in args.sizes:
        for method in METHODS:
            mine = [r for r in rows if r["N"] == size and r["method"] == method]
            times = sorted({r["time_s"] for r in mine})
            per_time = {t: {(r["city"], r["instance"]): r["gap_pct"] for r in mine if r["time_s"] == t} for t in times}
            common = None
            for t in times:                                              # instances this method solved at every time limit
                ok = {k for k, g in per_time[t].items() if g is not None}
                common = ok if common is None else common & ok
            for t in times:
                gaps = [g for g in per_time[t].values() if g is not None]
                shared = [per_time[t][k] for k in sorted(common or ())]   # sorted: the bootstrap must not depend on set order
                m, lo, hi = rc.boot(gaps) if gaps else (np.nan,) * 3
                ms, los, his = rc.boot(shared) if shared else (np.nan,) * 3
                table.append({"N": size, "method": method, "time_s": t, "instances": len(per_time[t]), "feasible": len(gaps),
                              "mean_gap_pct": m, "ci_lo": lo, "ci_hi": hi, "common_n": len(shared),
                              "common_mean_gap_pct": ms, "common_ci_lo": los, "common_ci_hi": his,
                              "below_best_known": sum(g < -1e-6 for g in gaps)})
    if table:
        with (out / "anytime_summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    show = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.2f}"
    print(f"\nGap to the best known HGS length, %, mean over instances [95% bootstrap CI]; cities: {', '.join(args.city)}; "
          f"instances 0..{args.limit - 1} of each size")
    print(f"{'N':>3} {'method':<16}{'time':>6}{'feas/inst':>11}{'mean gap':>22}{'common-set gap':>30}")
    for r in table:
        mean_text = "{} [{}, {}]".format(show(r["mean_gap_pct"]), show(r["ci_lo"]), show(r["ci_hi"]))
        common_text = "{} [{}, {}] n={}".format(show(r["common_mean_gap_pct"]), show(r["common_ci_lo"]),
                                                 show(r["common_ci_hi"]), r["common_n"])
        print(f"{r['N']:>3} {r['method']:<16}{r['time_s']:>5g}s{r['feasible']:>6}/{r['instances']:<4}"
              f"{mean_text:>22}{common_text:>30}")
    print("\n'common-set gap' averages only the instances the method solved at every time limit, so that the curve is not moved by instances dropping in and out.")
    beaten = sum(r["below_best_known"] for r in table)
    if beaten:
        print(f"{beaten} method-instance results are shorter than the stored best known length (negative gap).")
    reported = [r for r in new if r.get("found_at_reported") is not None]
    if reported:
        total = sum(r["solutions"] for r in reported)
        print(f"samples with a reported time of discovery: {sum(r['found_at_reported'] for r in reported)} of {total}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no figure")
        return
    fig, axes = plt.subplots(1, len(args.sizes), figsize=(4.2 * len(args.sizes), 3.6), sharey=False, squeeze=False)
    for ax, size in zip(axes[0], args.sizes):
        for method in METHODS:
            pts = sorted((r["time_s"], r["common_mean_gap_pct"], r["common_ci_lo"], r["common_ci_hi"])
                         for r in table if r["N"] == size and r["method"] == method and np.isfinite(r["common_mean_gap_pct"]))
            if not pts:
                continue
            x, y, lo, hi = map(np.array, zip(*pts))
            ax.plot(x, y, marker="o", label=method)
            ax.fill_between(x, lo, hi, alpha=0.15)
        ax.set_xscale("log")
        ax.set_xlabel("time limit per run, s")
        ax.set_ylabel("mean gap to best known HGS, %")
        ax.set_title(f"N = {size}")
        ax.set_xticks(sorted({r["time_s"] for r in table}))
        ax.set_xticklabels([f"{t:g}" for t in sorted({r["time_s"] for r in table})])
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "anytime_curves.png", dpi=200)
    plt.close(fig)
    print("saved:", out / "anytime_curves.png", out / "anytime_summary.csv", out / "anytime_per_instance.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("command", choices=["plan", "check", "run", "hgs", "summary"])
    p.add_argument("--city", nargs="+", default=list(rc.CITIES))
    p.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    p.add_argument("--limit", type=int, default=LIMIT, help="first N instances of every size and city")
    p.add_argument("--times", nargs="+", type=int, default=list(TIMES_MS), help="cloud time limits in ms (10000 is taken from the main run)")
    p.add_argument("--hgs-times", nargs="+", type=int, default=list(HGS_TIMES_MS))
    p.add_argument("--solvers", nargs="+", default=["ae", "sqbm"], choices=["ae", "sqbm"])
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--go", action="store_true", help="really send cloud jobs")
    args = p.parse_args()
    args.check = args.command == "check"
    if MAIN_S * 1000 in args.times:
        raise SystemExit("10 s is not re-run: it comes from the main experiment")
    {"plan": plan, "check": run, "run": run, "hgs": hgs, "summary": summary}[args.command](args)


if __name__ == "__main__":
    main()
