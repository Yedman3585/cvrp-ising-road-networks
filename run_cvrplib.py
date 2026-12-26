#!/usr/bin/env python3
"""Standard CVRPLIB instances (sets A, B, E, P, up to 50 customers) with known optima: the same solvers and protocol as the city study.

Distances follow the CVRPLIB convention (EUC_2D rounded to the nearest integer; explicit matrices as given), so the stored optimum is the
optimum of the instance we solve. K is the minimum number of trucks from the instance name (-kK). Every solver gets 10 s; AE needs no weights
(Constraint mode); SQBM+ uses the pair chosen on the Almaty tuning instances; OR-Tools 10 s; HGS (PyVRP) is run for the same 10 s and, as
extra references, 15 s without and with the model's limit of T stops per vehicle (`long_T`: what the formulation can reach at best).

    python3 run_cvrplib.py gen                                  # data/cvrplib/raw/*.vrp -> data/instances/cvrplib/N<n>.json (5 instances ship with the repo)
    python3 run_cvrplib.py fetch                                # optional, needs internet and `pip install vrplib`: downloads the A/B/E/P instances
                                                                #   with up to 50 customers from CVRPLIB into data/cvrplib/raw/ (then run gen again)
    ~/classics-env/bin/python run_cvrplib.py hgs                # HGS references; needs the pyvrp 0.14 API (cloud copy of the repo, or a newer macOS)
    ~/qubo-env/bin/python -u run_cvrplib.py solve               # AE + SQBM+ + OR-Tools, 10 s each; resumes after an interruption
    ~/qubo-env/bin/python run_cvrplib.py summary                # gaps to the known optimum, per instance and pooled

Results: experiments/cvrplib/scaling_10000ms.jsonl, cvrplib_per_instance.csv, cvrplib_summary.csv.
Instance numbering inside each N<n>.json is stable: gen keeps the numbers of instances it has seen before and appends new ones.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from run_cities_cvrp import TIME_MS, boot, holm, read_jsonl, sqbm_weights

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "cvrplib" / "raw"
INSTANCES = ROOT / "data" / "instances" / "cvrplib"
OUT = ROOT / "experiments" / "cvrplib"
MAX_CUSTOMERS = 50
TOLERANCE = 1e-4          # "reaches the optimum": within 0.01 % (lengths are integers, so this means equal)

FETCH = """E-n13-k4 E-n22-k4 E-n23-k3 E-n30-k3 E-n31-k7 E-n33-k4 E-n51-k5
A-n32-k5 A-n33-k5 A-n33-k6 A-n34-k5 A-n36-k5 A-n37-k5 A-n37-k6 A-n38-k5 A-n39-k5 A-n39-k6 A-n44-k6 A-n45-k6 A-n45-k7 A-n46-k7 A-n48-k7
B-n31-k5 B-n34-k5 B-n35-k5 B-n38-k6 B-n39-k5 B-n41-k6 B-n43-k6 B-n44-k7 B-n45-k5 B-n45-k6 B-n50-k7 B-n50-k8
P-n16-k8 P-n19-k2 P-n20-k2 P-n21-k2 P-n22-k2 P-n22-k8 P-n23-k8 P-n40-k5 P-n45-k5 P-n50-k7 P-n50-k8 P-n50-k10""".split()


def read_optimum(name: str, instance: dict) -> tuple[float, str]:
    """(optimal value, where it came from): the .sol file if there is one (cost re-checked later), else the instance comment."""
    sol = RAW / f"{name}.sol"
    if sol.is_file():
        import vrplib
        solution = vrplib.read_solution(sol)
        return float(solution["cost"]), "sol"
    match = re.search(r"(?:Optimal|Best)[a-z ]*value\s*:?\s*(\d+)", str(instance.get("comment", "")), re.I)
    if not match:
        raise SystemExit(f"{name}: no .sol file and no optimal value in the comment")
    return float(match.group(1)), "comment"


def rounded_matrix(instance: dict) -> np.ndarray:
    D = np.asarray(instance["edge_weight"], float)
    return D if instance.get("edge_weight_type") == "EXPLICIT" else np.rint(D)   # nint, as CVRPLIB does


def build_entry(path: Path, index: int) -> dict:
    import vrplib
    name = path.stem
    instance = vrplib.read_instance(path)
    D = rounded_matrix(instance)
    demands = [int(d) for d in instance["demand"]]
    n = len(demands) - 1
    k = int(re.search(r"-k(\d+)", name).group(1))
    optimum, source = read_optimum(name, instance)
    if (RAW / f"{name}.sol").is_file():                       # the stored cost must be the cost of the stored routes on OUR matrix
        routes = vrplib.read_solution(RAW / f"{name}.sol")["routes"]
        length = sum(D[a, b] for r in routes for a, b in zip([0, *r], [*r, 0]))
        if abs(length - optimum) > 1e-6:
            raise SystemExit(f"{name}: routes of the .sol file cost {length}, file says {optimum}: rounding convention?")
    customers = [str(i) for i in range(1, n + 1)]
    return {"instance_idx": index, "name": name, "n_customers": n, "num_vehicles": k,
            "vehicle_capacity": int(instance["capacity"]), "depot": "0", "customers": customers,
            "demands": dict(zip(customers, demands[1:])), "demands_list": demands[1:],
            "dist_matrix": D.tolist(), "optimum": optimum, "optimum_source": source,
            "capacity_audit_feasible": bool(sum(demands) <= k * instance["capacity"])}


def gen(args) -> None:
    INSTANCES.mkdir(parents=True, exist_ok=True)
    manifest_path = INSTANCES / "manifest.json"
    known = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}   # {name: [size, instance_idx]}
    paths = sorted(p for p in RAW.glob("*.vrp"))
    by_size: dict[int, list] = {}
    for path in paths:
        entry = build_entry(path, 0)
        if entry["n_customers"] > MAX_CUSTOMERS:
            print(f"skip {path.stem}: {entry['n_customers']} customers")
            continue
        by_size.setdefault(entry["n_customers"], []).append(entry)
    manifest = {}
    for size, entries in sorted(by_size.items()):
        taken = {idx for name, (s, idx) in known.items() if s == size}
        nxt = max(taken, default=-1) + 1
        for entry in sorted(entries, key=lambda e: e["name"]):
            if entry["name"] in known and known[entry["name"]][0] == size:
                entry["instance_idx"] = known[entry["name"]][1]
            else:
                entry["instance_idx"] = nxt
                nxt += 1
            manifest[entry["name"]] = [size, entry["instance_idx"]]
        entries.sort(key=lambda e: e["instance_idx"])
        (INSTANCES / f"N{size}.json").write_text(json.dumps(entries))
        print(f"N{size}: " + ", ".join(f"#{e['instance_idx']} {e['name']} (K={e['num_vehicles']}, optimum {e['optimum']:.0f} from {e['optimum_source']})"
                                       for e in entries))
    for name, value in known.items():
        if name not in manifest:                              # keep numbers of instances whose raw file is gone
            manifest[name] = value
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))


def fetch(args) -> None:
    import vrplib
    RAW.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in FETCH:
        n = int(re.search(r"-n(\d+)", name).group(1)) - 1
        if n > MAX_CUSTOMERS:
            continue
        target = RAW / f"{name}.vrp"
        try:
            if not target.is_file():
                vrplib.download_instance(name, str(target))
            if not (RAW / f"{name}.sol").is_file():
                try:
                    vrplib.download_solution(name, str(RAW / f"{name}.sol"))
                except Exception as error:               # the comment of the instance may carry the optimum
                    print(f"{name}: no solution file ({error})")
            print("ok", name)
        except Exception as error:
            failed.append(name)
            print(f"{name}: {type(error).__name__}: {error}")
            target.unlink(missing_ok=True)
    print(f"\n{len(FETCH) - len(failed)} of {len(FETCH)} fetched; failed: {', '.join(failed) or 'none'}")
    print("now run:  python3 run_cvrplib.py gen")


def sizes() -> list[int]:
    found = sorted(int(p.stem[1:]) for p in INSTANCES.glob("N*.json"))
    if not found:
        raise SystemExit("no instances yet: run gen")
    return found


def hgs(args) -> None:
    target = INSTANCES / "reference_hgs.jsonl"
    if target.is_file() and not args.force:
        print(f"{target} exists (use --force to redo)")
        return
    cmd = [sys.executable, str(ROOT / "reference_hgs.py"), "--dir", str(INSTANCES), "--sizes", *map(str, sizes()),
           "--matched-s", f"{TIME_MS / 1000:g}", "--long-s", str(args.long_s), "--workers", str(args.workers), "--out", str(target)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def solve(args) -> None:
    from run_cloud_tests import load_keys
    try:
        found = load_keys(Path(args.keys).expanduser())
    except SystemExit:
        if not args.dry_run:
            raise
        found = []
    print("keys found:", ", ".join(found) or "none")
    need = {"ae": "AMPLIFY_AE_TOKEN", "sqbm": "SQBM_TOKEN"}
    missing = [need[s] for s in args.solvers if need[s] not in found]
    if missing and not args.dry_run:
        raise SystemExit("no key of this type in the file: " + ", ".join(missing))
    weight, capacity_weight = sqbm_weights()
    out = OUT / f"scaling_{TIME_MS}ms.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    count = sum(len(json.loads((INSTANCES / f"N{s}.json").read_text())) for s in sizes())
    cmd = [sys.executable, str(ROOT / "pilot_ising.py"), "--solvers", *args.solvers, "--sizes", *map(str, sizes()),
           "--instances", str(INSTANCES), "--time-ms", str(TIME_MS), "--ortools-s", f"{TIME_MS / 1000:g}",
           "--weight", str(weight), "--capacity-weight", str(capacity_weight), "--sqbm-maxout", "100"]
    cmd += ["--dry-run"] if args.dry_run else ["--out", str(out), "--resume"]
    print(f"{count} instances x {len(args.solvers)} solvers = {count * len(args.solvers)} cloud jobs, SQBM+ weights {weight}/{capacity_weight}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def summary(args) -> None:
    from run_scaling import check_routes
    entries = {}
    for size in sizes():
        for entry in json.loads((INSTANCES / f"N{size}.json").read_text()):
            entries[(size, entry["instance_idx"])] = entry
    references: dict = {}
    for r in read_jsonl(INSTANCES / "reference_hgs.jsonl"):
        references.setdefault((r["size"], r["instance"]), {})[r["variant"]] = r
    latest = {}
    for r in read_jsonl(OUT / f"scaling_{TIME_MS}ms.jsonl"):
        if "error" not in r:
            latest[(r["size"], r["instance"], r["solver"])] = r
    if not latest:
        raise SystemExit(f"no finished jobs in {OUT}")

    names = {"ae": "Amplify AE", "sqbm": "SQBM+"}
    rows, checked, beaten = [], 0, []
    for (size, idx), entry in sorted(entries.items()):
        lengths = {}
        for solver, label in names.items():
            r = latest.get((size, idx, solver))
            if r is None:
                continue
            found = []
            for s in r["solutions"]:
                if s.get("repaired_routes"):
                    length = check_routes(entry, s["repaired_routes"])
                    assert abs(length - s["repaired_m"]) < 1e-3, "stored length does not match the routes"
                    found.append(length)
                    checked += 1
            lengths[label] = min(found) if found else None
            lengths[label + " raw"] = r["best_raw_m"] is not None
        ortools = next((r["ortools_m"] for solver in names if (r := latest.get((size, idx, solver)))), None)
        if ortools is not None:
            lengths["OR-Tools"] = ortools
        for variant, label in ((f"matched_{TIME_MS // 1000}s", "HGS, same time"), ("long", "HGS 15 s"), ("long_T", "HGS 15 s, T stops")):
            ref = references.get((size, idx), {}).get(variant)
            if ref and ref["feasible"]:
                lengths[label] = ref["length_m"]
        row = {"instance": entry["name"], "N": size, "K": entry["num_vehicles"], "optimum": entry["optimum"],
               "T": references.get((size, idx), {}).get("long_T", {}).get("T")}
        for label in ("Amplify AE", "SQBM+", "OR-Tools", "HGS, same time", "HGS 15 s", "HGS 15 s, T stops"):
            length = lengths.get(label)
            row[label] = None if length is None else round(100 * (length / entry["optimum"] - 1), 3)
            if length is not None and length < entry["optimum"] * (1 - TOLERANCE):
                beaten.append((entry["name"], label, length, entry["optimum"]))
        row["AE raw feasible"] = lengths.get("Amplify AE raw")
        row["SQBM+ raw feasible"] = lengths.get("SQBM+ raw")
        rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "cvrplib_per_instance.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    methods = [m for m in ("Amplify AE", "SQBM+", "OR-Tools", "HGS, same time", "HGS 15 s", "HGS 15 s, T stops")
               if any(r[m] is not None for r in rows)]
    show = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"\nGap to the known optimum, %, per instance ({TIME_MS // 1000} s per solver; '-' = no feasible solution):")
    print(f"{'instance':<10}{'N':>3}{'K':>3}{'T':>3}{'opt':>6}" + "".join(f"{m:>19}" for m in methods))
    for r in rows:
        print(f"{r['instance']:<10}{r['N']:>3}{r['K']:>3}{str(r['T'] or '-'):>3}{r['optimum']:>6.0f}" + "".join(f"{show(r[m]):>19}" for m in methods))

    summary_rows = []
    print(f"\nPooled over {len(rows)} instances: mean gap [95% bootstrap CI], at the optimum, feasible")
    for m in methods:
        gaps = np.array([r[m] for r in rows if r[m] is not None], float)
        if len(gaps) == 0:
            continue
        mean, lo, hi = boot(gaps)
        summary_rows.append({"method": m, "instances": len(rows), "feasible": len(gaps), "at_optimum": int((gaps <= 100 * TOLERANCE).sum()),
                             "mean_gap_pct": round(mean, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                             "median_gap_pct": round(float(np.median(gaps)), 3), "max_gap_pct": round(float(gaps.max()), 3)})
        print(f"  {m:<19}{mean:6.2f} [{lo:5.2f}, {hi:5.2f}]   {int((gaps <= 100 * TOLERANCE).sum()):>3}/{len(rows)} at optimum   {len(gaps)}/{len(rows)} feasible   max {gaps.max():.2f}")
    with (OUT / "cvrplib_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    pairs = [("Amplify AE", "OR-Tools"), ("SQBM+", "OR-Tools"), ("Amplify AE", "SQBM+")]
    results = []
    from scipy.stats import wilcoxon
    for a, b in pairs:
        diff = np.array([r[a] - r[b] for r in rows if r.get(a) is not None and r.get(b) is not None], float)
        if len(diff) >= 6:
            p = 1.0 if np.all(diff == 0) else float(wilcoxon(diff).pvalue)
            mean, lo, hi = boot(diff)
            results.append([a, b, len(diff), mean, lo, hi, int((diff < 0).sum()), int((diff == 0).sum()), int((diff > 0).sum()), p])
    if results:
        adjusted = holm([r[-1] for r in results])
        print("\nPaired differences in gap, percentage points (first minus second; negative = first better):")
        for r, ph in zip(results, adjusted):
            print(f"  {r[0]} - {r[1]}: n={r[2]}  {r[3]:+.2f} [{r[4]:+.2f}, {r[5]:+.2f}]  better/equal/worse {r[6]}/{r[7]}/{r[8]}  p {r[9]:.3f}  Holm {ph:.3f}")
    tight = [r for r in rows if r["HGS 15 s, T stops"] is not None and r["HGS 15 s"] is not None and r["HGS 15 s, T stops"] > r["HGS 15 s"] + 100 * TOLERANCE]
    if tight:
        print(f"\nThe model's limit of T stops per vehicle excludes the best HGS solution on {len(tight)} of {len(rows)} instances "
              f"(mean cost {np.mean([r['HGS 15 s, T stops'] - r['HGS 15 s'] for r in tight]):.2f} pp): " + ", ".join(r["instance"] for r in tight))
    for item in beaten:
        print("BELOW THE OPTIMUM (check the data or the rounding): %s %s %.0f < %.0f" % item)
    print(f"{checked} annealer solutions re-checked on the original data")
    print("tables:", OUT / "cvrplib_summary.csv", OUT / "cvrplib_per_instance.csv")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["gen", "fetch", "hgs", "solve", "summary"])
    p.add_argument("--solvers", nargs="+", default=["ae", "sqbm"], choices=["ae", "sqbm"])
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--long-s", type=float, default=15.0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    {"gen": gen, "fetch": fetch, "hgs": hgs, "solve": solve, "summary": summary}[args.step](args)


if __name__ == "__main__":
    main()
