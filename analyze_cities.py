#!/usr/bin/env python3
"""Summaries of the per-city classics runs: ALNS (no pool) vs HGS (length only) vs HiGHS on the route pool.

    python analyze_cities.py --root DIR [--cities newyork london tokyo]

Reads DIR/<city>/results.jsonl (alns + hgs) and DIR/<city>_pool/results.jsonl or the same file (highs).
Writes DIR/city_summary.csv and DIR/city_pool_summary.csv and prints both.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def load(path):
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []
    return pd.DataFrame([r for r in rows if "error" not in r and r.get("total") is not None])


def wil(a, b):
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 6 or np.all(d == 0):
        return np.nan
    return wilcoxon(d, method="exact" if len(d) <= 50 else "auto").pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cities", nargs="+", default=["newyork", "london", "tokyo"])
    args = ap.parse_args()
    root = Path(args.root)
    main_rows, pool_rows = [], []
    for city in args.cities:
        frames = [load(root / city / "results.jsonl"), load(root / f"{city}_pool" / "results.jsonl")]
        df = pd.concat([f for f in frames if len(f)], ignore_index=True)
        if df.empty:
            continue
        key = ["size", "instance", "lam"]
        al = df[df.solver == "alns"].set_index(key)
        hg = df[df.solver == "hgs"].set_index(key)
        hi = df[(df.solver == "highs")].set_index(key)
        for (size, lam), _ in al.groupby(["size", "lam"]):
            a = al.xs((size, slice(None), lam), level=("size", "instance", "lam")) if False else al[(al.index.get_level_values("size") == size) & (al.index.get_level_values("lam") == lam)]
            h = hg.reindex(a.index)
            m = h["total"].notna()
            if m.sum():
                gap = (h.loc[m, "total"] / a.loc[m, "total"] - 1) * 100
                main_rows.append(dict(city=city, size=size, lam=lam, n=int(m.sum()),
                                      alns_total=a.loc[m, "total"].mean(), hgs_total=h.loc[m, "total"].mean(),
                                      hgs_worse_pct_mean=gap.mean(), hgs_worse_pct_min=gap.min(), hgs_worse_pct_max=gap.max(),
                                      alns_better_n=int((a.loc[m, "total"] < h.loc[m, "total"]).sum()),
                                      alns_len=a.loc[m, "length_km"].mean(), hgs_len=h.loc[m, "length_km"].mean(),
                                      alns_shared=a.loc[m, "shared_km"].mean(), hgs_shared=h.loc[m, "shared_km"].mean(),
                                      alns_feasible=int(a["feasible"].sum()), p_wilcoxon=wil(a.loc[m, "total"], h.loc[m, "total"])))
            p = hi.reindex(a.index)
            mp = p["total"].notna()
            if mp.sum():
                gap = (p.loc[mp, "total"] / a.loc[mp, "total"] - 1) * 100
                pool_rows.append(dict(city=city, size=size, lam=lam, n=int(mp.sum()),
                                      alns_total=a.loc[mp, "total"].mean(), highs_total=p.loc[mp, "total"].mean(),
                                      highs_worse_pct_mean=gap.mean(), highs_worse_pct_min=gap.min(), highs_worse_pct_max=gap.max(),
                                      alns_better_n=int((a.loc[mp, "total"] < p.loc[mp, "total"]).sum()),
                                      p_wilcoxon=wil(a.loc[mp, "total"], p.loc[mp, "total"])))
            nopool = hi.reindex(a.index)["total"].isna() & (a.index.get_level_values("instance") < 8) & (lam == 8)
            if nopool.sum():
                pool_rows.append(dict(city=city, size=size, lam=lam, n=0, note=f"HiGHS found no solution in {int(nopool.sum())} of 8"))
    out = pd.DataFrame(main_rows)
    pool = pd.DataFrame(pool_rows)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    fmt = lambda d: d.assign(p_wilcoxon=d["p_wilcoxon"].map(lambda x: "" if pd.isna(x) else f"{x:.1e}")) if "p_wilcoxon" in d else d
    out["p_wilcoxon"] = out["p_wilcoxon"].astype(float)
    print(fmt(out).round(3).to_string(index=False))
    print()
    print(fmt(pool).round(3).to_string(index=False))
    out.to_csv(root / "city_summary.csv", index=False)
    pool.to_csv(root / "city_pool_summary.csv", index=False)


if __name__ == "__main__":
    main()
