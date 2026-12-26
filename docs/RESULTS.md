# Detailed results: CVRP on four city road networks with Ising machines, GNN-predicted penalties and classical solvers

Detailed tables behind the summary in the repository `README.md`. Every number is computed from the per-instance files and raw logs in `experiments/` (paths are given in each section). Machines are Fixstars Amplify AE and Toshiba SQBM+ (through the Amplify SDK, free plan); no quantum hardware was used.

Bootstrap confidence limits are redrawn each time a report script runs, so a limit printed by the script can differ from the one quoted here in the second decimal (up to about 0.05 pp); means, counts and conclusions do not change.

**Provenance tags.**

| Tag | Meaning |
|---|---|
| **[R-26]** | Recomputed on 2026-12-26 from the per-instance CSV or raw JSONL files in this repository. Means, counts and tests agree with the report scripts of this repository; bootstrap confidence limits agree to about 0.02 pp (different bootstrap draw), and the intervals quoted are those printed by the report scripts. |
| **[R-17]** | Recomputed from the raw JSONL logs on 2026-12-17 and not recomputed again afterwards. |
| **[Doc]** | Taken from the authors' earlier analysis reports, not recomputed in the final check. |

---
## 1. Executive summary

The result is **negative and verifiable**: under our protocol no Ising machine beats strong classical methods on CVRP, and the learned penalty weights do not beat one well-chosen fixed configuration.

1. **Plain CVRP, four cities, 10 s per solver, 64 instances per size [R-26].** Gap to best known, %: AE 0.01 / 0.45 / 4.57 / 13.08 for N = 20 / 30 / 50 / 70; SQBM+ with classical repair 2.83 / 1.97 / 6.38 / 9.06; OR-Tools 0.00 / 0.22 / 1.92 / 3.88; HGS 0.00 / 0.00 / 0.01 / 0.07. AE is better than SQBM+ up to N = 50 and worse at N = 70, but at N = 70 only 15 of 64 SQBM+ answers are feasible without repair.
2. **AE noise and equal-budget control [R-26].** No repeat gave identical results (0/64). Best of five 10 s AE runs reaches 0.13 % at N = 30 (OR-Tools 10 s: 0.22 %, paired difference -0.09 pp, 95 % CI [-0.21, +0.01], p = 0.19) but OR-Tools given the same total 50 s reaches 0.01 %; at N = 50 best of five is 3.16 % against 1.92 % (OR-Tools 10 s) and 0.74 % (OR-Tools 50 s).
3. **CVRPLIB, five instances [R-26].** OR-Tools and HGS optimal 5/5; AE 3/5 (mean gap 1.12 %); SQBM+ 2/5.
4. **Quality versus time limit, 1/2/5/10 s, 32 instances per size [R-26].** HGS is best at every limit. At 10 s OR-Tools is at least as good as both machines at every size; at short limits there are two exceptions with overlapping intervals (section 7.8).
5. **Route selection with a shared-street penalty (N = 70, lambda = 8, 32 instances) [R-17/Doc].** No machine beats ALNS on any instance (0 wins of 32 for every machine and pool). AE is the best machine; on the 18 instances where HiGHS (60 s, full pool) found a solution, AE is worse than HiGHS by 5.0 pp.
6. **Decomposition for N = 200 and 500, four instances per size [R-26].** Angular decomposition makes the problem fit the 16 000-bit free-tier limit. Final gap to monolithic HGS (60 s): HGS sub-solver 2.91 / 3.72 %, OR-Tools 3.85 / 4.77 %, AE 5.14 / 6.55 %, SQBM+ 6.34 / 7.10 % (N = 200 / 500). Budgets are not equal (140 / 340 s summed against 60 s).
7. **GNN penalty weights [R-26].** Trained on Almaty, tested in four cities at N = 10 / 15 / 20, 192 paired instances: gnn_ae minus static_best = +1.00 pp, 95 % CI [-0.71, +2.87], 92 better / 4 equal / 96 worse. No benefit. The Qubo mode itself is 12-39 % above OR-Tools at N <= 20, whereas AE Constraint mode is near-optimal at the same sizes.
8. **Network coverage [R-26].** Plain-CVRP solutions touch 4-27 % of the street length at N <= 70 (city medians) and 20-60 % at N = 200 / 500.


---

---

## 2. Claims register

Status: **S** safe, **C** safe with the stated caveat, **X** do not claim.

| ID | Claim | Key number | Source | Tag | Status |
|---|---|---|---|---|---|
| C1 | Neither AE nor SQBM+ beats HGS or OR-Tools (10 s) at any N in any city | gaps in 7.2 | `experiments/cities_cvrp/<city>/fixed_w0.5_c0.1/scaling_per_instance.csv`, `report_4cities_fixed_w0.5_c0.1.txt` | R-26 | S |
| C2 | AE is near-optimal for N <= 30 | 0.01 % (N = 20), 0.45 % (N = 30) | same | R-26 | S |
| C3 | AE beats SQBM+ for N <= 50, SQBM+ beats AE at N = 70 | N = 70: +4.02 pp [+3.12, +4.93], 9/0/55 | same | R-26 | C: at N = 70 SQBM+ is raw-feasible in 15/64 cases; the result is machine plus repair. SQBM+ weights were fixed after seeing results (section 5.2) |
| C4 | AE results are noisy and repeats help only at N = 30 | 0/64 identical; SD 0.47 / 1.42 pp | `repeat_summary_4cities.txt`, `ae_repeats_summary.csv` | R-26 | S |
| C5 | Equal total time does not rescue AE | N = 30: +0.12 pp [+0.05, +0.19] vs OR-Tools 50 s; N = 50: +2.42 [+2.09, +2.75] | `equal_time_4cities.txt` | R-26 | S. Best of R is chosen after seeing all R runs |
| C6 | CVRPLIB: classical 5/5, AE 3/5, SQBM+ 2/5 | AE mean 1.12 % | `experiments/cvrplib/cvrplib_per_instance.csv` | R-26 | C: five instances, illustration only |
| C7 | In route selection no machine beats ALNS | 0 of 32, both pools | `experiments/cities_2026-12-11/selectors/` | R-17 | C: "% above ALNS" includes the cost of the classical pool (start solution 44.5 % above ALNS) |
| C8 | In route selection AE is best, SQBM+ and SA are indistinguishable on the 400-route pool | AE-SQBM+ -27.7 pp (full), SQBM+-SA -0.9 [-3.0, +0.8] (400) | selector logs | R-17/Doc | S |
| C9 | Predicted penalty weights do not beat the best fixed configuration | +1.00 pp [-0.71, +2.87], 92/4/96 | `experiments/cities_gnn/*/validate.jsonl` | R-26 | S (negative) |
| C10 | The GNN critic replicates its in-city result in three new cities | per-city signs vary (-4.1 to +10.2 pp) | same | R-26 | S |
| C11 | Plain-CVRP solutions use a small share of the street network | per-city median 4.4-26.7 % (N <= 70, 10 s) | `route_coverage.csv` | R-26 | S |
| C12 | Machines are not competitive as sub-solvers in decomposition | final gap 5.1-7.1 % vs 2.9-4.8 % | `decomp_summary.csv` | R-26 | C: 4 instances per size; unequal budgets |
| X1 | Quantum advantage, or any advantage of Ising machines over HGS / OR-Tools / ALNS | | | | X |
| X2 | Results of earlier model versions that are not part of this repository | | | | X |

---

---

## 3. Problem formulation

### 3.1 Problem 1: capacitated vehicle routing (CVRP)

Given a depot 0, customers 1..N, demands q_i in {5, ..., 20}, vehicle capacity Q = 60, at most K = ceil(N/4) vehicles, and the matrix d(u, v) of shortest road distances in metres (directed graph, so d may be asymmetric). Find at most K routes, each starting and ending at the depot, such that every customer is served exactly once, the load of a route does not exceed Q, and the total length is minimal.

**Extra restriction of the Ising model.** The number of stops per vehicle is capped at T = min(N // K + 3, m), where m is the number of smallest demands that fit into Q. This follows from the positional encoding (section 5.1); in our instances T is 6-7 for N >= 20. Classical references are therefore also computed with a limit of T stops (`long_T`) so that the best the formulation could reach is known. The cost of the restriction measured with HGS is +0.01 % at N = 30 and +0.11 % at N = 70 (old Almaty set, [Doc]); on CVRPLIB A-n32-k5 (T = 9) the cut optimum is +0.255 % [R-26].

**Metric.** Gap to the best known length, in per cent. Best known is the shortest length found by three HGS runs: a long 15 s run, a long 15 s run with the T-stop limit, and a 10 s run matched to the machines; in the anytime data no solver has a negative gap, which confirms it is the minimum length. For N = 20 best known equals the exact optimum (Held-Karp over subsets plus set partition into at most K loops) on 64/64 instances [R-26, `exact_optima_N20.csv`]. Two feasibility numbers are always reported: **raw** (the machine's answer is feasible as returned) and **after repair**. In the GNN experiment an infeasible answer counts as a gap of 100 pp.

### 3.2 Problem 2: route selection with a shared-street penalty

Given a pool of routes j (columns) with length L_j and street-segment sets, choose at most K routes covering each customer exactly once and minimising

    length + lambda * sum over segments e of len_e * C(number of vehicles on e, 2)

The penalty models vehicles competing for the same streets. Experiments: N = 70, lambda = 8, instances 0-7 in each of four cities (32 in total). This is set partitioning with a quadratic objective, which is natural for QUBO.

### 3.3 Problem 3: predicting QUBO penalty weights

In the Qubo mode (we set the penalties) quality depends on four parameters: lambda_visit, lambda_slot, lambda_capacity and dist_scale. Question: can a GNN predict, from the graph and the instance, a configuration better than the single best fixed one, and does a GNN trained in Almaty transfer to other cities?

### 3.4 Research questions

1. Do Ising machines catch up with classical solvers on CVRP at equal solver time (10 s)?
2. How much of a machine's result is the machine and how much is classical repair?
3. Does the conclusion repeat in four cities?
4. Does learning penalty weights help?
5. Is there a useful role for the machine in a different formulation (route selection)?

---

---

## 4. Data

### 4.1 Road networks and instance generation

Four cities: Almaty centre, New York, London, Tokyo. Graph: OpenStreetMap car network within 4 km (road distance) of the centre, largest strongly connected component, directed. Depot: the vertex nearest to the centre. Customers: uniform sample of the other vertices. Demands uniform on 5..20. Distances: shortest paths on the road network in metres. Generator: `build_city.py`, graphs in `city_graph_data/` and `almaty_graph_data/`.

Street-network length used for coverage: Almaty 280.0 km, New York 344.9, London 520.7, Tokyo 777.4 (from `route_viewer/data/streets_<city>.json`, [R-26]).

### 4.2 Instance sets

| Set | Location | Content |
|---|---|---|
| Main (common generator) | `data/instances/<city>4km_gen` | 16 instances per N in {20, 30, 50, 70} per city, 64 per N over four cities. Reference HGS lengths in `reference_hgs.jsonl` |
| SQBM+ weight tuning | `data/instances/<city>4km_tune` | 4 instances at N = 50 per city, disjoint from test instances |
| Small, exact optimum (pilot) | `center4km_holdout` | 16 per N in {10, 15, 20}, Almaty |
| Small, for GNN | `<city>4km_holdout` | 16 per N in {10, 15, 20} per city (seed shifted by 200 from training instances) |
| Old Almaty set | `center4km_scaling` | 8 per N in {30, 50, 70}, seed 21261129. Replaced by the common generator; numbers are not interchangeable |
| CVRPLIB | `data/instances/cvrplib` | E-n13-k4, P-n16-k8, E-n22-k4, B-n31-k5, A-n32-k5 (distances by CVRPLIB convention, EUC_2D rounded) |
| Anytime and viewer | first 8 instances of each size from the main set | 32 per size over four cities; N = 200 and 500: one instance per city |

Instance-count caveat: anytime blocks use instances 0-7 of the 16; the main-table results use all 16.

---

---

## 5. Methods

### 5.1 QUBO / Ising model (`src/ising_model.py`)

Variable x[t, u, k] = 1 if vehicle k is at vertex u at route position t (u = 0 is the depot, which is included among the positions as in the Fixstars CVRP tutorial).

| Part | Form |
|---|---|
| Objective | depot to first vertex + sum over t of d[u, v] x[t, u, k] x[t+1, v, k] + last vertex to depot, normalised by the maximum distance |
| Each customer exactly once | `one_hot` |
| One vertex per (position, vehicle), depot included | `one_hot` |
| Capacity | `less_equal(load_k, Q)` |
| Positions per vehicle | T |

Key property: on any feasible assignment the objective equals the true route length. Sizes (bits):

| N | AE Constraint | SQBM+ (Qubo path) |
|---|---|---|
| 10 / 15 / 20 | 198 / 384 / 735 | 216 / 408 / 765 |
| 30 / 50 / 70 | 1488 / 3978 / 7668 | 1536 / 4056 / 7776 |
| 200 / 500 (direct) | 70 700 / 439 250 | not solved directly (free-tier limit 16 000) |

Free-tier limits of Fixstars: 10 s per AE job, 8k bits dense, 16k sparse. N = 70 is close to the dense ceiling.

### 5.2 Solvers

| Solver | Mode | Penalties |
|---|---|---|
| Fixstars Amplify AE | `Constraint` (main) | the engine builds penalties itself; our weights are ignored; returns feasible answers without repair |
| Fixstars Amplify AE | `Qubo` | our penalties (lambda_visit, lambda_slot, lambda_capacity, dist_scale); the SDK adds capacity slack bits |
| Toshiba SQBM+ (via Amplify) | `Qubo` | two weights, one-hot and capacity; the capacity penalty is rescaled (one average demand of excess) so that coefficients are of the order of the objective |
| D-Wave SA (`dwave-samplers`, local, 1 core) | `Qubo` | same weights as SQBM+; used in route selection |
| Local SQA (`src/solvers/sqa_fast.py`) | `Qubo` | early pilot (N = 10-20) baseline only |

Time: 10 s is the solver limit (pilot: 2 s). The real response of AE arrives later (median 15.7-31.8 s per request including queue and transfer).

**SQBM+ weights, disclosure.** Main variant: one fixed pair 0.5 / 0.1 for all cities, set in advance on Almaty instances. Sensitivity variant "tuned per city": Almaty 0.5/0.05, New York 0.25/0.05, London 0.5/0.1, Tokyo 0.5/0.05 (chosen on 4 tune instances at N = 50 per city; the top three pairs differed by 0.1-1.5 pp, within noise). **The decision to make the fixed weights the main variant was taken after the tuned variant turned out worse in New York** (8-9 of 16 feasible). Both variants are reported.

### 5.3 Repair (`src/repair.py`)

SQBM+ answers often violate constraints. A deterministic classical repair turns the selected routes into a feasible solution. Raw and repaired results are always reported separately. AE Constraint answers are feasible without repair.

### 5.4 GNN critic for penalty weights

- The old model `src/gnn/model.py` (`PenaltyGNN`, trained on local SQA) did not transfer to AE: lambda_visit hit the upper bound 15.0 and AE in Qubo mode had 0/16 feasible answers at N = 15 and 20 (night run of 2026-12-13).
- New model (`ae_gnn_retrain.py`): a critic that predicts, for a pair (instance graph, configuration), the probability of feasibility and the expected gap. Graph-convolution encoder with batch normalisation, fully connected head (input 128 + 4 configuration parameters). At inference the configuration with P(feasible) >= 0.85 and best expected gap is chosen.
- Labels: AE in Qubo mode on a common grid of 16 configurations x 42 instances (672 AE runs), N = 10-15 (Almaty) plus 8 New York instances at N = 20. Search ranges: lambda_visit 2-12, lambda_slot 0.2-4, lambda_capacity 0.05-3, dist_scale 5e-5 to 1e-3.
- Comparison configurations: `gnn_ae` (prediction), `static_best` (best fixed, `lhs_12`: 2.52 / 2.73 / 0.055 / 4.4e-4), `aggressive` (manual 2.0 / 0.5 / 0.15 / 2e-4), `balanced`, `new_best`.
- Training only in Almaty; testing in four cities at N = 10, 15, 20 with 16 instances each, one run per instance and configuration. Reference: OR-Tools 2 s; infeasible answer = 100 pp.

> **QUBO builder used by this study.** The penalty-weight study runs AE in `Qubo` mode on QUBOs built by `src/qubo_builder.py` (its parameters are the four weights above). The main CVRP comparison uses `src/ising_model.py`. An audit of 2026-12-03 found that the objective of `src/qubo_builder.py` did not equal the route length on feasible assignments (it accounted for only 18-23 % of the true length). Statements about the `Qubo` mode in 7.6 therefore apply to that builder; repeating the study on `src/ising_model.py` in `Qubo` mode is future work.

### 5.5 Route selection (`route_pool.py`, `run_selection.py`, `run_city_selectors.py`)

1. **Column pool.** Routes of 200 randomised Clarke-Wright solutions (each saving multiplied by U(0.7, 1.3), seed 2) plus singleton routes so that partial covers can always be completed. About 1600-1800 routes (full pool) or 400 routes after LP-based pruning (`pruned`; the classical start solution is always kept).
2. **QUBO.** Linear terms are route lengths L_j; quadratic terms are lambda * (shared segment length) for pairs of routes with disjoint customers; constraints (each customer once, at most K routes) enter with penalty alpha * median(L_j / number of customers). Alpha is chosen from {2, 8, 32} on tuning instances (N = 50, instances 16-19) by a criterion fixed in advance: (-number of raw-feasible answers, mean objective / best). Chosen: AE Almaty 2, New York 8, London 32, Tokyo 8; SQBM+ 32, 32, 8, 32; SA uses the SQBM+ alpha. For AE all alphas give 4/4 raw-feasible and differ by 0.3-2.3 % (noisy); for SQBM+ the signal is real (almost no raw-feasible answers at alpha <= 8).
3. **Selection repair.** Start from the classical start solution (best of the 200 Clarke-Wright solutions), force the machine's routes in one by one and re-cover displaced customers. The log field `customers_moved` is the number of customers **not** served by the machine's routes.
4. **References.** ALNS (own C++, `alns.cpp`, works on customers without the pool, 10 s, last seed per instance); HiGHS MILP on the full pool, 60 s.

### 5.6 Classical methods

| Method | Use |
|---|---|
| HGS (PyVRP 0.14.1, cloud CPU) | best-known reference: long run, long run with T-stop limit, 10 s run "as the machines"; also the sub-solver control in decomposition |
| OR-Tools | CVRP local-search solver, 10 s (50 s for the equal-budget control; 60 s monolithic in decomposition) |
| Exact DP | Held-Karp over subsets plus partition into <= K loops (`exact_optima.py`), N <= 20 |
| ALNS (C++) | route selection with a street penalty |
| HiGHS | MILP on the full route pool, 60 s |

HGS cannot be run on the authors' machine (the PyVRP wheel needs a newer macOS), so all HGS numbers come from cloud CPU runs (`hgs_<T>ms.jsonl`). Hardware differs between machines (cloud GPU) and classical solvers (cloud CPU); comparison is at equal solver time limit, not equal hardware.

### 5.7 Decomposition for N = 200 and 500 (`run_decomp.py`)

(1) **Partition.** Customers are sorted by polar angle around the depot; the circle is cut at the largest empty angle into P = round(N / 30) pieces (N = 200: 7 pieces of 28-29; N = 500: 17 pieces of 29-30). Each piece is a plain CVRP with the depot (submatrix of road distances) solved as **one job** with the same model, weights, repair and candidate rule as the main experiment (10 s per job, up to 1 998 bits). If no feasible candidate exists, OR-Tools 2 s solves the piece (a "fallback"). (2) **Refinement.** P steps; at each step a random route and the nearest routes (by road distance between medoids) up to about 30 customers are re-solved as a subproblem; the result is accepted only if shorter and the number of vehicles does not exceed K. Control: the same pipeline with HGS or OR-Tools as sub-solver (CPU, 10 s per subproblem). "Seconds" are the **sum** of sub-problem limits (N = 200: 70 s after partition, 140 s after refinement; N = 500: 170 s and 340 s).

### 5.8 Statistical protocol

The instance is the unit of replication (one number per instance and method). Confidence intervals: 95 % percentile bootstrap over instances (project scripts use seed 20261217). Paired comparisons: Wilcoxon signed-rank with Holm correction; exception: the GNN transfer script uses a sign test (the Wilcoxon p-values are given alongside in 7.6). Ties are counted with tolerance 1e-9 because gaps carry numerical noise of order 1e-14 (earlier strict-equality counts were corrected on 2026-12-17). "Best of R runs" is selected after seeing all R runs and is reported as what repeats could buy, not as an equal-time comparison.

---

---

## 6. Run registry

All cloud jobs used the Fixstars free tier (AE 10 s per job). Keys are kept outside the repository (`../secret_keys/fixstartsamplify`) and must not be committed.

| Block | Dates | Script | What was run | Jobs | Data and logs |
|---|---|---|---|---|---|
| Ising model and pilot | 2026-12-03..05 | `pilot_ising.py`, `exact_optima.py` | N = 10 / 15 / 20 Almaty, 16 instances, 2 s: AE, SQBM+, OR-Tools, local SQA | n/a | `experiments/ising_pilot/`, `experiments/summary/small_vs_optimum.csv` |
| Main four-city CVRP | 2026-12-11..16 | `run_cities_cvrp.py` | N = 20 / 30 / 50 / 70, 16 instances x 4 cities, AE Constraint and SQBM+ 10 s; HGS (3 runs) and OR-Tools in the cloud | 4 sizes x 64 instances x 2 machines = 512 for the main variant | `experiments/cities_cvrp/<city>/fixed_w0.5_c0.1/` (`scaling_per_instance.csv`, `scaling_10000ms.jsonl`); tuned variant under the tuned-weights folder; `exact_optima_N20.csv`, `ortools_50s.jsonl`, `tuning.jsonl`, `selected_weights.json` |
| AE repeats and equal budget | 2026-12-15 | `run_cities_cvrp.py repeat`, `ortools-long`, `equal-time` | N = 30, 50: 64 instances x 5 AE runs; OR-Tools 50 s | 64 x 2 sizes x 4 added runs | `repeats/`, `ae_repeats_summary.csv`, `ae_repeats_per_run.csv`, `equal_time_4cities.txt`, `repeat_summary_4cities.txt` |
| CVRPLIB | 2026-12-15 | `run_cvrplib.py` | 5 instances, all solvers 10 s | n/a | `experiments/cvrplib/` |
| Route selection | 2026-12-11..17 | `run_city_selectors.py` | N = 70, instances 0-7 per city, AE / SQBM+ / SA, full and 400-route pool; ALNS, HiGHS | 32 instances x 3 machines x 2 pools (plus tuning) | `experiments/cities_2026-12-11/selectors/<city>/` (`tuning.jsonl`, `full.jsonl`, `pruned.jsonl`, `selected_alpha.json`) |
| AE GNN retrain | 2026-12-13..14 | `ae_gnn_retrain.py`, `overnight_ae_gnn.py` | probe 54 jobs; labels 672; validation 96; repeats 576 | 1 398 | `experiments/ae_retrain/`, `experiments/overnight_ae_gnn*/` |
| GNN transfer | 2026-12-14..17 | `run_city_gnn.py` | 3 configs x 3 sizes x 16 instances x 4 cities; Almaty `gnn_ae`, `static_best` copied from 12-14, `aggressive` new (48 jobs); two failed jobs re-run on 12-17 | 576 rows (192 per config) | `experiments/cities_gnn/<city>/validate.jsonl` |
| Anytime N = 30 / 50 / 70 | 2026-12-24 | `run_anytime.py` | 1 / 2 / 5 s independent runs (10 s from the main run), 8 instances x 4 cities | 576 | `experiments/cities_cvrp/<city>/anytime/`, `anytime_per_instance.csv`, `anytime_summary.csv` |
| Anytime N = 20 | 2026-12-26 | `run_anytime.py` | same protocol at N = 20 | 192 | same |
| Decomposition | 2026-12-25..26 | `run_decomp.py` | N = 200, 500, one instance per city; AE and SQBM+ in the cloud (10 s jobs, max 1 998 bits, no errors); HGS and OR-Tools controls on CPU | 384 cloud + 384 CPU | `experiments/cities_cvrp/<city>/decomp/<solver>_N<N>.jsonl`, `decomp_summary.csv` |
| Route viewer | 2026-12-24..26 | `route_viewer/` | MapLibre pages on the real street graph; classical routes re-computed in the cloud | n/a | `route_viewer/data/`, `route_coverage.csv`, `selection_route_coverage.csv`, `viewer_rerun_vs_logged.csv` |

[Doc] Job counts of the pilot and of selection tuning are not recorded in this file; they are in the logs.

---

---

## 7. Results

### 7.1 Pilot on small instances with exact optimum (Almaty, N = 10 / 15 / 20) [R-26 for the table; run of 2026-12-03..05]

16 instances per N, solver limit 2 s, SQBM+ weights untuned (1.0 / 0.5). Source: `experiments/summary/small_vs_optimum.csv`.

| Method | Mean gap to the optimum, % (N = 10 / 15 / 20) | At the optimum (of 16) |
|---|---|---|
| Amplify AE (Constraint) | 0.00 / 0.00 / 0.11 | 16 / 16 / 12 |
| OR-Tools | 0.00 / 0.00 / 0.10 | 16 / 16 / 14 |
| SQBM+ | 1.09 / 1.49 / 1.51 | 11 / 7 / 1 |
| Local SQA, best of 5 | 4.24 / 15.39 / 17.05 | 1 / 0 / 0 |

At small N AE is equivalent to classical solvers. Untuned SQBM+ is worse. The "at the optimum" column is [Doc].

### 7.2 Main experiment: plain CVRP in four cities [R-26]

64 instances per N (16 x 4 cities), 10 s per solver, one run per instance and solver, gap to best known (%), mean with 95 % bootstrap CI. SQBM+ uses the fixed weights 0.5 / 0.1. Sources: four `fixed_w0.5_c0.1/scaling_per_instance.csv` files; confidence intervals and tests from `report_4cities_fixed_w0.5_c0.1.txt`.

| N | AE | SQBM+ (after repair) | OR-Tools 10 s | HGS 10 s |
|---|---|---|---|---|
| 20 | 0.01 [0.00, 0.03] | 2.83 [1.87, 4.03] | 0.00 | 0.00 |
| 30 | 0.45 [0.31, 0.61] | 1.97 [1.57, 2.40] | 0.22 [0.11, 0.34] | 0.00 |
| 50 | 4.57 [4.21, 4.97] | 6.38 [5.91, 6.85] | 1.92 [1.60, 2.24] | 0.01 [0.00, 0.01] |
| 70 | 13.08 [12.29, 13.89] | 9.06 [8.50, 9.61] | 3.88 [3.48, 4.30] | 0.07 [0.03, 0.11] |

**Feasibility.** AE (Constraint mode), OR-Tools and HGS: 64/64 feasible at every N. SQBM+ raw-feasible (no repair): 11 / 27 / 50 / 15 of 64 at N = 20 / 30 / 50 / 70; feasible after repair 61 / 64 / 64 / 64 (three Tokyo N = 20 instances have no feasible answer and are excluded from the SQBM+ mean at N = 20). By city, SQBM+ raw-feasible out of 16 at N = 20 / 30 / 50 / 70: Almaty 4 / 11 / 11 / 2; London 2 / 6 / 14 / 5; New York 3 / 3 / 12 / 5; Tokyo 2 / 7 / 13 / 3 [R-17].

**Paired differences** (percentage points, first minus second; negative means the first is better; counts are better / equal / worse; pairs where both are feasible; Holm over 12 tests):

| N | AE - OR-Tools | SQBM+ - OR-Tools | AE - SQBM+ |
|---|---|---|---|
| 20 | +0.01 [+0.00, +0.03], 0/59/5 (Holm p = 0.043 from the script's normal approximation; exact sign test 0.0625: borderline, practically a tie) | +2.83 [+1.85, +4.04], 0/14/47 | -2.81 [-4.02, -1.83], 47/14/0 |
| 30 | +0.23 [+0.07, +0.40], 9/16/39 | +1.75 [+1.36, +2.18], 1/1/62 | -1.52 [-1.93, -1.14], 56/2/6 |
| 50 | +2.66 [+2.20, +3.11], 3/0/61 | +4.47 [+4.02, +4.93], 0/0/64 | -1.81 [-2.29, -1.34], 53/0/11 |
| 70 | +9.20 [+8.40, +10.02], 0/0/64 | +5.18 [+4.54, +5.83], 0/0/64 | **+4.02 [+3.12, +4.93], 9/0/55** |

All pairs are significant after Holm correction except AE - OR-Tools at N = 20.

**By city** (mean gap %, AE / SQBM+ / OR-Tools / HGS):

| City | N = 20 | N = 30 | N = 50 | N = 70 |
|---|---|---|---|---|
| Almaty | 0.00 / 1.96 / 0.00 / 0.00 | 0.40 / 1.25 / 0.23 / 0.00 | 3.60 / 4.93 / 0.88 / 0.01 | 11.52 / 8.27 / 3.34 / 0.14 |
| London | 0.04 / 3.06 / 0.00 / 0.00 | 0.53 / 1.69 / 0.21 / 0.00 | 4.36 / 6.79 / 2.12 / 0.01 | 11.83 / 8.92 / 3.32 / 0.09 |
| New York | 0.02 / 3.55 / 0.00 / 0.00 | 0.57 / 2.35 / 0.22 / 0.00 | 5.92 / 7.04 / 2.28 / 0.01 | 16.42 / 10.35 / 4.33 / 0.00 |
| Tokyo | 0.00 / 2.71 / 0.00 / 0.00 | 0.29 / 2.58 / 0.20 / 0.00 | 4.41 / 6.77 / 2.38 / 0.00 | 12.53 / 8.68 / 4.50 / 0.04 |

The order HGS < OR-Tools < AE < SQBM+ holds in every city for N <= 50; at N = 70 SQBM+ is better than AE in all four cities.

**Hits of the best known.** At N = 20 the best known is the exact optimum (64/64). Number of instances at the best known (gap below tolerance): AE 59 / 18 / 0 / 0 at N = 20 / 30 / 50 / 70; OR-Tools 64 / 41 / 3 / 0; HGS 64 / 64 / 60 / 47; SQBM+ 14 (of 61 feasible) / 1 / 0 / 0.

**SQBM+ weights tuned per city (sensitivity)** [Doc]: gap 3.75 / 2.64 / 6.51 / 10.82 %, feasible after repair 52 / 57 / 56 / 57 of 64, raw-feasible 6 / 14 / 30 / 7. The paired AE - SQBM+ difference at N = 70 becomes +1.88 [+0.14, +3.45]. Reason: New York with weights 0.25 / 0.05 (8-9 of 16 feasible). The qualitative conclusions do not depend on the variant; the sizes of the differences do.

**Reading.** AE beats SQBM+ at N <= 50 and loses at N = 70. At N = 70 SQBM+ answers are raw-feasible in only 15 of 64 cases, so its advantage is a result of classical repair and not of the machine. Both lose to OR-Tools at every N.

### 7.3 AE repeats and equal-budget control, N = 30 and 50 [R-26]

64 instances x 5 AE runs (run 0 is the main run); identical results in all five runs: 0 of 64 instances; 320/320 runs feasible at each N. Within-instance SD of a run's gap: 0.47 pp (N = 30) and 1.42 pp (N = 50); SD of instance means 0.49 and 1.15 pp. Sources: `repeat_summary_4cities.txt`, `equal_time_4cities.txt`.

| | N = 30 | N = 50 |
|---|---|---|
| AE, runs 0-4 | 0.45 / 0.45 / 0.46 / 0.60 / 0.52 | 4.57 / 4.67 / 4.88 / 4.70 / 4.85 |
| AE, mean over runs | 0.50 [0.38, 0.62] | 4.73 [4.46, 5.01] |
| AE, best of 5 | 0.13 [0.06, 0.21] | 3.16 [2.87, 3.44] |
| OR-Tools 10 s | 0.22 [0.12, 0.34] | 1.92 [1.61, 2.25] |
| OR-Tools 50 s | 0.01 [0.00, 0.03] | 0.74 [0.56, 0.92] |

Paired differences (pp, instance = unit; Holm over 6 tests in `equal_time_4cities.txt`): AE best of 5 minus OR-Tools 50 s (equal total time): +0.12 [+0.05, +0.19] (5/35/24) and +2.42 [+2.09, +2.75] (1/0/63). AE one run minus OR-Tools 10 s: +0.27 [+0.17, +0.39] and +2.81 [+2.45, +3.18]. AE best of 5 minus OR-Tools 10 s (several times the solver time of OR-Tools): -0.09 [-0.21, +0.01] (19/31/14, p = 0.189) and +1.24 [+0.82, +1.64]. OR-Tools 50 s minus 10 s: -0.21 [-0.33, -0.11] and -1.19 [-1.48, -0.90]. The best of R runs is chosen after seeing all R results.

### 7.4 CVRPLIB, five instances with known optimum [R-26]

10 s; AE Constraint; SQBM+ weights 0.5 / 0.1. Source: `experiments/cvrplib/cvrplib_per_instance.csv`. Gap to the known optimum, %.

| Instance | N | T | AE | SQBM+ | OR-Tools | HGS 15 s with T stops |
|---|---|---|---|---|---|---|
| E-n13-k4 | 12 | 4 | 0.00 | 11.74 | 0.00 | 0.00 |
| P-n16-k8 | 15 | 4 | 0.00 | no feasible answer | 0.00 | 0.00 |
| E-n22-k4 | 21 | 8 | 0.00 | 0.00 | 0.00 | 0.00 |
| B-n31-k5 | 30 | 9 | 1.64 | 0.00 | 0.00 | 0.00 |
| A-n32-k5 | 31 | 9 | 3.95 | 1.15 | 0.00 | 0.26 |

AE optimal on 3/5 (mean 1.12 %, max 3.95 %); SQBM+ optimal on 2/5 (feasible 4/5, mean over feasible 3.22 %); OR-Tools and HGS 5/5 (HGS with the T limit loses 0.26 % on A-n32-k5). SQBM+ raw-feasible only on 3/5. Five instances are an illustration, not statistics.

### 7.5 Route selection with a shared-street penalty (N = 70, lambda = 8, 8 instances per city) [R-17/Doc]

Measure: percentage above ALNS (ALNS works without the pool and is the best reference; a negative value would be a win for the machine). **Wins over ALNS: 0 for every machine in every city.** Numbers were recomputed from `selectors/*.jsonl` on 2026-12-17, after the three missing jobs were re-run. The file `selectors_summary.csv` may predate those re-runs; `python3 run_city_selectors.py report` refreshes it, and the JSONL logs are the authority.

Full pool (about 1600-1800 routes), mean gap above ALNS, %:

| City | AE | SQBM+ | SA | HiGHS 60 s (n) |
|---|---|---|---|---|
| Almaty | 39.0 | 62.8 | 83.3 | 31.3 (8) |
| New York | 22.9 | 56.2 | 65.5 | 16.8 (4) |
| London | 27.6 | 50.1 | 60.3 | 11.6 (2) |
| Tokyo | 19.7 | 50.7 | 61.4 | 25.2 (4) |
| All 32 | 27.3 [24.0, 30.8] | 55.0 [50.4, 59.6] | 67.6 [62.0, 73.2] | 24.5 [19.6, 29.5] (18) |

Pool of 400 routes:

| City | AE | SQBM+ | SA |
|---|---|---|---|
| Almaty | 32.1 | 50.9 | 54.3 |
| New York | 20.7 | 34.7 | 36.9 |
| London | 27.0 | 37.5 | 36.8 |
| Tokyo | 21.2 | 32.5 | 31.2 |
| All | 25.3 [22.0, 28.6] | 38.9 [33.8, 44.2] | 39.8 [35.0, 44.9] |

Paired differences (pp, 32 instances, Holm): full pool: AE - SQBM+ -27.7 [-31.1, -24.0] (32/0/0); AE - SA -40.3 [-43.9, -36.7] (32/0/0); SQBM+ - SA -12.7 [-15.7, -9.8] (30/0/2). Pool 400: AE - SQBM+ -13.6 [-17.6, -9.8] (30/2/0); AE - SA -14.5 [-18.6, -10.7] (30/2/0); **SQBM+ - SA -0.9 [-3.0, +0.8] (4/24/4), p = 0.67: no difference.** HiGHS finds a solution on the full pool for only 8 / 4 / 2 / 4 of 8 instances (Almaty / New York / London / Tokyo); the valid comparison uses the 18 common instances: AE is worse than HiGHS by +5.0 pp [+0.7, +8.9] (AE better in 3, worse in 15).

Interpretation notes:
- The pool is built from classical solutions (randomised Clarke-Wright), ALNS does not use it. "% above ALNS" therefore includes the cost of the pool: the best start solution in the pool is on average 44.5 % above ALNS (Almaty 64.5, New York 38.9, London 38.7, Tokyo 35.7).
- On the full pool SQBM+ (+10.5 pp) and SA (+23.2 pp) are on average **worse** than the classical start solution (worse in 25/32 and 32/32 instances). Only AE is better than the start solution (-17.2 pp, 32/32). On the 400-route pool all three are better than the start solution (AE -19.2, SQBM+ -5.6, SA -4.7).
- Raw-feasible best answer: AE 32/32 (full pool), 31/32 (400; London instance 3 needed repair); SQBM+ 4/32 and 3/32; SA 0/32 and 0/32. For SQBM+ and SA on average 38-59 of 70 customers are served by the start solution and re-cover, not by the machine's routes.
- Pruning helps SQBM+ and SA strongly (55.0 to 38.9 and 67.6 to 39.8), AE weakly (27.3 to 25.3).
- Here AE is the best machine. This is the reverse of plain CVRP at N = 70: AE gets the problem as a model with hard constraints, SQBM+ and SA with penalties.

### 7.6 GNN for penalty weights, AE Qubo mode

**Retraining on AE answers (Almaty, N = 10-20, 2026-12-14) [Doc].** 672 AE labelling runs found one fixed configuration (`static_best`). Four repeats per pair on 48 holdout instances (576 jobs): `static_best` is better than `balanced` by about 11 pp at N = 15-20 and better than `aggressive` by about 5 pp; at N = 10 all configurations are indistinguishable. `gnn_ae` equals `static_best` where it is feasible: +0.78 [-0.35, +1.93] (n = 46; two N = 15 instances, 14 and 15, fail deterministically, 8 of 8 runs infeasible, with dist_scale at the upper range limit 1e-3). Within-instance SD of one run is 4.8-9.1 pp, so differences below roughly twice that on a single run are noise. The best configuration has lambda_capacity at the lower limit of the grid (0.055; range 0.05-3): feasibility comes mostly from repair, not from the capacity penalty.

**Transfer to four cities [R-26]** from `experiments/cities_gnn/<city>/validate.jsonl` (144 rows per city; two logged error rows, in New York and London, are replaced by successful re-runs). Gap to OR-Tools 2 s, %, mean over jobs with a feasible repaired answer (feasible / jobs):

| City | N | gnn_ae | static_best | aggressive |
|---|---|---|---|---|
| Almaty | 10 | 15.7 (16/16) | 15.1 (16/16) | 14.7 (16/16) |
| Almaty | 15 | 15.3 (14/16) | 15.7 (16/16) | 16.7 (16/16) |
| Almaty | 20 | 33.1 (16/16) | 28.7 (16/16) | 34.8 (16/16) |
| New York | 10 | 21.5 (16/16) | 25.7 (16/16) | 24.2 (16/16) |
| New York | 15 | 19.2 (16/16) | 16.6 (16/16) | 26.1 (16/16) |
| New York | 20 | 32.7 (15/16) | 36.8 (15/16) | 38.5 (15/16) |
| London | 10 | 14.7 (16/16) | 15.6 (16/16) | 14.0 (16/16) |
| London | 15 | 12.4 (16/16) | 14.3 (16/16) | 16.9 (16/16) |
| London | 20 | 31.2 (16/16) | 26.5 (16/16) | 32.5 (16/16) |
| Tokyo | 10 | 20.0 (16/16) | 17.9 (16/16) | 15.8 (16/16) |
| Tokyo | 15 | 17.2 (16/16) | 18.4 (16/16) | 19.7 (16/16) |
| Tokyo | 20 | 32.4 (16/16) | 32.9 (16/16) | 36.7 (16/16) |

New York N = 20 "15/16 for all three configurations" is an artefact of the reference: instance 2 has no OR-Tools reference (OR-Tools found nothing in 2 s), so the script treats all three configurations as infeasible on it. Excluding it changes the pooled differences by at most 0.07 pp.

Pooled over the four cities, mean gap with infeasible counted as 100 pp: N = 10: gnn_ae 18.0, static_best 18.6, aggressive 17.2; N = 15: 18.6 / 16.3 / 19.8; N = 20: 33.4 / 32.2 / 36.6.

Paired differences (pp; infeasible = 100; first minus second; bootstrap seed 20261217; sign test as in the project script, Wilcoxon given for comparison; Holm over 12 tests):

| N | Pair | n | Mean [95 % CI] | better/equal/worse | p sign (Holm) | p Wilcoxon (Holm) |
|---|---|---|---|---|---|---|
| 10 | gnn_ae - static_best | 64 | -0.58 [-2.91, +1.61] | 31/3/30 | 1.000 (1.000) | 0.815 (1.000) |
| 10 | gnn_ae - aggressive | 64 | +0.82 [-1.10, +2.72] | 29/1/34 | 0.615 (1.000) | 0.334 (1.000) |
| 10 | static_best - aggressive | 64 | +1.40 [-0.77, +3.66] | 31/0/33 | 0.901 (1.000) | 0.487 (1.000) |
| 15 | gnn_ae - static_best | 64 | +2.38 [-1.28, +7.04] | 33/0/31 | 0.901 (1.000) | 0.779 (1.000) |
| 15 | gnn_ae - aggressive | 64 | -1.20 [-5.22, +3.85] | 40/0/24 | 0.060 (0.539) | 0.005 (0.043) |
| 15 | static_best - aggressive | 64 | -3.58 [-5.60, -1.61] | 45/0/19 | 0.002 (0.016) | 0.001 (0.011) |
| 20 | gnn_ae - static_best | 64 | +1.20 [-1.19, +3.54] | 28/1/35 | 0.450 (1.000) | 0.273 (1.000) |
| 20 | gnn_ae - aggressive | 64 | -3.18 [-5.58, -0.81] | 39/1/24 | 0.077 (0.556) | 0.013 (0.091) |
| 20 | static_best - aggressive | 64 | -4.37 [-6.42, -2.32] | 47/1/16 | 0.000 (0.001) | 0.000 (0.002) |
| all | gnn_ae - static_best | 192 | **+1.00 [-0.71, +2.87]** | 92/4/96 | 0.827 (1.000) | 0.674 (1.000) |
| all | gnn_ae - aggressive | 192 | -1.19 [-2.96, +0.79] | 108/2/82 | 0.069 (0.556) | 0.009 (0.073) |
| all | static_best - aggressive | 192 | -2.19 [-3.41, -0.94] | 123/1/68 | 0.000 (0.001) | 0.000 (0.002) |

Bootstrap limits are redrawn at every run of `run_city_gnn.py report` and move in the second decimal (by up to about 0.05 pp); the values above are from the run of 2026-12-26.

The Wilcoxon test makes gnn_ae - aggressive at N = 15 borderline (Holm 0.043) and pooled Holm 0.073; the sign test does not. The conclusion on gnn_ae - static_best does not depend on the test.

Per-city mean difference gnn_ae - static_best (pp, better/worse instances) [Doc, 2026-12-16, computed before the three missing jobs were re-run; refresh with `run_city_gnn.py report`]: Almaty +0.6 / +10.2 / +4.4 (N = 10 / 15 / 20); New York -4.1 / +2.0 / -3.8; London -0.9 / -2.0 / +4.7; Tokyo +2.1 / -1.2 / -0.5. The sign varies without a pattern; the Almaty N = 15 value is caused by the deterministic failures noted above.

**Reading.** The GNN trained in Almaty transfers without loss and without gain: it does not beat the best single fixed configuration, in the training city or in the three new ones. Moreover, the Qubo mode gives gaps of 12-39 % (cell means above) at N = 10-20 (reference OR-Tools 2 s), whereas AE Constraint mode gives 0.00 / 0.00 / 0.11 % at the same sizes in the pilot (different instance set, both references near the optimum). The GNN tunes a mode that is inferior to the mode with no manual weights, on the earlier QUBO builder (5.4); whether the gap is due to the mode or to that builder is not separated here. Negative result; the GNN cannot be the central contribution. The old SQA-trained GNN is not transferable to AE (0/16 feasible at N = 15 and 20).

### 7.7 Additional blocks [Doc]

- **Recombination of route pools for plain CVRP** (exact set partitioning over the routes found by the machines): the AE + SQBM+ pool gives 0.10 / 0.71 / 2.57 % at N = 30 / 50 / 70 against 0.06 / 0.24 / 0.32 % for randomised Clarke-Wright; the machines add nothing beyond a classical pool.
- **GPU QUBO assembly** is not a contribution (assembly time below 0.2 % of the cloud cycle; speed-up 1.05-1.32x at N = 70).
- **Old Almaty set** (8 instances, 10 s): AE 0.28 / 4.61 / 11.21 %, SQBM+ 2.31 / 4.92 / 6.29 %, OR-Tools 0.52 / 1.34 / 3.48 %, HGS 0.00 / 0.04 / 0.00 % at N = 30 / 50 / 70. Same qualitative conclusions; not interchangeable with 7.2.

### 7.8 Quality versus time limit ("anytime"), 1 / 2 / 5 / 10 s [R-26]

32 instances per size (instances 0-7 in four cities). **Each limit is an independent run**: the cloud solvers do not return a trajectory, so the curve consists of four points, not one annealing path. HGS and OR-Tools are limited by wall-clock time, so repeats differ slightly. Source: `anytime_summary.csv`, `anytime_per_instance.csv`. Mean gap to best known, %:

| N | Method | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|---|
| 20 | AE | 0.45 | 0.12 | 0.07 | 0.03 |
| 20 | SQBM+ (feasible: 30 / 29 / 29 / 31 of 32) | 1.71 | 1.93 | 1.79 | 4.23 |
| 20 | OR-Tools (31 / 32 / 32 / 32 instances) | 0.34 | 0.40 | 0.00 | 0.00 |
| 30 | AE | 1.36 | 1.00 | 0.60 | 0.50 |
| 30 | SQBM+ | 4.15 | 2.63 | 2.19 | 1.84 |
| 30 | OR-Tools | 1.52 | 0.80 | 0.37 | 0.17 |
| 30 | HGS | 0.00 | 0.00 | 0.00 | 0.00 |
| 50 | AE | 11.64 | 9.28 | 5.60 | 4.32 |
| 50 | SQBM+ | 13.76 | 8.59 | 7.61 | 6.76 |
| 50 | OR-Tools | 5.34 | 4.20 | 2.68 | 1.67 |
| 50 | HGS | 0.05 | 0.02 | 0.00 | 0.00 |
| 70 | AE | 41.34 | 26.91 | 16.02 | 13.12 |
| 70 | SQBM+ (feasible: 14 / 30 / 32 / 32 of 32) | 34.76 | 38.80 | 10.02 | 8.86 |
| 70 | OR-Tools | 6.17 | 5.59 | 5.00 | 3.77 |
| 70 | HGS | 0.49 | 0.22 | 0.16 | 0.05 |

Notes. (1) HGS rows are not part of the N = 20 block. (2) SQBM+ means use different subsets at different limits when not all 32 are feasible; at N = 70 on the 13 instances feasible at all limits the means are 34.85 / 34.07 / 9.36 / 9.70. (3) At N = 20, the OR-Tools mean at 2 s (0.40) is driven by one New York instance (index 5, gap 11.9 %); on the 31 instances common to all limits it is 0.03. (4) At N = 30 and 1 s, AE (1.36 [1.02, 1.71]) is not worse than OR-Tools (1.52 [0.86, 2.40]); intervals overlap. (5) At 10 s OR-Tools is at least as good as AE at every N (N = 20: 0.00 against 0.03), and HGS is best at every N and limit.

### 7.9 Interactive route viewer and street-network coverage [R-26]

`route_viewer/` holds two MapLibre pages on the real road graph (`cd route_viewer && python3 -m http.server 8000`): `index.html` (route selection, N = 70, instance 0, lambda = 8, four methods) and `cvrp.html` (plain CVRP: method x time-limit matrix with gaps, two maps side by side, coverage, conditional animation). For AE and SQBM+ the best logged solution is shown (10 s from the main run; 1 / 2 / 5 s from the anytime run); OR-Tools and HGS routes are re-computed in the cloud (`classic_routes.py`). Two large scenes per city (N = 200, 500) show monolithic HGS and OR-Tools (60 s) and four decomposition methods. The front end is in English.

**Coverage** = unique street length covered by the solution divided by network length (a segment is a pair of neighbouring graph nodes). Median coverage per city of the solutions stored in the scenes, % (N = 200 / 500 include the decomposition solutions; recomputed from `route_coverage.csv`):

| City | N = 20 | 30 | 50 | 70 | 200 | 500 |
|---|---|---|---|---|---|---|
| Almaty | 13.2 | 16.1 | 22.2 | 27.4 | 44.7 | 59.7 |
| New York | 10.0 | 12.5 | 17.4 | 21.2 | 35.1 | 47.3 |
| London | 7.0 | 9.1 | 12.6 | 16.0 | 26.7 | 39.9 |
| Tokyo | 4.4 | 6.1 | 9.1 | 11.5 | 20.3 | 31.5 |

At 10 s only, over four methods and 32 instances, the median coverage rises from 8.6 % (N = 20) to 17.6-19.5 % (N = 70; HGS 17.6, AE 19.5). In the route-selection scenes (N = 70, instance 0) the four methods cover 12.2-31.5 % of the network (Almaty: AE 26.3, SA 25.1, SQBM+ 23.6, ALNS 31.5). For the text: at N <= 70 the routes touch a small part of the network, so the "shared streets" of the route-selection problem are a property of a small fragment, not of the whole city. The re-computed OR-Tools routes are on average 0.4-0.5 % longer than in the logs (maximum +6.85 %); re-computed HGS matches the logs on average (-0.04 to 0.00 %); table `viewer_rerun_vs_logged.csv` [Doc]. Only instances 0-7 per size (one instance for large scenes) are shown.

### 7.10 Decomposition for N = 200 and 500 [R-26]

Direct QUBO needs 70 700 and 439 250 bits against the 16 000-bit free-tier limit, so AE and SQBM+ cannot solve these scenes directly. The decomposition (5.7) is **a different method**, not the missing runs; compare it as a method. One instance per city (four instances per N, no confidence intervals). Gap is relative to the best of two monolithic runs (HGS and OR-Tools, 60 s), which is HGS in all eight scenes. Source: `decomp_summary.csv`. Mean over four scenes, %; min-max over scenes taken from the authors' earlier analysis report [Doc]:

| N | Sub-solver | After partition | After refinement (min-max over scenes) | Refinement steps accepted | Fallbacks |
|---|---|---|---|---|---|
| 200 | HGS (CPU control) | 4.12 | 2.91 (2.6-3.4) | 16 of 28 | 0 |
| 200 | OR-Tools (CPU control) | 5.64 | 3.85 (3.3-4.2) | 22 of 28 | 0 |
| 200 | Fixstars Amplify AE | 6.99 | 5.14 (4.6-5.9) | 18 of 28 | 0 |
| 200 | Toshiba SQBM+ | 8.38 | 6.34 (5.2-7.5) | 18 of 28 | 1 |
| 500 | HGS (CPU control) | 5.00 | 3.72 (2.7-4.4) | 47 of 68 | 0 |
| 500 | OR-Tools (CPU control) | 6.38 | 4.77 (4.2-5.2) | 40 of 68 | 0 |
| 500 | Fixstars Amplify AE | 8.03 | 6.55 (5.9-7.6) | 35 of 68 | 0 |
| 500 | Toshiba SQBM+ | 8.58 | 7.10 (6.0-8.6) | 41 of 68 | 1 |

Monolithic OR-Tools (60 s) is +6.79 % (N = 200) and +6.88 % (N = 500) above monolithic HGS (60 s). Final decomposed result shorter than monolithic OR-Tools: AE 4 of 4 (N = 200) and 3 of 4 (N = 500); SQBM+ 3 of 4 and 1 of 4; HGS and OR-Tools sub-solvers 4 of 4 at both sizes [R-26]. Conclusions: (1) no decomposition variant reaches monolithic HGS (gap 2.6-8.6 %); (2) the sub-solver ranking on pieces of about 30 customers (HGS, OR-Tools, AE, SQBM+) is the one seen on N = 30 problems in 7.8; (3) the advantage over monolithic OR-Tools comes from decomposition and the larger summed budget, not from the machine. **Budgets are not equal**: 140 / 340 s of summed solver time against 60 s (pieces are independent and could run in parallel; they were solved sequentially). Cloud runs of 2026-12-25/26 on the free tier: 384 jobs of 10 s (64 solver-minutes), all sub-problems within the limit (largest 1 998 bits), no errors; two SQBM+ pieces (London N = 200 piece 6; Almaty N = 500 piece 14) had no feasible candidate and were solved by the OR-Tools fallback (2 s). Machines sometimes leave vehicles without routes; empty routes are dropped. One run per piece, no repeats.

---

---

## 8. Limitations and honest caveats

1. **No real quantum hardware.** No claim of quantum advantage. Wording: "Ising machines", "quantum-inspired".
2. **Free-tier limits.** 10 s per AE job, 8k / 16k bits; N = 70 is close to the ceiling; no conclusions on larger N except through decomposition.
3. **Time.** 10 s is the solver limit, not the time to answer (AE median 15.7-31.8 s). Hardware differs (cloud GPU for machines, cloud CPU for classical solvers). Comparison is at equal solver time limit.
4. **SQBM+ weights were fixed after seeing results** (5.2). Both variants are reported.
5. **One run per (instance, solver)** in the main experiment; AE repeats only at N = 30 and 50.
6. **Synthetic instances**: uniform demands, depot near the centre, N <= 70, four cities. Not a real-logistics benchmark. Instances of N = 200 and 500 are one per city.
7. **T-stop limit** of the model (6-7): +0.01 % (N = 30) and +0.11 % (N = 70) for HGS, but it cuts the optimum on CVRPLIB A-n32-k5.
8. **Route selection**: classical pool, ALNS works without the pool; "% above ALNS" includes the pool's cost; SQBM+ and SA answers are shaped mainly by the start solution and the repair.
9. **GNN**: trained only in Almaty at N <= 15 and tested at N <= 20, one run per configuration; AE run-to-run noise 4.8-9 pp per instance. QUBO mode is much worse than Constraint mode at these sizes. The study uses the earlier QUBO builder (5.4).
10. **Re-run jobs.** Three jobs that were incomplete (New York N = 15 instance 14 `gnn_ae`: timeout; London N = 10 instance 6 `aggressive`: HTTP 400; route selection Tokyo SQBM+ pool 400) were re-run on 2026-12-17. Error rows remain in the logs and are replaced by successful ones.
11. **Viewer**: instances 0-7 per size (large scenes: one per city); each time limit is an independent run; OR-Tools and HGS routes are re-computed (lengths differ from logs); animation is conditional (simultaneous start, equal speed), not measured movement; SQBM+ solutions that did not become feasible after repair are shown as "no solution".
12. **Decomposition** is a separate method with unequal budget; quality is determined by the sub-solver on about 30 customers and the construction (angular sector plus local refinement); one scene per city and size, one run, no confidence intervals.
13. **Anytime**: 8 of the 16 instances per size; independent runs per limit; SQBM+ means over different feasible subsets.

---
