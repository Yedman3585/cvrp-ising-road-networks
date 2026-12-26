# Quantum-inspired annealers versus classical heuristics for capacitated vehicle routing on real road networks: a controlled benchmark

Code, instances and raw run logs for a controlled comparison of two cloud Ising machines (Fixstars Amplify AE and Toshiba SQBM+, accessed through the Amplify SDK) with classical vehicle-routing solvers (HGS via PyVRP, OR-Tools, ALNS, HiGHS) on capacitated vehicle routing problems (CVRP) built from OpenStreetMap road networks of four cities: Almaty (centre), New York, London and Tokyo. A graph neural network that predicts QUBO penalty weights is evaluated as well.

> **Status.** Research code accompanying a manuscript in preparation (Mussabayev, Bykov, Lavrov and Yermekova; see [Citation](#10-citation-and-contact)). All results were obtained on classical hardware: no quantum processor (QPU) was used. AE is GPU-based annealing in the cloud, SQBM+ is a quantum-inspired simulated-bifurcation machine. We therefore write "Ising machines" or "quantum-inspired" and make no claim of quantum advantage.

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Problem formulation](#2-problem-formulation)
3. [Data](#3-data)
4. [Methods](#4-methods)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [Reproducing the results](#7-reproducing-the-results)
8. [Repository layout](#8-repository-layout)
9. [Licences, data sources and third-party terms](#9-licences-data-sources-and-third-party-terms)
10. [Citation and contact](#10-citation-and-contact)

---

## 1. Summary of findings

The outcome is negative and the protocol is designed so that it can be checked: **under our protocol, no Ising machine matches strong classical solvers on CVRP on these networks, and learned penalty weights do not beat one well-chosen fixed configuration.**

Three controls shape every comparison in this repository.

1. **Machine versus repair.** SQBM+ answers frequently violate the constraints. A deterministic classical repair turns them into feasible solutions. We always report the share that is feasible *as returned* (raw) and the share feasible *after repair*, and we do not credit the machine with what the repair did.
2. **Equal total time.** An annealer is given several independent runs only when the classical solver is given the same total time.
3. **The simplest strong baseline.** A learned component is compared with the best single fixed configuration, not only with a hand-made one.

Main results (gap to the best known length, mean over instances, 10 s solver limit; details and confidence intervals in [Section 5](#5-results)):

| N customers | AE | SQBM+ (after repair) | OR-Tools | HGS |
|---|---|---|---|---|
| 20 | 0.01 % | 2.83 % | 0.00 % | 0.00 % |
| 30 | 0.45 % | 1.97 % | 0.22 % | 0.00 % |
| 50 | 4.57 % | 6.38 % | 1.92 % | 0.01 % |
| 70 | 13.08 % | 9.06 % | 3.88 % | 0.07 % |

* AE is close to optimal for N ≤ 30 and degrades quickly towards the free-tier size limit; SQBM+ with repair is better than AE only at N = 70, where only 15 of its 64 answers are feasible without repair.
* AE results are noisy (no two of five repeats identical on any of 64 instances). Even the best of five AE runs does not reach OR-Tools given the same total time.
* On five CVRPLIB instances with known optima, OR-Tools and HGS are optimal 5/5, AE 3/5, SQBM+ 2/5.
* A decomposition into sub-problems of about 30 customers makes N = 200 and 500 fit the free-tier size limit, but with the machines as sub-solvers the result stays worse than with HGS or OR-Tools as sub-solvers.
* In a route-selection problem with a shared-street penalty, no machine beats a classical ALNS reference on any of 32 instances.
* A GNN trained in Almaty to predict penalty weights does not beat the best fixed weights in four cities.

---

## 2. Problem formulation

### 2.1 CVRP

Given a depot 0, customers 1…N with demands q_i ∈ {5,…,20}, vehicle capacity Q = 60, at most K = ⌈N/4⌉ vehicles, and the matrix d(u,v) of shortest road distances in metres (directed road graph, so d may be asymmetric): find at most K routes, each starting and ending at the depot, such that every customer is served exactly once, the load of each route does not exceed Q, and the total route length is minimal.

**Extra restriction of the Ising model.** The positional encoding (Section 4.1) limits the number of stops per vehicle to T = min(⌊N/K⌋ + 3, m), where m is the number of smallest demands that fit into Q; for N ≥ 20 in our instances T is 6 or 7. To know what the formulation could reach at best, the classical references are also computed with the same T-stop limit (`long_T`). Measured with HGS, the restriction costs +0.01 % (N = 30) and +0.11 % (N = 70) on an earlier Almaty set, and +0.26 % on CVRPLIB A-n32-k5 (where T = 9 cuts the optimum).

**Metric.** Gap to the best known length, in per cent. *Best known* is the shortest length found by three HGS runs: a long 15 s run, a long 15 s run with the T-stop limit, and a 10 s run matched to the machines. For N = 20 the best known equals the exact optimum (Held-Karp dynamic programming over subsets plus partition into at most K loops) on 64 of 64 instances. In the anytime data no solver has a negative gap, which confirms the best known is the minimum over the HGS runs.

### 2.2 Route selection with a shared-street penalty (secondary problem)

Given a pool of candidate routes j with length L_j and the street segments they use, choose at most K routes covering each customer exactly once that minimise

    total length + λ · Σ_e len_e · C(number of vehicles on street segment e, 2)

The quadratic term models vehicles competing for the same streets. This is a set-partitioning problem with a quadratic objective, which maps naturally to a QUBO. Experiments use N = 70, λ = 8 and 8 instances per city (32 in total).

### 2.3 Predicting QUBO penalty weights (secondary problem)

When the penalties of a QUBO are set by the user (AE in `Qubo` mode), solution quality depends on four parameters: `lambda_visit`, `lambda_slot`, `lambda_capacity` and `dist_scale`. Question: can a GNN predict, from the instance, a configuration better than the single best fixed one, and does a model trained in Almaty transfer to other cities?

### 2.4 Research questions

1. Do Ising machines catch up with classical solvers on CVRP at equal solver time (10 s)?
2. How much of a machine's result is the machine and how much is classical repair?
3. Does the conclusion repeat in four cities?
4. Does learning penalty weights help?
5. Is there a useful role for the machine in a different formulation (route selection)?

---

## 3. Data

### 3.1 Road networks and instances

* **Cities:** Almaty centre, New York, London, Tokyo.
* **Graph:** OpenStreetMap car network within 4 km (road distance) of the city centre, largest strongly connected component, directed (`city_graph_data/*.graphml`, `almaty_graph_data/almaty_center_4km.graphml`; built by `build_city.py`).
* **Depot:** the vertex nearest to the centre. **Customers:** a uniform sample of the other vertices. **Demands:** uniform on 5…20. **Distances:** shortest paths on the road network, in metres.
* Street-network length (used for coverage): Almaty 280.0 km, New York 344.9 km, London 520.7 km, Tokyo 777.4 km.

### 3.2 Instance sets (`data/instances/`)

| Set | Folder | Content |
|---|---|---|
| Main | `<city>4km_gen` | 16 instances per N ∈ {20, 30, 50, 70} per city (64 per N over four cities). Reference HGS lengths in `reference_hgs.jsonl` |
| SQBM+ weight tuning | `<city>4km_tune` | 4 instances at N = 50 per city, disjoint from the test instances |
| Small instances | `center4km_holdout`, `<city>4km_holdout` | 16 per N ∈ {10, 15, 20}; Almaty set has exact optima |
| Large | `<city>4km_large` | N = 200 and 500, one instance per city |
| Earlier Almaty set | `center4km_scaling` | 8 per N ∈ {30, 50, 70}; replaced by the common generator, numbers are not interchangeable with the main set |
| CVRPLIB | `data/instances/cvrplib` | E-n13-k4, P-n16-k8, E-n22-k4, B-n31-k5, A-n32-k5 |

The "anytime" and viewer blocks use the first 8 of the 16 instances per size; the main table uses all 16.

---

## 4. Methods

### 4.1 QUBO / Ising model of CVRP (`src/ising_model.py`)

Binary variable x[t,u,k] = 1 if vehicle k is at vertex u at route position t (u = 0 is the depot, which is included among the positions as in the Fixstars CVRP tutorial).

| Part | Form |
|---|---|
| Objective | depot → first vertex + Σ_t d[u,v]·x[t,u,k]·x[t+1,v,k] + last vertex → depot, divided by the largest distance |
| Each customer exactly once | `one_hot` |
| One vertex per (position, vehicle), depot included | `one_hot` |
| Capacity | `less_equal(load_k, Q)` |
| Positions per vehicle | T (Section 2.1) |

On every constraint-satisfying assignment the objective equals the true route length. Model size in bits:

| N | AE `Constraint` | SQBM+ (`Qubo` path) |
|---|---|---|
| 10 / 15 / 20 | 198 / 384 / 735 | 216 / 408 / 765 |
| 30 / 50 / 70 | 1 488 / 3 978 / 7 668 | 1 536 / 4 056 / 7 776 |
| 200 / 500 (direct) | 70 700 / 439 250 | not solved directly |

The free plan of the cloud service allows 8 000 bits for dense and 16 000 bits for sparse models and 10 s per AE job; N = 70 is close to the dense ceiling. See `docs/ISING_FORMULATION.md` for the formulation notes.

### 4.2 Solvers

| Solver | Mode | Penalties |
|---|---|---|
| Fixstars Amplify AE | `Constraint` (main) | the engine builds the penalties itself; answers are feasible without repair |
| Fixstars Amplify AE | `Qubo` | our penalties (`lambda_visit`, `lambda_slot`, `lambda_capacity`, `dist_scale`) |
| Toshiba SQBM+ (via Amplify) | `Qubo` | two weights, one-hot and capacity; the capacity penalty is rescaled so that coefficients are of the order of the objective |
| D-Wave simulated annealing (`dwave-samplers`, local, 1 core) | `Qubo` | same weights as SQBM+; used in route selection |
| Local SQA (`src/solvers/sqa_fast.py`) | `Qubo` | early pilot baseline only |

The 10 s is the solver limit, not the time to an answer: the real response of AE arrives later (median 15.7–31.8 s per request including queue and transfer). Machines run on cloud GPUs and classical solvers on cloud CPUs, so the comparison is at equal solver time limit, not equal hardware.

**Disclosure on SQBM+ weights.** The main variant uses one fixed pair of weights (0.5 / 0.1) for all cities, set in advance on Almaty instances. A sensitivity variant tunes the pair per city on four tuning instances at N = 50 (Almaty 0.5/0.05, New York 0.25/0.05, London 0.5/0.1, Tokyo 0.5/0.05). The decision to make the fixed pair the main variant was taken **after** the per-city variant turned out worse in New York (8–9 of 16 feasible). Both variants are reported.

### 4.3 Repair (`src/repair.py`)

SQBM+ answers often violate the constraints. A deterministic classical repair turns the selected routes into a feasible solution. Raw and repaired results are always reported separately; AE `Constraint` answers are feasible without repair.

### 4.4 Classical methods

| Method | Use |
|---|---|
| HGS (PyVRP 0.14.1) | best-known reference: long run, long run with the T-stop limit, 10 s run "as the machines"; sub-solver control in decomposition |
| OR-Tools routing solver | 10 s; 50 s for the equal-budget control; 60 s monolithic in decomposition |
| Exact dynamic programming | Held-Karp over subsets plus partition into ≤ K loops (`exact_optima.py`), N ≤ 20 |
| ALNS (own C++, `alns.cpp`) | route selection with a street penalty |
| HiGHS | MILP on the full route pool, 60 s |

PyVRP's wheel needs a recent macOS, so the HGS runs were done on cloud CPUs (`hgs_<T>ms.jsonl`).

### 4.5 Route selection (`route_pool.py`, `run_selection.py`, `run_city_selectors.py`)

1. **Column pool.** Routes of 200 randomised Clarke-Wright solutions (each saving multiplied by U(0.7, 1.3)) plus singleton routes, about 1 600–1 800 routes (full pool), or about 400 routes after LP-based pruning.
2. **QUBO.** Linear terms are the route lengths; quadratic terms are λ times the shared street length for pairs of routes with disjoint customers; constraints enter with a penalty α chosen from {2, 8, 32} on tuning instances by a criterion fixed in advance.
3. **Repair.** Start from the classical start solution, force the machine's routes in one by one and re-cover displaced customers.
4. **References.** ALNS (works on customers without the pool) and HiGHS on the full pool.

### 4.6 GNN critic for penalty weights (`ae_gnn_retrain.py`, `run_city_gnn.py`)

A critic predicts, for a pair (instance graph, configuration), the probability of feasibility and the expected gap; at inference it selects the configuration with P(feasible) ≥ 0.85 and the best expected gap. Labels come from AE in `Qubo` mode on a grid of 16 configurations × 42 instances (672 runs), N = 10–15 in Almaty plus 8 New York instances at N = 20. Comparison configurations: `gnn_ae` (prediction), `static_best` (best fixed configuration of the grid), `aggressive` (manual). Training uses Almaty only; testing uses four cities at N = 10, 15, 20 with 16 instances each, reference OR-Tools 2 s, and an infeasible answer counts as a gap of 100 percentage points.

> **Which QUBO builder this study uses.** The main CVRP comparison (Sections 4.1–4.4) uses `src/ising_model.py`. The penalty-weight study works with AE in `Qubo` mode on QUBOs produced by the earlier builder `src/qubo_builder.py`, whose penalty parameters are the four weights above. An audit of 2026-12-03 found that the objective of that builder did not equal the route length on feasible assignments (it accounted for only 18–23 % of the true length). Conclusions about the `Qubo` mode in Section 5.6 therefore apply to that builder. Repeating the study on the corrected model is future work.

### 4.7 Decomposition for N = 200 and 500 (`run_decomp.py`)

1. **Partition.** Customers are sorted by polar angle around the depot and the circle is cut at the largest empty angle into P = round(N/30) pieces. Each piece is a plain CVRP with the depot, solved as one job with the same model, weights and repair as the main experiment (10 s, at most 1 998 bits). If no feasible candidate exists, OR-Tools (2 s) solves the piece.
2. **Refinement.** P steps; at each step a random route and its nearest routes (about 30 customers) are re-solved and the result is accepted only if it is shorter and the number of vehicles does not exceed K.
3. **Control.** The same pipeline with HGS or OR-Tools as the sub-solver. "Seconds" are the sum of sub-problem limits (N = 200: 70 s after partition, 140 s after refinement; N = 500: 170 s and 340 s).

### 4.8 Statistical protocol

The instance is the unit of replication (one number per instance and method). Confidence intervals are 95 % percentile bootstrap intervals over instances (10 000 draws, seed 20261217). Paired comparisons use the Wilcoxon signed-rank test with Holm correction (the GNN script uses a sign test; Wilcoxon p-values are given alongside in the logs). Ties are counted with a tolerance of 1e-9. "Best of R runs" is chosen after seeing all R runs and is reported as what repeats could buy, not as an equal-time comparison.

---

## 5. Results

All numbers below are recomputed from the per-instance files in `experiments/`. Figures are in `docs/figures/`. Detailed tables with confidence intervals, run registry and provenance of every number: [`docs/RESULTS.md`](docs/RESULTS.md).

### 5.1 Pilot with exact optimum (Almaty, N = 10 / 15 / 20, 2 s)

| Method | Mean gap to the optimum, % |
|---|---|
| AE (`Constraint`) | 0.00 / 0.00 / 0.11 |
| OR-Tools | 0.00 / 0.00 / 0.10 |
| SQBM+ (untuned) | 1.09 / 1.49 / 1.51 |
| Local SQA, best of 5 | 4.24 / 15.39 / 17.05 |

At small N AE is equivalent to the classical solvers.

### 5.2 Main experiment: plain CVRP in four cities

64 instances per N (16 × 4 cities), 10 s per solver, one run per instance and solver. Gap to the best known, mean with 95 % bootstrap CI. SQBM+ uses the fixed weights 0.5 / 0.1.

| N | AE | SQBM+ (after repair) | OR-Tools 10 s | HGS 10 s |
|---|---|---|---|---|
| 20 | 0.01 [0.00, 0.03] | 2.83 [1.87, 4.03] | 0.00 | 0.00 |
| 30 | 0.45 [0.31, 0.61] | 1.97 [1.57, 2.40] | 0.22 [0.11, 0.34] | 0.00 |
| 50 | 4.57 [4.21, 4.97] | 6.38 [5.91, 6.85] | 1.92 [1.60, 2.24] | 0.01 [0.00, 0.01] |
| 70 | 13.08 [12.29, 13.89] | 9.06 [8.50, 9.61] | 3.88 [3.48, 4.30] | 0.07 [0.03, 0.11] |

![Gap to best known versus N](docs/figures/fig1_gap_vs_N.png)

**Feasibility.** AE (`Constraint`), OR-Tools and HGS: 64/64 feasible at every N. SQBM+ feasible as returned: 11 / 27 / 50 / 15 of 64 at N = 20 / 30 / 50 / 70; feasible after repair 61 / 64 / 64 / 64 (three Tokyo instances at N = 20 have no feasible answer and are left out of the SQBM+ mean).

**Paired differences** (percentage points, first minus second, negative means the first is better; Holm correction over 12 tests):

| N | AE − OR-Tools | SQBM+ − OR-Tools | AE − SQBM+ |
|---|---|---|---|
| 20 | +0.01 [0.00, +0.03] (borderline, practically a tie) | +2.83 [+1.85, +4.04] | −2.81 [−4.02, −1.83] |
| 30 | +0.23 [+0.07, +0.40] | +1.75 [+1.36, +2.18] | −1.52 [−1.93, −1.14] |
| 50 | +2.66 [+2.20, +3.11] | +4.47 [+4.02, +4.93] | −1.81 [−2.29, −1.34] |
| 70 | +9.20 [+8.40, +10.02] | +5.18 [+4.54, +5.83] | **+4.02 [+3.12, +4.93]** |

By city the order HGS < OR-Tools < AE < SQBM+ holds for N ≤ 50 in all four cities; at N = 70 SQBM+ is better than AE in all four. At N = 70 SQBM+ is feasible without repair in only 15 of 64 cases, so its advantage over AE is the result of the machine **plus** classical repair; both lose to OR-Tools at every N. The per-city table is in `experiments/cities_cvrp/report_4cities_fixed_w0.5_c0.1.txt`. With SQBM+ weights tuned per city the conclusions are the same but the sizes differ (N = 70 AE − SQBM+ becomes +1.88 pp).

### 5.3 AE repeats and equal-budget control (N = 30 and 50)

64 instances × 5 AE runs. No instance gave identical results in all five runs (0 of 64); all 320 runs are feasible at each N. Within-instance standard deviation of the gap: 0.47 pp (N = 30) and 1.42 pp (N = 50).

| | N = 30 | N = 50 |
|---|---|---|
| AE, mean over 5 runs | 0.50 [0.38, 0.62] | 4.73 [4.46, 5.01] |
| AE, best of 5 | 0.13 [0.06, 0.21] | 3.16 [2.87, 3.44] |
| OR-Tools 10 s | 0.22 [0.12, 0.34] | 1.92 [1.61, 2.25] |
| OR-Tools 50 s | 0.01 [0.00, 0.03] | 0.74 [0.56, 0.92] |

Best of five AE runs is, at N = 30, not distinguishable from OR-Tools 10 s (−0.09 pp, 95 % CI [−0.21, +0.01]) but uses five times the solver time; against OR-Tools given the same total 50 s it is worse (+0.12 pp [+0.05, +0.19] at N = 30; +2.42 pp [+2.09, +2.75] at N = 50).

![Equal total budget](docs/figures/fig3_equal_budget.png)

### 5.4 CVRPLIB (five instances with known optimum)

Gap to the known optimum, %, 10 s:

| Instance | N | AE | SQBM+ | OR-Tools | HGS (15 s, T stops) |
|---|---|---|---|---|---|
| E-n13-k4 | 12 | 0.00 | 11.74 | 0.00 | 0.00 |
| P-n16-k8 | 15 | 0.00 | no feasible answer | 0.00 | 0.00 |
| E-n22-k4 | 21 | 0.00 | 0.00 | 0.00 | 0.00 |
| B-n31-k5 | 30 | 1.64 | 0.00 | 0.00 | 0.00 |
| A-n32-k5 | 31 | 3.95 | 1.15 | 0.00 | 0.26 |

AE is optimal on 3/5 (mean gap 1.12 %), SQBM+ on 2/5, OR-Tools and HGS on 5/5 (HGS with the T limit loses 0.26 % on A-n32-k5). Five instances are an illustration, not statistics.

### 5.5 Quality versus time limit (1, 2, 5, 10 s)

32 instances per size (instances 0–7 in four cities). Each limit is an independent run: the cloud solvers do not return a trajectory, so a curve consists of four points. HGS is best at every limit. At 10 s OR-Tools is at least as good as both machines at every size. At short limits there are two exceptions with overlapping intervals (for example at N = 30 and 1 s, AE 1.36 % [1.02, 1.71] against OR-Tools 1.52 % [0.86, 2.40]), and the OR-Tools mean at N = 20 and 2 s (0.40 %) is driven by one New York instance (11.9 %; 0.03 % over the other 31). Data: `experiments/cities_cvrp/anytime_summary.csv`, `anytime_per_instance.csv`.

![Quality versus time limit](docs/figures/fig2_anytime.png)

### 5.6 Penalty weights predicted by a GNN

Trained in Almaty, tested in four cities at N = 10 / 15 / 20, 192 paired instances (see the note on the QUBO builder in Section 4.6). `gnn_ae` minus `static_best`: +1.00 pp, 95 % CI [−0.71, +2.87], 92 better / 4 equal / 96 worse. No benefit; per-city signs vary (−4.1 to +10.2 pp), in line with run-to-run noise of AE (4.8–9 pp per instance). The earlier PenaltyGNN trained on local SQA did not transfer to AE (0 of 16 feasible at N = 15 and 20).

![GNN against fixed weights](docs/figures/fig6_gnn_forest.png)

### 5.7 Route selection with a shared-street penalty

N = 70, λ = 8, 32 instances. Measure: per cent above the ALNS reference (ALNS does not use the route pool; a negative value would be a win for the machine). **No machine beats ALNS on any instance, with either pool (0 of 32).** AE is the best machine: it is better than SQBM+ by 27.7 pp on the full pool; SQBM+ and SA are indistinguishable on the 400-route pool (−0.9 pp [−3.0, +0.8]). On the 18 instances where HiGHS (60 s, full pool) found a solution, AE is worse than HiGHS by 5.0 pp. The classical start solution is itself 44.5 % above ALNS, so the "% above ALNS" of every machine includes the cost of the pool.

![Route selection](docs/figures/fig4_route_selection.png)

### 5.8 Decomposition, N = 200 and 500

One instance per city and size (4 per size), final gap to monolithic HGS (60 s), %:

| Sub-solver | N = 200 | N = 500 |
|---|---|---|
| HGS | 2.91 | 3.72 |
| OR-Tools | 3.85 | 4.77 |
| AE | 5.14 | 6.55 |
| SQBM+ | 6.34 | 7.10 |

The budgets are not equal (140 s / 340 s summed over sub-problems against 60 s), so this is an illustration of what the machines can do inside a decomposition, not an equal-time comparison. Monolithic OR-Tools (60 s) is 6.79 % and 6.88 % above monolithic HGS.

![Decomposition](docs/figures/fig5_decomposition.png)

### 5.9 Network coverage

Plain-CVRP solutions touch 4–27 % of the street length of the 4 km network at N ≤ 70 (city medians) and 20–60 % at N = 200 / 500. Data: `experiments/cities_cvrp/route_coverage.csv`. An interactive map of the routes (`route_viewer/`, Section 7.4) shows the solutions on the real street graph.

---

## 6. Limitations

1. **No quantum hardware.** No claim of quantum advantage.
2. **Free-plan limits.** 10 s per AE job and 8k / 16k bits; N = 70 is close to the ceiling; no conclusions for larger N except through decomposition.
3. **Time and hardware.** 10 s is the solver limit, not the time to an answer. Machines run on cloud GPUs and classical solvers on cloud CPUs; the comparison is at equal solver time limit.
4. **SQBM+ weights** were fixed after seeing results (Section 4.2); both variants are reported.
5. **One run per (instance, solver)** in the main experiment; AE repeats only at N = 30 and 50.
6. **Synthetic instances.** Uniform demands, depot near the centre, N ≤ 70, four cities (N = 200 and 500: one instance per city). This is a study of CVRP on 4 km city road networks, not a benchmark of real logistics data. CVRPLIB has five instances only.
7. **T-stop limit** of the model: small for HGS on our instances, but it cuts the optimum on CVRPLIB A-n32-k5.
8. **Route selection.** "% above ALNS" includes the cost of the classical pool; SQBM+ and SA answers are shaped mainly by the start solution and the repair.
9. **GNN.** Trained in Almaty at N ≤ 15 and tested at N ≤ 20, one run per configuration; built on the earlier QUBO builder (Section 4.6).
10. **Decomposition** is a separate method with unequal budgets, one scene per city and size, one run, no confidence intervals.
11. **Anytime.** 8 of the 16 instances per size, independent runs per limit; SQBM+ means are over different feasible subsets.
12. **Re-run jobs.** Three jobs that were incomplete (a timeout, an HTTP 400 and a 400-route pool job) were re-run on 2026-12-17; error rows remain in the logs and are replaced by successful ones.

---

## 7. Reproducing the results

### 7.1 Environment

The local environment of the authors is Python 3.12 on macOS (Python 3.9 or newer should work); HGS references were computed in a separate cloud environment (`TODO(author): state its Python and PyVRP versions`). Install `requirements.txt`; the exact versions used are recorded in `requirements-lock.txt` (`TODO(author): add the output of pip freeze from the environment that produced the results`). Tested components: PyVRP 0.14.x (HGS), `amplify` 1.6.x, OR-Tools ≥ 9.10, `dwave-samplers`, PyTorch and PyTorch Geometric (GNN part). Run all commands from the repository root.

### 7.2 Re-analysis from the logs (no cloud account needed)

The `report` and `summary` commands read the logs in `experiments/` and write tables; they send nothing to any solver.

```bash
python3 run_cities_cvrp.py report --weights 0.5 0.1      # main table, four cities
python3 run_cities_cvrp.py repeat-summary                # AE repeats
python3 run_cities_cvrp.py equal-time --seconds 50       # equal total time (reads the logged OR-Tools 50 s runs)
python3 run_cvrplib.py summary                           # CVRPLIB
python3 run_anytime.py summary                           # quality versus time limit
python3 run_decomp.py summary                            # decomposition
python3 run_city_selectors.py report                     # route selection
python3 run_city_gnn.py report                           # GNN transfer
python3 plot_anytime.py                                  # anytime figure (needs matplotlib)
```

Anchors for checking the numbers in Section 5: `experiments/cities_cvrp/<city>/fixed_w0.5_c0.1/scaling_per_instance.csv` and `scaling_10000ms.jsonl`; `experiments/cities_2026-12-11/selectors/`; `experiments/cities_gnn/`; `experiments/cvrplib/`; `experiments/ae_retrain/`. The best-known lengths are in `data/instances/<city>4km_gen/reference_hgs.jsonl`.

### 7.3 Re-running the experiments

Cloud runs need Fixstars Amplify tokens (AE and SQBM+). The scripts read them from a file **outside** the repository, `../secret_keys/fixstartsamplify` (override with `--keys PATH`); one token per line, `AE/…` and `SQBM+2/…`. Keys are never printed or committed. The free plan limits (10 s per job, 8k / 16k bits) apply, and a full re-run of all blocks takes many hours of cloud time.

```bash
# instances
python3 run_cities_cvrp.py gen --city almaty newyork london tokyo
# plain CVRP in four cities
python3 run_cities_cvrp.py tune
python3 run_cities_cvrp.py solve
python3 run_cities_cvrp.py report --weights 0.5 0.1
python3 run_cities_cvrp.py repeat --reps 4 ; python3 run_cities_cvrp.py repeat-summary
python3 run_cities_cvrp.py ortools-long --seconds 50 ; python3 run_cities_cvrp.py equal-time --seconds 50
python3 exact_optima.py --sizes 10 15 20
# CVRPLIB
python3 run_cvrplib.py gen ; python3 run_cvrplib.py hgs ; python3 run_cvrplib.py solve ; python3 run_cvrplib.py summary
# route selection
python3 run_city_selectors.py tune ; python3 run_city_selectors.py select
python3 run_city_selectors.py test --solvers sqbm ; python3 run_city_selectors.py test --solvers sa
python3 run_city_selectors.py report
# GNN for penalty weights
python3 ae_gnn_retrain.py probe ; python3 ae_gnn_retrain.py label ; python3 ae_gnn_retrain.py train ; python3 ae_gnn_retrain.py validate
python3 run_city_gnn.py run ; python3 run_city_gnn.py report
# anytime
python3 run_anytime.py run --go ; python3 run_anytime.py hgs ; python3 run_anytime.py summary ; python3 plot_anytime.py
# decomposition
python3 run_decomp.py check ; python3 run_decomp.py plan ; python3 run_decomp.py run --solvers hgs ortools
python3 run_decomp.py run --go --phase partition ; python3 run_decomp.py run --go --phase refine ; python3 run_decomp.py summary
```

HGS requires a PyVRP build that runs on your platform (it did not on the authors' Mac, so HGS references were computed in the cloud).

### 7.4 Route viewer

An interactive map of the solutions of each method on the real street graph (and of the route-selection results), built with MapLibre:

```bash
python3 route_viewer/classic_routes.py rerun ; python3 route_viewer/classic_routes.py large
python3 route_viewer/build_cvrp.py ; python3 route_viewer/selection_coverage.py
cd route_viewer && python3 -m http.server 8000      # then open http://localhost:8000
```

See `route_viewer/README.md`. The map tiles need an internet connection.

### 7.5 Tests

```bash
python3 -m unittest discover -s tests
```

(`TODO(author): confirm that the tests pass in a clean environment.`)

---

## 8. Repository layout

| Path | Content |
|---|---|
| `src/ising_model.py`, `src/repair.py` | the CVRP Ising model (main) and the repair |
| `src/qubo_builder.py`, `src/gnn/`, `src/solvers/` | earlier QUBO builder (used by the penalty-weight study), earlier penalty GNN, local SA/SQA solvers |
| `src/gpu_pipeline.py`, `src/triton_qubo.py` | GPU assembly of QUBO matrices (documented as not a contribution) |
| `run_cities_cvrp.py` | main four-city experiment, repeats, equal-time control |
| `run_cvrplib.py`, `exact_optima.py`, `reference_hgs.py` | CVRPLIB, exact optima for N ≤ 20, HGS references |
| `run_anytime.py`, `plot_anytime.py` | quality versus time limit |
| `run_decomp.py` | decomposition for N = 200 / 500 |
| `route_pool.py`, `run_selection.py`, `run_city_selectors.py`, `alns.cpp` | route selection with a street penalty |
| `ae_gnn_retrain.py`, `run_city_gnn.py`, `overnight_ae_gnn.py` | GNN critic for penalty weights |
| `pilot_ising.py`, `run_cloud_tests.py` | pilot on small instances; reading of the cloud tokens |
| `build_city.py` | road-network download and instance generation |
| `run_classics.py`, `night_run.py`, `polish_probe.py`, `run_multi_order.py`, … | additional studies (route-pool recombination, local-descent controls, classical solvers for route selection) |
| `route_viewer/` | interactive map and its data builders |
| `data/instances/` | instances and HGS references |
| `city_graph_data/`, `almaty_graph_data/` | OSM road graphs (GraphML) |
| `experiments/` | raw per-run logs (`*.jsonl`) and summary tables (`*.csv`, `*.txt`) for every block |
| `docs/` | formulation notes and figures |
| `tests/` | unit tests of the model, repair and solvers |

Raw logs are the authority: every table in this README can be rebuilt from `experiments/`.

---

## 9. Licences, data sources and third-party terms

* **Code:** MIT licence (`LICENSE`).
* **Road networks and everything derived from them** (graphs, instances, distance matrices, street geometries, building footprints in the viewer): © OpenStreetMap contributors, Open Database Licence (ODbL). See `DATA_NOTICE.md` for attribution and share-alike notes.
* **CVRPLIB instances** (`data/instances/cvrplib`) are public benchmark instances; please cite the original sources (Augerat et al., Christofides and Eilon, and CVRPLIB by Uchoa et al.).
* **Cloud solvers.** Results from Fixstars Amplify AE and Toshiba SQBM+ were obtained through the Amplify SDK on the free plan; use of the services is subject to the provider's terms.
* **Software:** PyVRP, OR-Tools, HiGHS, D-Wave `dwave-samplers`, PyTorch, PyTorch Geometric, OSMnx, NetworkX are used under their own licences.

---

## 10. Citation and contact

If you use this code, the instances or the results, please cite the manuscript (currently in preparation; the entry will be updated with the journal reference and DOI once available):

```bibtex
@unpublished{mussabayev2026cvrpising,
  title  = {Quantum-inspired annealers versus classical heuristics for capacitated vehicle routing on real road networks: a controlled benchmark},
  author = {Mussabayev, Yedige and Bykov, Artem and Lavrov, Evgeniy and Yermekova, Diana},
  year   = {2026},
  note   = {Manuscript in preparation. Code and data: \url{https://github.com/Yedman3585/cvrp-ising-road-networks}}
}
```

`TODO(author): add the archived version of this repository (Zenodo DOI) once it exists.`

### Documentation of the solvers used

```bibtex
@misc{fixstarsamplifysdkdoc,
  author       = {{Fixstars Amplify Corporation}},
  title        = {{Fixstars Amplify SDK documentation}},
  howpublished = {\url{https://amplify.fixstars.com/en/docs/amplify/v1/}},
  year         = {2024},
  note         = {[Accessed: 7-March-2024]}
}

@misc{fixstarsamplifyaedoc,
  author       = {{Fixstars Amplify Corporation}},
  title        = {{API Reference - Fixstars Amplify Annealing Engine}},
  howpublished = {\url{https://amplify.fixstars.com/en/docs/amplify/v1/amplify_ae.html}},
  year         = {2025},
  note         = {[Accessed: 30-September-2025]}
}

@misc{fixstarsamplify,
  author       = {{Fixstars Amplify Corporation}},
  title        = {{Fixstars Amplify}},
  howpublished = {\url{https://amplify.fixstars.com/en/}},
  year         = {2020},
  note         = {[Accessed: 7-March-2024]}
}
```

`TODO(author): add the reference for Toshiba SQBM+ (the solver is accessed through the Amplify SDK).`

### Contact

`TODO(author): contact e-mail and affiliations.`
