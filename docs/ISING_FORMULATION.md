# CVRP model for Amplify AE and Toshiba SQBM+

Status: built and checked offline. **Nothing has been run on AE or SQBM+ yet.**

Files: `src/ising_model.py`, `pilot_ising.py`, `tests/test_ising_model.py`,
`data/instances/center4km_holdout/`, `requirements-ising.txt`.
No existing file was changed.

## Model

`x[t, u, k] = 1` if vehicle `k` is at node `u` in position `t` (`u = 0` is the depot).

| Part | Form |
|---|---|
| Objective | depot→first + Σ_t d[u,v]·x[t,u,k]·x[t+1,v,k] + last→depot, scaled by max distance |
| Each customer once | `one_hot` |
| One node per (t, k), depot included | `one_hot` |
| Vehicle capacity | `less_equal(load_k, Q)` |
| Positions per vehicle | `min(N // K + 3, capacity bound)` |

Differences from `src/qubo_builder.py`:

1. The objective equals the driven distance on every constraint-satisfying
   assignment. The old builder lets empty slots make travel free.
2. Constraints are constraints, not hand-weighted penalties. The same model object
   goes to every backend and the SDK converts it.

Placing the depot among route positions is standard (it is in Fixstars' own CVRP
tutorial); this is a correction, not a novelty claim.

## What each backend receives (offline `dry_run`)

| Path | Constraints | Capacity slack bits | Penalty weights |
|---|---|---|---|
| AE, `Constraint` mode | sent as constraints | none | set by the engine |
| AE, `Qubo` mode | penalties | added by the SDK | ours (`--weight`) |
| SQBM+, `Qubo` | penalties | added by the SDK | ours (`--weight`) |
| SQBM+, `Qplib` | native linear (per SDK docs) | to be checked | to be checked |
| local SQA | the SDK's QUBO | added by the SDK | ours (`--weight`) |

Variables on the first holdout instance of each size:

| N | K | T | AE Constraint | QUBO paths |
|---|---|---|---|---|
| 10 | 3 | 6 | 198 | 216 |
| 15 | 4 | 6 | 384 | 408 |
| 20 | 5 | 7 | 735 | 765 |

So dropping slack bits saves only a few percent of variables here. The reason to
use native constraints is that the engine handles weighting itself, not size.

The stop limit `T` did not cut off any OR-Tools (2 s) route on the 48 holdout
instances (longest route 6; limits 6, 6, 7).

## Capacity penalty scaling (QUBO paths)

The SDK's capacity penalty is the squared excess in demand units. At equal weight
its QUBO coefficients reach several hundred (580 to 1160 on the instance checked)
while objective terms are at most 1, and local SQA found **no** repairable
solution at any weight in 0.5–8 (4 instances, 5 runs each). `build_model` therefore
rescales it: `--capacity-weight` is the penalty of exceeding a vehicle by one
average demand. At weight 1 / capacity weight 0.5 the largest coefficient is 4.3.

AE `Constraint` mode is not affected by this choice: the engine weighs constraints
itself.

## Local SQA baseline on this QUBO (N=10)

SQA 3000 sweeps, 4 replicas, T 0.5→0.1, 5 runs per instance. One-hot weight and
QUBO multiplier (`--sqa-scale`, i.e. inverse temperature) chosen on instances 0–3
from a 3×3 grid at capacity weight 0.5 (itself picked from an earlier 3×4 grid on
the same four): weight 1.0, scale 2.0. On instances 4–15:

| | gap to OR-Tools (2 s) |
|---|---|
| mean single run, after capacity repair (an unrepairable run counts as 100%) | 10.8% |
| best of 5, after capacity repair (12/12 instances) | 4.6% |

83% of runs were feasible before repair. The earlier hand-built depot QUBO reached
11.0% / 1.2% on all 16 instances with a larger grid (24 settings), so it is still
the stronger local SQA baseline for best-of-5; the two numbers are not a paired
comparison. The weight was tuned for local SQA only; AE `Qubo` and SQBM+ may want
a different one.

## Running the pilot

    pip install -r requirements.txt -r requirements-ising.txt
    python -m unittest tests.test_ising_model
    python pilot_ising.py --dry-run --sizes 10 15 20

    export AMPLIFY_AE_TOKEN=...        # never commit tokens
    export SQBM_TOKEN=...
    python pilot_ising.py --solvers ae ae-qubo sqbm --limit 2 --time-ms 1000
    python pilot_ising.py --solvers sqa ae ae-qubo sqbm --sizes 10 15 20 --time-ms 5000

Results go to `experiments/ising_pilot/*.jsonl` (all returned solutions, variable
counts, times, SDK version).

## Not covered yet

- The live call path (`solve` against the AE/SQBM+ servers) is untested: only
  conversion, scoring and the local SQA path have been run.
- No HGS reference yet (only OR-Tools).
- `--time-ms` is not an equal-compute comparison with local SQA.
- These holdout instances have been used in earlier probes: treat the pilot as
  exploratory and generate fresh instances for the paper's final test.
- Sizes beyond the direct model need decomposition (e.g. re-optimising 2–4 routes
  of a classical solution with this same model).
- Free-plan terms: confirm with Fixstars in writing that research use is allowed.
