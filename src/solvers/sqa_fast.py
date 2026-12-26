"""JIT-accelerated, schedule-compatible simulated quantum annealing.

The reference implementation in :mod:`sa_solver` recomputes a dense local
field and every replica energy from scratch for every spin/sweep.  This backend
maintains both quantities incrementally.  It implements the same binary QUBO,
Suzuki--Trotter coupling, and annealing schedule; its random-number stream is
independent, so bit-identical trajectories are neither expected nor required.
"""

from __future__ import annotations

import time

import numpy as np

from .sa_solver import SAResult, compute_energy

try:
    from numba import njit
except ImportError:  # pragma: no cover - depends on optional local dependency
    njit = None

HAS_NUMBA = njit is not None


if njit is not None:
    @njit(cache=True)
    def _sqa_incremental_kernel(Q_sym, diagonal, replicas, energies, n_sweeps,
                                T_init, T_final, gamma_init, gamma_final, seed):
        """Run sequential SQA flips while updating fields/energies in O(N)."""
        np.random.seed(seed)
        n_trotter, n = replicas.shape
        fields = np.empty((n_trotter, n), dtype=np.float64)
        for replica in range(n_trotter):
            for i in range(n):
                field = diagonal[i]
                for j in range(n):
                    if i != j:
                        field += Q_sym[i, j] * replicas[replica, j]
                fields[replica, i] = field

        history = np.empty(n_sweeps, dtype=np.float64)
        best_energy = energies[0]
        best_x = replicas[0].copy()
        for replica in range(1, n_trotter):
            if energies[replica] < best_energy:
                best_energy = energies[replica]
                best_x = replicas[replica].copy()
        log_temperature_ratio = np.log(T_final / T_init)
        log_gamma_ratio = np.log(gamma_final / gamma_init)
        for sweep in range(n_sweeps):
            fraction = sweep / max(n_sweeps - 1, 1)
            temperature = T_init * np.exp(log_temperature_ratio * fraction)
            beta = 1.0 / temperature
            gamma = gamma_init * np.exp(log_gamma_ratio * fraction)
            j_perp = -0.5 * temperature * np.log(np.tanh(gamma / (n_trotter * temperature) + 1e-10))

            for replica in range(n_trotter):
                order = np.random.permutation(n)
                previous_replica = (replica - 1) % n_trotter
                next_replica = (replica + 1) % n_trotter
                for order_index in range(n):
                    i = order[order_index]
                    old_value = replicas[replica, i]
                    classical_delta = (1.0 - 2.0 * old_value) * fields[replica, i] / n_trotter
                    quantum_field = j_perp * ((2.0 * replicas[previous_replica, i] - 1.0) +
                                                (2.0 * replicas[next_replica, i] - 1.0))
                    quantum_delta = -(1.0 - 2.0 * old_value) * quantum_field
                    total_delta = classical_delta + quantum_delta
                    if total_delta < 0.0 or np.random.random() < np.exp(-beta * total_delta):
                        delta_value = 1.0 - 2.0 * old_value
                        replicas[replica, i] = old_value + delta_value
                        # Objective energy has no Trotter scaling.
                        energies[replica] += n_trotter * classical_delta
                        # Only off-diagonal terms change local fields.
                        for j in range(n):
                            if j != i:
                                fields[replica, j] += Q_sym[j, i] * delta_value

            sweep_best = energies[0]
            for replica in range(n_trotter):
                if energies[replica] < sweep_best:
                    sweep_best = energies[replica]
                if energies[replica] < best_energy:
                    best_energy = energies[replica]
                    best_x = replicas[replica].copy()
            history[sweep] = sweep_best
        return best_x, best_energy, history


def sqa_solve_fast(
    Q: np.ndarray,
    n_sweeps: int = 5_000,
    n_trotter: int = 16,
    T_init: float = 5.0,
    T_final: float = 0.01,
    gamma_init: float = 5.0,
    gamma_final: float = 0.01,
    seed: int = 42,
) -> SAResult:
    """Solve a QUBO with incremental-field SQA compiled by Numba.

    The first call incurs Numba compilation; benchmark calls should warm it up
    before recording runtime.  ``best_energy`` is re-evaluated from ``Q`` at
    the selected state to guard against accumulated floating-point error.
    """
    if not HAS_NUMBA:
        raise ImportError("Fast SQA requires Numba. Install dependencies with: python -m pip install -r requirements.txt")
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")
    if n_sweeps <= 0 or n_trotter <= 0:
        raise ValueError("n_sweeps and n_trotter must be positive")

    matrix = np.ascontiguousarray(Q, dtype=np.float64)
    n = matrix.shape[0]
    rng = np.random.RandomState(seed)
    replicas = rng.randint(0, 2, size=(n_trotter, n)).astype(np.float64)
    q_symmetric = matrix + matrix.T
    diagonal = np.diag(matrix).copy()
    np.fill_diagonal(q_symmetric, diagonal)
    energies = np.asarray([compute_energy(matrix, replica) for replica in replicas], dtype=np.float64)

    started = time.perf_counter()
    best_x, tracked_best_energy, history = _sqa_incremental_kernel(
        q_symmetric, diagonal, replicas, energies, n_sweeps,
        T_init, T_final, gamma_init, gamma_final, seed + 1,
    )
    elapsed = time.perf_counter() - started
    best_energy = float(compute_energy(matrix, best_x))

    return SAResult(
        best_x=best_x, best_energy=best_energy, energies=history.tolist(),
        elapsed_sec=elapsed, n_sweeps=n_sweeps, method="sqa_fast",
    )
