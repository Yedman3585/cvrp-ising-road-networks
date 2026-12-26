"""
Simulated Annealing solver for QUBO.

Supports both classical SA and Simulated Quantum Annealing (SQA)
with transverse-field Ising model.
"""

import numpy as np
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class SAResult:
    """Result from SA solver."""
    best_x: np.ndarray        # best binary solution found
    best_energy: float         # energy of best solution
    energies: list[float]      # energy trace over sweeps
    elapsed_sec: float         # wall-clock time
    n_sweeps: int              # number of sweeps performed
    method: str                # 'sa' or 'sqa'


def compute_energy(Q: np.ndarray, x: np.ndarray) -> float:
    """Compute QUBO energy: x^T Q x."""
    return float(x @ Q @ x)


def sa_solve(
    Q: np.ndarray,
    n_sweeps: int = 5000,
    T_init: float = 10.0,
    T_final: float = 0.01,
    seed: int = 42,
    init_x: Optional[np.ndarray] = None,
) -> SAResult:
    """
    Classical Simulated Annealing for QUBO.

    Each sweep flips each variable once (random order).
    Geometric cooling schedule.
    """
    rng = np.random.RandomState(seed)
    n = Q.shape[0]

    # Initialize
    if init_x is not None:
        x = init_x.copy()
    else:
        x = rng.randint(0, 2, size=n).astype(np.float64)

    # Precompute: energy change for flipping variable i
    # dE_i = Q[i,i] + sum_{j!=i} (Q[i,j] + Q[j,i]) * x[j] - 2 * x[i] * (Q[i,i] + sum_{j!=i} (Q[i,j]+Q[j,i]) * x[j])
    # Simplified for upper triangular Q:
    # If we flip x_i: dE = (1 - 2*x_i) * (Q[i,i] + sum_{j!=i} Q[min(i,j), max(i,j)] * x[j])
    # But actually: dE = (1 - 2*x_i) * (Q[i,i] + sum_j!=i (Q[i,j] + Q[j,i]) * x[j])

    # Build symmetric version for easy delta computation
    Q_sym = Q + Q.T
    np.fill_diagonal(Q_sym, np.diag(Q))  # diagonal counted once

    current_energy = compute_energy(Q, x)
    best_x = x.copy()
    best_energy = current_energy
    energies = [current_energy]

    # Cooling schedule
    beta_init = 1.0 / T_init
    beta_final = 1.0 / T_final
    log_beta_init = np.log(beta_init)
    log_beta_final = np.log(beta_final)

    t0 = time.time()

    for sweep in range(n_sweeps):
        # Current inverse temperature
        frac = sweep / max(n_sweeps - 1, 1)
        beta = np.exp(log_beta_init + frac * (log_beta_final - log_beta_init))

        # Random order
        order = rng.permutation(n)

        for i in order:
            # Compute energy change if we flip x[i]
            # dE = (1 - 2*x[i]) * (Q[i,i] + sum_{j} Q_sym[i,j] * x[j] - Q_sym[i,i] * x[i])
            # Actually simpler: local field h_i = Q[i,i] + sum_{j!=i} Q_sym[i,j] * x[j]
            h_i = Q_sym[i, :] @ x - Q_sym[i, i] * x[i] + Q[i, i]
            dE = (1 - 2 * x[i]) * h_i

            if dE < 0 or rng.random() < np.exp(-beta * dE):
                x[i] = 1 - x[i]
                current_energy += dE

        energies.append(current_energy)

        if current_energy < best_energy:
            best_energy = current_energy
            best_x = x.copy()

    elapsed = time.time() - t0

    return SAResult(
        best_x=best_x,
        best_energy=best_energy,
        energies=energies,
        elapsed_sec=elapsed,
        n_sweeps=n_sweeps,
        method='sa',
    )


def sqa_solve(
    Q: np.ndarray,
    n_sweeps: int = 5000,
    n_trotter: int = 16,
    T_init: float = 5.0,
    T_final: float = 0.01,
    gamma_init: float = 5.0,
    gamma_final: float = 0.01,
    seed: int = 42,
) -> SAResult:
    """
    Simulated Quantum Annealing (SQA) with transverse-field Ising model.

    Uses Suzuki-Trotter decomposition with n_trotter replicas.
    Transverse field gamma controls quantum tunneling.
    """
    rng = np.random.RandomState(seed)
    n = Q.shape[0]

    # Initialize Trotter replicas
    replicas = rng.randint(0, 2, size=(n_trotter, n)).astype(np.float64)

    Q_sym = Q + Q.T
    np.fill_diagonal(Q_sym, np.diag(Q))

    # Track best across all replicas
    best_energy = float('inf')
    best_x = None
    energies = []

    t0 = time.time()

    for sweep in range(n_sweeps):
        frac = sweep / max(n_sweeps - 1, 1)

        # Temperature schedule
        T = T_init * (T_final / T_init) ** frac
        beta = 1.0 / T

        # Transverse field schedule
        gamma = gamma_init * (gamma_final / gamma_init) ** frac

        # Coupling between Trotter slices
        J_perp = -0.5 * T * np.log(np.tanh(gamma / (n_trotter * T) + 1e-10))

        for replica_idx in range(n_trotter):
            x = replicas[replica_idx]
            order = rng.permutation(n)

            prev_replica = replicas[(replica_idx - 1) % n_trotter]
            next_replica = replicas[(replica_idx + 1) % n_trotter]

            for i in order:
                # Classical local field (scaled by 1/n_trotter)
                h_i = (Q_sym[i, :] @ x - Q_sym[i, i] * x[i] + Q[i, i]) / n_trotter

                # Quantum coupling: penalty for disagreeing with neighbors
                quantum_field = J_perp * ((2 * prev_replica[i] - 1) + (2 * next_replica[i] - 1))

                dE_classical = (1 - 2 * x[i]) * h_i
                dE_quantum = -(1 - 2 * x[i]) * quantum_field

                dE = dE_classical + dE_quantum

                if dE < 0 or rng.random() < np.exp(-beta * dE):
                    x[i] = 1 - x[i]

        # Evaluate best replica
        sweep_best = float('inf')
        for replica_idx in range(n_trotter):
            e = compute_energy(Q, replicas[replica_idx])
            if e < sweep_best:
                sweep_best = e
            if e < best_energy:
                best_energy = e
                best_x = replicas[replica_idx].copy()

        energies.append(sweep_best)

    elapsed = time.time() - t0

    if best_x is None:
        best_x = replicas[0].copy()
        best_energy = compute_energy(Q, best_x)

    return SAResult(
        best_x=best_x,
        best_energy=best_energy,
        energies=energies,
        elapsed_sec=elapsed,
        n_sweeps=n_sweeps,
        method='sqa',
    )
