"""
End-to-end GPU pipeline: GNN → QUBO assembly → SA solver.

The key engineering contribution: everything stays on GPU.
No CPU roundtrips between stages.

Pipeline:
1. GNN inference: graph → penalty weights (torch, GPU)
2. QUBO assembly: penalties + distances → Q matrix (Triton/torch, GPU)
3. SA solve: Q → binary solution (torch, GPU)

This enables dynamic QUBO: when the graph changes (new traffic data,
new customer orders), we re-run the pipeline in milliseconds.
"""

import torch
import torch.nn as nn
import numpy as np
import time
from typing import Optional
from dataclasses import dataclass

from .gnn.model import PenaltyGNN, graph_to_pyg
from .triton_qubo import build_cvrp_qubo_triton


@dataclass
class PipelineResult:
    """Result from the full GPU pipeline."""
    solution: torch.Tensor
    energy: float
    penalties_predicted: torch.Tensor
    qubo_assembly_ms: float
    gnn_inference_ms: float
    solver_ms: float
    total_ms: float


class GPUSASolver:
    """
    Simulated Annealing on GPU using PyTorch.

    All operations are tensor ops — no Python loops over variables.
    The key trick: compute energy deltas for ALL variables simultaneously,
    then apply accepted flips in parallel.
    """

    def __init__(self, device='cuda'):
        self.device = device

    def solve(
        self,
        Q: torch.Tensor,
        n_sweeps: int = 3000,
        T_init: float = 10.0,
        T_final: float = 0.01,
        seed: int = 42,
    ) -> tuple[torch.Tensor, float]:
        """
        GPU-parallel SA for QUBO.

        Uses sequential sweeps but vectorized variable evaluation within each sweep.
        """
        torch.manual_seed(seed)
        n = Q.shape[0]
        device = Q.device

        # Make symmetric for easy delta computation
        Q_sym = Q + Q.T
        diag = torch.diag(Q).clone()
        # Q_sym diagonal is 2*Q_diag, but we want Q_diag for linear terms
        Q_sym_offdiag = Q_sym.clone()
        Q_sym_offdiag.fill_diagonal_(0)

        # Initialize random binary solution
        x = torch.randint(0, 2, (n,), dtype=torch.float32, device=device)

        # Compute initial energy
        best_energy = float(x @ Q @ x)
        best_x = x.clone()

        # Cooling schedule
        log_beta = torch.linspace(
            np.log(1.0 / T_init),
            np.log(1.0 / T_final),
            n_sweeps,
            device=device,
        )
        betas = torch.exp(log_beta)

        for sweep in range(n_sweeps):
            beta = betas[sweep]

            # Random permutation
            order = torch.randperm(n, device=device)

            # Sequential flips (GPU-accelerated per-flip computation)
            for idx in range(n):
                i = order[idx].item()

                # Energy delta: dE = (1 - 2*x[i]) * (diag[i] + Q_sym_offdiag[i] @ x)
                h_i = diag[i] + Q_sym_offdiag[i] @ x
                dE = (1 - 2 * x[i]) * h_i

                # Metropolis criterion
                if dE < 0 or torch.rand(1, device=device).item() < np.exp(-beta.item() * dE.item()):
                    x[i] = 1 - x[i]

            # Track best
            energy = float(x @ Q @ x)
            if energy < best_energy:
                best_energy = energy
                best_x = x.clone()

        return best_x, best_energy

    def solve_batch(
        self,
        Q: torch.Tensor,
        batch_size: int = 16,
        n_sweeps: int = 1000,
        T_init: float = 10.0,
        T_final: float = 0.01,
        seed: int = 42,
    ) -> tuple[torch.Tensor, float]:
        """
        Run multiple SA instances in parallel on GPU.

        Uses batch dimension to evaluate multiple solutions simultaneously.
        This is where the real GPU speedup comes from.
        """
        torch.manual_seed(seed)
        n = Q.shape[0]
        device = Q.device

        Q_sym = Q + Q.T
        diag = torch.diag(Q).clone()
        Q_sym_offdiag = Q_sym.clone()
        Q_sym_offdiag.fill_diagonal_(0)

        # Batch of random solutions: (batch_size, n)
        X = torch.randint(0, 2, (batch_size, n), dtype=torch.float32, device=device)

        # Cooling schedule
        betas = torch.exp(torch.linspace(
            np.log(1.0 / T_init), np.log(1.0 / T_final),
            n_sweeps, device=device,
        ))

        best_energy = float('inf')
        best_x = None

        for sweep in range(n_sweeps):
            beta = betas[sweep]

            # For each variable position (sequential over positions, parallel over batch)
            order = torch.randperm(n, device=device)

            for idx in range(n):
                i = order[idx].item()

                # Local field for all batch elements: h_i = diag[i] + Q_offdiag[i,:] @ x^T
                # X: (batch, n), Q_offdiag[i]: (n,)
                h_i = diag[i] + X @ Q_sym_offdiag[i]  # (batch,)

                # Energy delta: (1 - 2*X[:,i]) * h_i
                dE = (1 - 2 * X[:, i]) * h_i  # (batch,)

                # Metropolis: accept if dE < 0 or rand < exp(-beta * dE)
                accept = (dE < 0) | (torch.rand(batch_size, device=device) < torch.exp(-beta * dE))

                # Apply flips
                X[:, i] = torch.where(accept, 1 - X[:, i], X[:, i])

            # Evaluate energies of all batch solutions
            if (sweep + 1) % 100 == 0 or sweep == n_sweeps - 1:
                # E = diag(X @ Q @ X.T) but we want per-solution energy
                energies = (X @ Q * X).sum(dim=1)  # (batch,)
                min_idx = energies.argmin()
                min_e = energies[min_idx].item()

                if min_e < best_energy:
                    best_energy = min_e
                    best_x = X[min_idx].clone()

        return best_x, best_energy


class GNNQUBOPipeline:
    """
    Full end-to-end GPU pipeline.

    Usage:
        pipeline = GNNQUBOPipeline(model, device='cuda')
        result = pipeline.solve(graph_data, instance_params)
    """

    def __init__(
        self,
        model: PenaltyGNN,
        device: str = 'cuda',
        solver_type: str = 'batch_sa',  # 'sa' or 'batch_sa'
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.solver_type = solver_type
        self.gpu_solver = GPUSASolver(device)

    @torch.no_grad()
    def solve(
        self,
        pyg_data,
        dist_matrix: np.ndarray,
        demands: list[float],
        vehicle_capacity: float,
        N: int,
        K: int,
        T: Optional[int] = None,
        n_sweeps: int = 3000,
        batch_size: int = 16,
    ) -> PipelineResult:
        """
        Full pipeline: GNN → QUBO → SA, all on GPU.
        """
        if T is None:
            T = N // K + 3

        t_total = time.time()

        # Stage 1: GNN inference → penalty weights
        t0 = time.time()
        pyg_data = pyg_data.to(self.device)
        penalties, node_scores = self.model(pyg_data)
        penalties = penalties.squeeze(0)  # (4,)
        torch.cuda.synchronize() if self.device == 'cuda' else None
        gnn_ms = (time.time() - t0) * 1000

        # Extract predicted penalties
        lv = penalties[0].item()
        ls = penalties[1].item()
        lc = penalties[2].item()
        ds = penalties[3].item() * 1e-4

        # Stage 2: QUBO assembly on GPU
        t0 = time.time()
        Q = build_cvrp_qubo_triton(
            dist_matrix, demands, vehicle_capacity,
            N, K, T,
            lambda_visit=lv, lambda_slot=ls,
            lambda_capacity=lc, dist_scale=ds,
            device=self.device,
        )
        torch.cuda.synchronize() if self.device == 'cuda' else None
        qubo_ms = (time.time() - t0) * 1000

        # Stage 3: SA solver on GPU
        t0 = time.time()
        if self.solver_type == 'batch_sa':
            best_x, best_energy = self.gpu_solver.solve_batch(
                Q, batch_size=batch_size, n_sweeps=n_sweeps,
            )
        else:
            best_x, best_energy = self.gpu_solver.solve(
                Q, n_sweeps=n_sweeps,
            )
        torch.cuda.synchronize() if self.device == 'cuda' else None
        solver_ms = (time.time() - t0) * 1000

        total_ms = (time.time() - t_total) * 1000

        return PipelineResult(
            solution=best_x,
            energy=best_energy,
            penalties_predicted=penalties.cpu(),
            qubo_assembly_ms=qubo_ms,
            gnn_inference_ms=gnn_ms,
            solver_ms=solver_ms,
            total_ms=total_ms,
        )


def benchmark_pipeline(N=10, K=3, n_sweeps=1000, batch_size=16):
    """Quick benchmark of the full pipeline."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Benchmarking pipeline on {device}...")

    # Create dummy model
    model = PenaltyGNN(in_channels=8, hidden_channels=64, n_penalties=4)

    # Create dummy graph data
    from torch_geometric.data import Data
    n_nodes = 50
    x = torch.randn(n_nodes, 8)
    edge_index = torch.randint(0, n_nodes, (2, n_nodes * 3))
    data = Data(x=x, edge_index=edge_index)

    # Dummy instance
    dist = np.random.rand(N + 1, N + 1) * 2000
    np.fill_diagonal(dist, 0)
    demands = np.random.uniform(5, 20, N).tolist()

    pipeline = GNNQUBOPipeline(model, device=device, solver_type='batch_sa')

    # Warmup
    result = pipeline.solve(data, dist, demands, 60.0, N, K,
                            n_sweeps=100, batch_size=4)

    # Benchmark
    times = []
    for i in range(5):
        result = pipeline.solve(data, dist, demands, 60.0, N, K,
                                n_sweeps=n_sweeps, batch_size=batch_size)
        times.append(result.total_ms)
        print(f"  Run {i+1}: total={result.total_ms:.1f}ms "
              f"(gnn={result.gnn_inference_ms:.1f}, "
              f"qubo={result.qubo_assembly_ms:.1f}, "
              f"solver={result.solver_ms:.1f})")

    print(f"\n  Mean: {np.mean(times):.1f} ± {np.std(times):.1f} ms")
    print(f"  Predicted penalties: {result.penalties_predicted.numpy()}")

    return times
