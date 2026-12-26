"""
Training loop for PenaltyGNN.

Strategy:
  1. Generate many CVRP instances on the Almaty graph (random customer subsets)
  2. For each instance, try multiple penalty configs and record which gives
     the best feasible solution after SA/SQA
  3. Train PenaltyGNN to predict those optimal penalty configs

This is the key insight: instead of hand-tuning penalties per instance,
the GNN learns a mapping from graph topology -> optimal QUBO penalties.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import time
from pathlib import Path
from typing import Optional

from .model import PenaltyGNN, graph_to_pyg
from ..graph_loader import load_graphml, generate_cvrp_instance, CVRPInstance
from ..qubo_builder import build_cvrp_qubo
from ..solvers.sa_solver import sa_solve, sqa_solve


def generate_training_data(
    G,
    n_instances: int = 100,
    n_customers_range: tuple[int, int] = (6, 12),
    num_vehicles: int = 2,
    n_penalty_configs: int = 20,
    n_sweeps: int = 2000,
    save_path: Optional[str] = None,
) -> list[dict]:
    """
    Generate training data: for each random CVRP instance, find
    the best penalty configuration via grid search + SQA.

    Returns list of {instance_params, best_penalties, best_distance, feasibility_rate}.
    """
    import random
    rng = random.Random(42)

    # Penalty search space
    lambda_visit_range = (0.5, 8.0)
    lambda_slot_range = (0.3, 4.0)
    lambda_capacity_range = (0.1, 2.0)
    dist_scale_range = (5e-5, 5e-4)

    training_data = []

    for inst_idx in range(n_instances):
        seed = inst_idx * 17 + 3
        n_cust = rng.randint(*n_customers_range)

        try:
            instance = generate_cvrp_instance(
                G, n_customers=n_cust, num_vehicles=num_vehicles,
                capacity=60.0, seed=seed,
            )
        except ValueError:
            continue

        # Convert graph to PyG for feature extraction
        pyg_data, node_map = graph_to_pyg(G, instance.customers, instance.depot)

        best_config = None
        best_distance = float('inf')
        best_feasibility = 0

        for cfg_idx in range(n_penalty_configs):
            cfg_seed = seed * 100 + cfg_idx
            cfg_rng = np.random.RandomState(cfg_seed)

            cfg = {
                'lambda_visit': cfg_rng.uniform(*lambda_visit_range),
                'lambda_slot': cfg_rng.uniform(*lambda_slot_range),
                'lambda_capacity': cfg_rng.uniform(*lambda_capacity_range),
                'dist_scale': cfg_rng.uniform(*dist_scale_range),
            }

            qubo = build_cvrp_qubo(instance, **cfg)

            # Run SQA with a few seeds
            n_feas = 0
            dists = []
            for trial in range(3):
                result = sqa_solve(qubo.Q, n_sweeps=n_sweeps, n_trotter=8,
                                   seed=cfg_seed + trial)
                decoded = qubo.decode_solution(result.best_x)
                if decoded['feasible']:
                    n_feas += 1
                    dists.append(decoded['total_distance'])

            if n_feas > best_feasibility or (n_feas == best_feasibility and dists and min(dists) < best_distance):
                best_feasibility = n_feas
                best_distance = min(dists) if dists else float('inf')
                best_config = cfg

        if best_config is not None:
            entry = {
                'instance_idx': inst_idx,
                'n_customers': n_cust,
                'seed': seed,
                'best_penalties': best_config,
                'best_distance': best_distance,
                'best_feasibility': best_feasibility,
                'node_features_shape': list(pyg_data.x.shape),
            }
            training_data.append(entry)

            if (inst_idx + 1) % 10 == 0:
                print(f"  Instance {inst_idx + 1}/{n_instances}: "
                      f"{n_cust} customers, best_feas={best_feasibility}/3, "
                      f"dist={best_distance:.0f}m")

    if save_path:
        with open(save_path, 'w') as f:
            json.dump(training_data, f, indent=2, default=str)
        print(f"  Training data saved: {save_path} ({len(training_data)} instances)")

    return training_data


def train_penalty_gnn(
    G,
    training_data: list[dict],
    n_epochs: int = 200,
    lr: float = 1e-3,
    hidden_channels: int = 64,
    num_vehicles: int = 2,
) -> PenaltyGNN:
    """
    Train PenaltyGNN to predict optimal penalty weights.

    Loss: MSE between predicted and best-found penalty configs,
    weighted by feasibility rate.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = PenaltyGNN(
        in_channels=8,
        hidden_channels=hidden_channels,
        n_penalties=4,
        conv_type='sage',
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Prepare batches
    print(f"  Preparing {len(training_data)} training graphs...")
    graphs = []
    targets = []
    weights = []

    for entry in training_data:
        try:
            instance = generate_cvrp_instance(
                G, n_customers=entry['n_customers'],
                num_vehicles=num_vehicles, capacity=60.0, seed=entry['seed'],
            )
            pyg_data, _ = graph_to_pyg(G, instance.customers, instance.depot)
            pyg_data = pyg_data.to(device)

            # Target: [lambda_visit, lambda_slot, lambda_capacity, dist_scale * 1e4]
            p = entry['best_penalties']
            target = torch.tensor([
                p['lambda_visit'],
                p['lambda_slot'],
                p['lambda_capacity'],
                p['dist_scale'] * 1e4,  # scale up for balanced loss
            ], dtype=torch.float32, device=device)

            weight = entry['best_feasibility'] / 3.0  # weight by feasibility

            graphs.append(pyg_data)
            targets.append(target)
            weights.append(weight)
        except Exception as e:
            continue

    if not graphs:
        raise ValueError("No valid training graphs")

    targets = torch.stack(targets)
    weights = torch.tensor(weights, dtype=torch.float32, device=device)

    print(f"  Training on {len(graphs)} instances, {n_epochs} epochs...")

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0

        # Simple per-instance training (batch later for speed)
        for i, (data, target, w) in enumerate(zip(graphs, targets, weights)):
            pred_penalties, _ = model(data)
            pred_penalties = pred_penalties.squeeze(0)  # remove batch dim

            loss = w * nn.MSELoss()(pred_penalties, target)
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        if (epoch + 1) % 20 == 0:
            avg_loss = total_loss / len(graphs)
            print(f"    Epoch {epoch + 1}/{n_epochs}: loss={avg_loss:.6f}")

    return model


def evaluate_gnn_vs_baseline(
    G,
    model: PenaltyGNN,
    n_test_instances: int = 20,
    n_customers: int = 8,
    num_vehicles: int = 2,
    n_sweeps: int = 3000,
):
    """
    Compare GNN-predicted penalties vs hand-tuned baseline.
    """
    device = next(model.parameters()).device

    # Hand-tuned baselines
    baseline_configs = [
        {'lambda_visit': 1.0, 'lambda_slot': 1.0, 'lambda_capacity': 0.3, 'dist_scale': 1e-4},
        {'lambda_visit': 5.0, 'lambda_slot': 3.0, 'lambda_capacity': 1.0, 'dist_scale': 5e-5},
    ]

    gnn_results = {'feasible': 0, 'dists': []}
    baseline_results = {'feasible': 0, 'dists': []}

    model.eval()

    for inst_idx in range(n_test_instances):
        seed = 10000 + inst_idx * 31

        try:
            instance = generate_cvrp_instance(
                G, n_customers=n_customers, num_vehicles=num_vehicles,
                capacity=60.0, seed=seed,
            )
        except ValueError:
            continue

        # GNN prediction
        with torch.no_grad():
            pyg_data, _ = graph_to_pyg(G, instance.customers, instance.depot)
            pyg_data = pyg_data.to(device)
            pred_penalties, _ = model(pyg_data)
            pred = pred_penalties.squeeze(0).cpu().numpy()

        gnn_cfg = {
            'lambda_visit': float(pred[0]),
            'lambda_slot': float(pred[1]),
            'lambda_capacity': float(pred[2]),
            'dist_scale': float(pred[3] * 1e-4),
        }

        # Solve with GNN penalties
        qubo = build_cvrp_qubo(instance, **gnn_cfg)
        result = sqa_solve(qubo.Q, n_sweeps=n_sweeps, n_trotter=8, seed=seed)
        decoded = qubo.decode_solution(result.best_x)
        if decoded['feasible']:
            gnn_results['feasible'] += 1
            gnn_results['dists'].append(decoded['total_distance'])

        # Solve with best baseline
        best_baseline_dist = float('inf')
        baseline_feas = False
        for cfg in baseline_configs:
            qubo_b = build_cvrp_qubo(instance, **cfg)
            result_b = sqa_solve(qubo_b.Q, n_sweeps=n_sweeps, n_trotter=8, seed=seed)
            decoded_b = qubo_b.decode_solution(result_b.best_x)
            if decoded_b['feasible']:
                baseline_feas = True
                best_baseline_dist = min(best_baseline_dist, decoded_b['total_distance'])

        if baseline_feas:
            baseline_results['feasible'] += 1
            baseline_results['dists'].append(best_baseline_dist)

    print(f"\n  GNN:      feasible {gnn_results['feasible']}/{n_test_instances}", end="")
    if gnn_results['dists']:
        print(f", mean_dist={np.mean(gnn_results['dists']):.0f}m")
    else:
        print()

    print(f"  Baseline: feasible {baseline_results['feasible']}/{n_test_instances}", end="")
    if baseline_results['dists']:
        print(f", mean_dist={np.mean(baseline_results['dists']):.0f}m")
    else:
        print()

    return gnn_results, baseline_results
