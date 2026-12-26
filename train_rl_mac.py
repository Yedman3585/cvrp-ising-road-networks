#!/usr/bin/env python3
"""
RL training for the user's Mac — uses the 500-instance dataset.
Reads training_data_v3.json (output of generate_training_data_v3.py).

REINFORCE with baseline: GNN outputs penalty params, SQA evaluates,
reward = feasibility + distance bonus.

Estimated runtime on Mac: ~8-12 hours (depends on CPU speed).
Can be interrupted — saves checkpoints every 5 epochs.

Usage:
  cd /path/to/gnn_qubo_cvrp
  python3 train_rl_mac.py
  python3 train_rl_mac.py --resume experiments/rl_gnn_ckpt.pt
"""

import argparse, json, os, sys, time, math
import numpy as np

# Import project's proven-working solver and QUBO builder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.solvers.sa_solver import sqa_solve as _sqa_solve
from src.qubo_builder import build_cvrp_qubo
from src.graph_loader import CVRPInstance


# ── GNN model ──
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

try:
    from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("WARNING: torch_geometric not found. Install with:")
    print("  pip install torch-geometric torch-scatter torch-sparse")
    sys.exit(1)


class PolicyGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.ep = nn.Sequential(nn.Linear(3, 32), nn.ReLU())
        self.c1 = GATConv(10, 32, heads=4, edge_dim=32, dropout=0.1)
        self.c2 = GATConv(128, 64, heads=1, concat=False, edge_dim=32, dropout=0.1)
        self.bn = nn.BatchNorm1d(128)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 8)  # 4 means + 4 log_stds
        )
        with torch.no_grad():
            self.head[-1].bias[:4] = torch.tensor([0.7, -0.7, -1.9, -8.5])
            self.head[-1].bias[4:] = torch.tensor([-0.5, -0.5, -0.5, -0.5])

    def forward(self, data):
        x, ei = data.x, data.edge_index
        b = data.batch if hasattr(data, 'batch') and data.batch is not None \
            else torch.zeros(x.size(0), dtype=torch.long)
        ea = self.ep(data.edge_attr) if data.edge_attr is not None else None
        x = F.elu(self.bn(self.c1(x, ei, edge_attr=ea)))
        x = self.c2(x, ei, edge_attr=ea)
        g = torch.cat([global_mean_pool(x, b), global_max_pool(x, b)], 1)
        p = self.head(g)
        return p[:, :4], p[:, 4:].clamp(-2, 0.5)

    def sample(self, m, ls):
        s = ls.exp()
        e = torch.randn_like(m)
        lp = m + s * e
        return lp.exp(), (-0.5 * ((lp - m) / s) ** 2 - ls).sum(-1)

    def to_config(self, p):
        v = p.detach().cpu().numpy().flatten()
        return {
            'lambda_visit': float(np.clip(v[0], 0.1, 15)),
            'lambda_slot': float(np.clip(v[1], 0.05, 5)),
            'lambda_capacity': float(np.clip(v[2], 0.01, 2)),
            'dist_scale': float(np.clip(v[3], 1e-6, 1e-2)),
        }


def build_graph(dm, demands, n_nodes):
    """Build PyG Data from distance matrix."""
    max_d = max(dm.max(), 1.0)
    x = np.zeros((n_nodes, 10), dtype=np.float32)
    for i in range(n_nodes):
        x[i, 0] = 1.0 if i == 0 else 0.0
        x[i, 1] = 0.0 if i == 0 else demands[i-1] / 60.0
        dd = dm[i][dm[i] > 0]
        if len(dd) > 0:
            x[i, 2] = dm[i, 0] / max_d
            x[i, 3] = dd.mean() / max_d
            x[i, 4] = dd.std() / max_d
            x[i, 5] = dd.min() / max_d
            x[i, 6] = dd.max() / max_d
        x[i, 7] = n_nodes / 20.0
        x[i, 8] = i / n_nodes
        x[i, 9] = 0.5

    src, dst, ea = [], [], []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                src.append(i); dst.append(j)
                ea.append([dm[i,j]/max_d, dm[j,i]/max_d, abs(dm[i,j]-dm[j,i])/max_d])

    return Data(x=torch.tensor(x), edge_index=torch.tensor([src, dst], dtype=torch.long),
                edge_attr=torch.tensor(ea, dtype=torch.float32))


def solve_sqa(cfg, dm, demands_list, vcap, K, sweeps=1500, seed=42,
              graph=None, depot='0', customers=None):
    """Solve CVRP with given config using project's proven SQA solver."""
    N = len(demands_list)
    if customers is None:
        customers = [str(i) for i in range(1, N + 1)]
    if depot is None:
        depot = '0'
    demands_dict = {customers[i]: demands_list[i] for i in range(N)}
    node_list = [depot] + customers

    cvrp = CVRPInstance(
        graph=graph, depot=depot, customers=customers,
        demands=demands_dict, vehicle_capacity=vcap,
        num_vehicles=K, dist_matrix=dm, node_list=node_list,
        coords={}
    )

    qr = build_cvrp_qubo(cvrp, **cfg)
    Q = qr.Q

    result = _sqa_solve(
        Q, n_sweeps=sweeps, n_trotter=4,
        T_init=0.5, T_final=0.1,
        gamma_init=5.0, gamma_final=0.01, seed=seed
    )

    dec = qr.decode_solution(result.best_x)
    return dec['feasible'], dec['total_distance']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='experiments/training_data_v3.json')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--sweeps', type=int, default=1500)
    parser.add_argument('--train_n', type=int, default=200)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--resume', default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading {args.data}...")
    with open(args.data) as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} instances")

    # Build items — only use instances that had at least 1 feasible config
    items = []
    for inst in dataset:
        if 'dist_matrix' not in inst:
            continue
        dm = np.array(inst['dist_matrix'])
        N = len(inst['customers'])
        demands = [float(inst['demands'].get(c, inst['demands'].get(str(c), 10)))
                   for c in inst['customers']]
        graph_pyg = build_graph(dm, demands, N + 1)
        K = max(2, N // 4)
        items.append({
            'graph': graph_pyg, 'dm': dm, 'demands': demands,
            'vcap': 60, 'K': K, 'N': N,
            'depot': inst.get('depot', '0'),
            'customers': inst['customers'],
        })

    print(f"Built {len(items)} instances with graphs")

    # Split
    np.random.seed(42)
    idx = np.random.permutation(len(items))
    n_train = min(args.train_n, int(0.8 * len(items)))
    train_idx = idx[:n_train].tolist()
    val_idx = idx[n_train:n_train+50].tolist()
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}")

    # Model
    model = PolicyGNN()
    opt = Adam(model.parameters(), lr=args.lr)
    start_ep = 1

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['opt'])
        start_ep = ckpt.get('epoch', 0) + 1
        print(f"Resumed from {args.resume}, epoch {start_ep}")

    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Config: {args.epochs} epochs, {args.samples} samples, {args.sweeps} sweeps")
    est = args.epochs * len(train_idx) * args.samples * 2.0  # ~2s per SQA call estimate
    print(f"Estimated time: {est/60:.0f} min ({est/3600:.1f} hr)")
    print(f"Init: {time.time()-t0:.0f}s\n")

    baselines_mv = {}
    best_val = 0

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        ef = 0; et = 0
        np.random.shuffle(train_idx)
        ep_t = time.time()

        for ti, i in enumerate(train_idx):
            it = items[i]
            m, ls = model(it['graph'])
            rews = []; lps = []

            for s in range(args.samples):
                pen, lp = model.sample(m, ls)
                cfg = model.to_config(pen)
                f, d = solve_sqa(cfg, it['dm'], it['demands'], it['vcap'], it['K'],
                                 sweeps=args.sweeps, seed=ep*10000+ti*100+s,
                                 depot=it['depot'], customers=it['customers'])
                r = 1.0 + max(0, 1 - d / 30000) * 0.5 if f else 0.0
                rews.append(r); lps.append(lp)
                if f: ef += 1
                et += 1

            rt = torch.tensor(rews)
            lpt = torch.stack(lps).squeeze()
            bl = baselines_mv.get(i, rt.mean().item())
            baselines_mv[i] = 0.8 * bl + 0.2 * rt.mean().item()

            entropy = (ls.exp().log() + 0.5 * math.log(2 * math.pi * math.e)).sum()
            loss = -(lpt * (rt - bl)).mean() - 0.02 * entropy

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if (ti + 1) % 50 == 0:
                print(f"    [{ti+1}/{len(train_idx)}] feas={ef}/{et} "
                      f"({100*ef/et:.0f}%) {time.time()-ep_t:.0f}s")

        rate = 100 * ef / et
        ep_time = time.time() - ep_t

        # Validate every 5 epochs
        if ep % 5 == 0 or ep == 1:
            model.eval()
            vf = 0
            with torch.no_grad():
                for vi in val_idx:
                    it = items[vi]
                    m, ls = model(it['graph'])
                    pen = m.exp().squeeze()
                    cfg = model.to_config(pen)
                    for trial in range(3):
                        f, d = solve_sqa(cfg, it['dm'], it['demands'], it['vcap'], it['K'],
                                         sweeps=2000, seed=42+trial*17,
                                         depot=it['depot'], customers=it['customers'])
                        if f: vf += 1; break

            vrate = 100 * vf / len(val_idx)
            with torch.no_grad():
                p = model(items[val_idx[0]]['graph'])[0].exp().squeeze().numpy()
            print(f"  Ep {ep:3d}: train={rate:.0f}% val={vf}/{len(val_idx)} ({vrate:.0f}%) "
                  f"pred=[{p[0]:.1f},{p[1]:.1f},{p[2]:.2f},{p[3]:.1e}] "
                  f"{ep_time:.0f}s/ep total={time.time()-t0:.0f}s")

            if vf > best_val:
                best_val = vf
                torch.save(model.state_dict(), 'experiments/rl_gnn_best.pt')
                print(f"    ★ New best: {vf}/{len(val_idx)}")
        else:
            print(f"  Ep {ep:3d}: train={rate:.0f}% {ep_time:.0f}s/ep total={time.time()-t0:.0f}s")

        # Checkpoint every 5 epochs
        if ep % 5 == 0:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                        'epoch': ep}, 'experiments/rl_gnn_ckpt.pt')

    # ══════════════════════════════════════════════════════
    #  FINAL EVAL — compare GNN-RL vs all baselines
    # ══════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  FINAL EVAL (2000 sweeps, 3 trials, {len(val_idx)} val instances)")
    print(f"{'='*60}")

    if os.path.exists('experiments/rl_gnn_best.pt'):
        model.load_state_dict(torch.load('experiments/rl_gnn_best.pt', weights_only=True))
    model.eval()

    baselines = {
        'aggressive': {'lambda_visit': 2.0, 'lambda_slot': 0.5,
                       'lambda_capacity': 0.15, 'dist_scale': 2e-4},
        'balanced': {'lambda_visit': 4.0, 'lambda_slot': 1.0,
                     'lambda_capacity': 0.3, 'dist_scale': 1e-4},
        'new_best': {'lambda_visit': 1.5, 'lambda_slot': 0.3,
                     'lambda_capacity': 0.1, 'dist_scale': 3e-4},
    }
    results = {n: [] for n in ['gnn_rl'] + list(baselines)}

    for vi_idx, vi in enumerate(val_idx):
        it = items[vi]
        with torch.no_grad():
            gnn_cfg = model.to_config(model(it['graph'])[0].exp().squeeze())

        for name, cfg in [('gnn_rl', gnn_cfg)] + list(baselines.items()):
            bf = False; bd = 1e9
            for trial in range(3):
                f, d = solve_sqa(cfg, it['dm'], it['demands'], it['vcap'], it['K'],
                                 sweeps=2000, seed=42+trial*17,
                                 depot=it['depot'], customers=it['customers'])
                if f: bf = True; bd = min(bd, d)
            results[name].append({'feasible': bf, 'distance': bd if bf else None})

        if (vi_idx + 1) % 10 == 0:
            gf = sum(1 for x in results['gnn_rl'] if x['feasible'])
            nf = sum(1 for x in results['new_best'] if x['feasible'])
            print(f"  [{vi_idx+1}/{len(val_idx)}] GNN_RL:{gf} NewBest:{nf}")

    print(f"\n{'Method':<16} {'Feas':>6} {'Rate':>7} {'AvgDist':>10}")
    print("-" * 42)
    for n in ['gnn_rl'] + list(baselines):
        r = results[n]
        f = sum(1 for x in r if x['feasible'])
        tot = len(r)
        ds = [x['distance'] for x in r if x['feasible']]
        print(f"  {n:<14} {f:>3}/{tot:<3} {100*f/tot:>5.1f}%  {np.mean(ds) if ds else 0:>9.0f}m")

    print(f"\nTotal: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.0f} min)")

    # Save detailed results
    eval_results = {}
    for n in results:
        r = results[n]
        f = sum(1 for x in r if x['feasible'])
        ds = [x['distance'] for x in r if x['feasible']]
        eval_results[n] = {
            'feas': f, 'total': len(r),
            'rate': f / len(r),
            'avg_dist': float(np.mean(ds)) if ds else None,
        }
    json.dump(eval_results, open('experiments/rl_gnn_eval.json', 'w'), indent=2)
    print(f"Results saved to experiments/rl_gnn_eval.json")


if __name__ == '__main__':
    main()
