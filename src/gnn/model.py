"""
GNN models for CVRP on road networks.

Two architectures:

1. PenaltyGNN (QuAnt-style): Takes the road graph, outputs learned penalty
   weights (lambdas) for QUBO construction. The QUBO is then solved by SA/SQA.

2. AssignmentGNN (PI-GNN-style): Directly outputs soft assignment probabilities
   p[i,k,t] for each customer-vehicle-step triple. Trained unsupervised by
   minimizing the relaxed QUBO loss.

Both use the real road network topology (not a complete graph).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, global_mean_pool
from torch_geometric.data import Data
from typing import Optional


class PenaltyGNN(nn.Module):
    """
    GNN that predicts QUBO penalty weights from graph structure.

    Input: Road network graph with node features (degree, centrality, coords)
           and edge features (distance, speed limit).
    Output: Penalty weights [lambda_visit, lambda_slot, lambda_capacity, dist_scale]
            plus per-node importance scores.

    Architecture: 3-layer GraphSAGE -> global pooling -> MLP -> penalties
    """

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 64,
        n_penalties: int = 4,
        conv_type: str = 'sage',
    ):
        super().__init__()

        # Select conv type
        Conv = {'gcn': GCNConv, 'sage': SAGEConv, 'gat': GATConv}[conv_type]

        self.conv1 = Conv(in_channels, hidden_channels)
        self.conv2 = Conv(hidden_channels, hidden_channels)
        self.conv3 = Conv(hidden_channels, hidden_channels)

        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)

        # Global penalty predictor
        self.penalty_head = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Linear(32, n_penalties),
            nn.Softplus(),  # penalties must be positive
        )

        # Per-node importance (for customer selection / weighting)
        self.node_head = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            data: PyG Data with x, edge_index, batch

        Returns:
            penalties: (batch_size, n_penalties) - predicted lambda values
            node_scores: (num_nodes, 1) - per-node importance
        """
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Message passing
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.dropout(x, p=0.1, training=self.training)

        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = F.dropout(x, p=0.1, training=self.training)

        x = F.relu(self.bn3(self.conv3(x, edge_index)))

        # Node-level output
        node_scores = self.node_head(x)

        # Graph-level output
        graph_emb = global_mean_pool(x, batch)
        penalties = self.penalty_head(graph_emb)

        return penalties, node_scores


class AssignmentGNN(nn.Module):
    """
    PI-GNN style: directly predict soft customer-vehicle-step assignments.

    Input: Road network subgraph (customers + depot + neighborhood)
    Output: Soft assignment p[i,k,t] in [0,1] for each customer

    Trained unsupervised: loss = relaxed QUBO energy x^T Q x
    where x is replaced by the continuous probabilities p.

    Architecture:
      - 3-layer GCN on the road network
      - Per-customer MLP maps node embedding -> (K*T) logits -> sigmoid
    """

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 64,
        K: int = 3,
        T: int = 8,
    ):
        super().__init__()
        self.K = K
        self.T = T

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)

        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        # Maps node embedding -> K*T assignment logits
        self.assign_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, K * T),
        )

    def forward(self, data: Data, customer_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            data: PyG Data with x, edge_index
            customer_mask: boolean mask of which nodes are customers

        Returns:
            p: (N_customers, K*T) soft assignments in [0,1]
        """
        x, edge_index = data.x, data.edge_index

        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = self.conv3(x, edge_index)

        # Extract customer embeddings
        customer_emb = x[customer_mask]  # (N_customers, hidden)

        # Predict assignments
        logits = self.assign_head(customer_emb)  # (N_customers, K*T)
        p = torch.sigmoid(logits)

        return p

    def compute_qubo_loss(self, p: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        """
        Relaxed QUBO loss: p^T Q p where p is the flattened soft assignment.
        """
        # p shape: (N_customers, K*T) -> flatten to (N*K*T,)
        p_flat = p.reshape(-1)
        return p_flat @ Q @ p_flat


def graph_to_pyg(G_nx, customer_nodes: list, depot_node: int) -> tuple[Data, dict]:
    """
    Convert NetworkX graph to PyG Data object with node features.

    Node features:
      - degree (normalized)
      - in_degree, out_degree
      - is_customer (binary)
      - is_depot (binary)
      - demand (if customer, else 0)
      - lat, lon (normalized)

    Returns: (Data, node_id_map: nx_node -> pyg_index)
    """
    # Build node mapping
    nodes = list(G_nx.nodes())
    node_map = {n: i for i, n in enumerate(nodes)}

    n = len(nodes)
    customer_set = set(customer_nodes)

    # Node features
    features = []
    for node in nodes:
        data = G_nx.nodes[node]
        deg = G_nx.degree(node)
        in_deg = G_nx.in_degree(node) if G_nx.is_directed() else deg
        out_deg = G_nx.out_degree(node) if G_nx.is_directed() else deg

        is_cust = 1.0 if node in customer_set else 0.0
        is_dep = 1.0 if node == depot_node else 0.0
        lat = float(data.get('y', 0))
        lon = float(data.get('x', 0))

        features.append([
            deg / 10.0,  # normalized degree
            in_deg / 10.0,
            out_deg / 10.0,
            is_cust,
            is_dep,
            0.0,  # demand placeholder
            lat / 90.0,  # rough normalization
            lon / 180.0,
        ])

    x = torch.tensor(features, dtype=torch.float32)

    # Edge index
    src, dst = [], []
    for u, v in G_nx.edges():
        if u in node_map and v in node_map:
            src.append(node_map[u])
            dst.append(node_map[v])

    edge_index = torch.tensor([src, dst], dtype=torch.long)

    data = Data(x=x, edge_index=edge_index)
    return data, node_map
