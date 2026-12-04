"""Graph Neural Network and Tabular Baseline models with strict split isolation.

Supports:
- MLPBaseline (tabular node features only, ignoring graph edges)
- GCNModel (2-layer GCNConv / pure PyTorch normalized adjacency fallback)
- GraphSAGEModel (2-layer SAGEConv)
- ResidualGraphSAGE (gated ego-neighbor residual SAGEConv + LayerNorm)
- GATModel (2-layer GATConv)
- FocalCrossEntropyLoss (optional focal loss for extreme class imbalance)

Validation PR-AUC is used to select the best checkpoint; test_mask is never
accessed during training, scaling, or model selection.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from motif_gnn_aml.config import (
    GNN_DROPOUT,
    GNN_EPOCHS,
    GNN_HIDDEN_DIM,
    GNN_LR,
    GNN_WEIGHT_DECAY,
    RANDOM_SEED,
)


class MLPBaseline(nn.Module):
    """Tabular-only 2-layer MLP baseline (ignores graph topology)."""

    def __init__(self, in_dim: int, hidden_dim: int = GNN_HIDDEN_DIM, out_dim: int = 2, dropout: float = GNN_DROPOUT):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = self.dropout(h)
        return self.fc2(h)


class PurePyTorchGCN(nn.Module):
    """Pure PyTorch 2-layer GCN fallback using sparse normalized adjacency."""

    def __init__(self, in_dim: int, hidden_dim: int = GNN_HIDDEN_DIM, out_dim: int = 2, dropout: float = GNN_DROPOUT):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        h = torch.sparse.mm(norm_adj, x)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        h = torch.sparse.mm(norm_adj, h)
        return self.fc2(h)


class FocalCrossEntropyLoss(nn.Module):
    """Focal loss for extreme class imbalance in AML transaction graphs."""

    def __init__(
        self,
        alpha: float | torch.Tensor = 0.75,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_l = targets.long().view(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(1, targets_l.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp(min=1e-7, max=1.0)
        alpha = self.alpha.to(logits.device)
        if alpha.numel() == 1:
            alpha_t = alpha * targets_l.float() + (1.0 - alpha) * (1.0 - targets_l.float())
        else:
            alpha_t = alpha[targets_l]
        loss = -alpha_t * (1.0 - pt).pow(self.gamma) * log_pt
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class GatedSAGEBlock(nn.Module):
    """SAGEConv + LayerNorm + learned ego/neighbor gated residual block."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = GNN_DROPOUT):
        super().__init__()
        from torch_geometric.nn import SAGEConv

        self.conv = SAGEConv(in_dim, out_dim, aggr="mean", normalize=False)
        self.norm = nn.LayerNorm(out_dim)
        self.gate = nn.Linear(2 * out_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h_neigh = self.conv(x, edge_index)
        h_ego = self.skip(x)
        g = torch.sigmoid(self.gate(torch.cat([h_ego, h_neigh], dim=-1)))
        h = g * h_neigh + (1.0 - g) * h_ego
        h = F.relu(self.norm(h))
        return self.dropout(h)


class ResidualGraphSAGE(nn.Module):
    """Residual GraphSAGE with LayerNorm and ego-neighbor gating (2-class logits)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = GNN_HIDDEN_DIM,
        num_layers: int = 2,
        dropout: float = GNN_DROPOUT,
        out_dim: int = 2,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [GatedSAGEBlock(hidden_dim, hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.dropout(F.relu(self.in_proj(x)))
        for block in self.blocks:
            h = block(h, edge_index)
        return self.head(h)


def _build_sparse_norm_adj(num_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    """Build symmetric normalized sparse adjacency matrix D^{-1/2} (A + I) D^{-1/2}."""
    if edge_index.numel() > 0:
        src, dst = edge_index[0], edge_index[1]
        sym_src = torch.cat([src, dst, torch.arange(num_nodes, dtype=torch.long)])
        sym_dst = torch.cat([dst, src, torch.arange(num_nodes, dtype=torch.long)])
    else:
        idx = torch.arange(num_nodes, dtype=torch.long)
        sym_src, sym_dst = idx, idx

    indices = torch.stack([sym_src, sym_dst], dim=0)
    values = torch.ones(indices.shape[1], dtype=torch.float32)
    adj = torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_nodes)).coalesce()

    deg = torch.sparse.sum(adj, dim=1).to_dense().clamp(min=1.0)
    deg_inv_sqrt = deg.pow(-0.5)
    row, col = adj.indices()
    norm_vals = deg_inv_sqrt[row] * adj.values() * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(adj.indices(), norm_vals, size=(num_nodes, num_nodes)).coalesce()


def _create_model(
    arch: str,
    in_dim: int,
    hidden_dim: int,
    dropout: float,
) -> tuple[nn.Module, str]:
    """Instantiate requested architecture using PyTorch Geometric when available."""
    arch_l = arch.lower()
    if arch_l == "mlp":
        return MLPBaseline(in_dim, hidden_dim, 2, dropout), "MLP (Tabular Baseline)"

    try:
        from torch_geometric.nn import GATConv, GCNConv, SAGEConv

        if arch_l == "res_graphsage":
            return (
                ResidualGraphSAGE(in_dim, hidden_dim, num_layers=2, dropout=dropout, out_dim=2),
                "ResidualGraphSAGE (PyG Gated SAGEConv)",
            )

        if arch_l == "graphsage":
            class PyGGraphSAGE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv1 = SAGEConv(in_dim, hidden_dim)
                    self.conv2 = SAGEConv(hidden_dim, 2)
                    self.drop = nn.Dropout(dropout)

                def forward(self, x, edge_index):
                    h = F.relu(self.conv1(x, edge_index))
                    h = self.drop(h)
                    return self.conv2(h, edge_index)

            return PyGGraphSAGE(), "GraphSAGE (PyG SAGEConv)"

        if arch_l == "gcn":
            class PyGGCN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv1 = GCNConv(in_dim, hidden_dim)
                    self.conv2 = GCNConv(hidden_dim, 2)
                    self.drop = nn.Dropout(dropout)

                def forward(self, x, edge_index):
                    h = F.relu(self.conv1(x, edge_index))
                    h = self.drop(h)
                    return self.conv2(h, edge_index)

            return PyGGCN(), "GCN (PyG GCNConv)"

        if arch_l == "gat":
            heads = 4
            head_dim = max(4, hidden_dim // heads)

            class PyGGAT(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv1 = GATConv(in_dim, head_dim, heads=heads, dropout=dropout)
                    self.conv2 = GATConv(head_dim * heads, 2, heads=1, concat=False, dropout=dropout)
                    self.drop = nn.Dropout(dropout)

                def forward(self, x, edge_index):
                    h = F.elu(self.conv1(x, edge_index))
                    h = self.drop(h)
                    return self.conv2(h, edge_index)

            return PyGGAT(), "GAT (PyG GATConv)"
    except ImportError:
        pass

    return PurePyTorchGCN(in_dim, hidden_dim, 2, dropout), "GCN (Pure PyTorch Fallback)"


def train_and_evaluate_model(
    x_scaled: np.ndarray,
    y: np.ndarray,
    edge_index: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    arch: str = "graphsage",
    hidden_dim: int = GNN_HIDDEN_DIM,
    epochs: int = GNN_EPOCHS,
    lr: float = GNN_LR,
    weight_decay: float = GNN_WEIGHT_DECAY,
    dropout: float = GNN_DROPOUT,
    seed: int = RANDOM_SEED,
    max_pos_weight: float = 10.0,
    val_every: int = 5,
    loss_type: str = "ce",
) -> tuple[np.ndarray, dict]:
    """Train a node classifier using train_mask and select best epoch on val_mask PR-AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    edge_tensor = torch.tensor(edge_index, dtype=torch.long)
    train_t = torch.tensor(train_mask, dtype=torch.bool)
    val_t = torch.tensor(val_mask, dtype=torch.bool)

    model, model_name = _create_model(arch, x_scaled.shape[1], hidden_dim, dropout)
    graph_input = (
        _build_sparse_norm_adj(x_scaled.shape[0], edge_tensor)
        if isinstance(model, PurePyTorchGCN)
        else edge_tensor
    )

    n_pos = int((y_tensor[train_t] == 1).sum().item())
    n_neg = int((y_tensor[train_t] == 0).sum().item())
    pos_weight = min(max_pos_weight, float(n_neg) / max(1, n_pos))
    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = (
        FocalCrossEntropyLoss(alpha=class_weights, gamma=2.0)
        if loss_type.lower() == "focal"
        else None
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    final_loss = 0.0

    has_val_pos = bool(np.any(y[val_mask] == 1)) if np.any(val_mask) else False

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_tensor, graph_input)
        if criterion is not None:
            loss = criterion(logits[train_t], y_tensor[train_t])
        else:
            loss = F.cross_entropy(logits[train_t], y_tensor[train_t], weight=class_weights)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

        if np.any(val_mask) and (epoch % val_every == 0 or epoch == epochs):
            model.eval()
            with torch.no_grad():
                val_logits = model(x_tensor, graph_input)[val_t]
                val_probs = F.softmax(val_logits, dim=1)[:, 1].numpy()
            if has_val_pos:
                val_metric = float(average_precision_score(y[val_mask], val_probs))
            else:
                val_metric = -float(F.cross_entropy(val_logits, y_tensor[val_t]).item())

            if val_metric > best_val_pr_auc:
                best_val_pr_auc = val_metric
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        all_logits = model(x_tensor, graph_input)
        probs = F.softmax(all_logits, dim=1)[:, 1].numpy()

    details = {
        "model_architecture": model_name,
        "arch": arch,
        "final_loss": round(final_loss, 4),
        "best_epoch": best_epoch if best_epoch > 0 else epochs,
        "best_val_pr_auc": round(max(0.0, best_val_pr_auc), 4) if has_val_pos else None,
        "epochs": epochs,
    }
    return probs, details
