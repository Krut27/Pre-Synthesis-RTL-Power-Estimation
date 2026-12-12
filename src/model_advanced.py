"""Enhanced GNN architecture with Super-Linear Rent's Scaling and Gate Complexity (EXP-010P).

Key physical improvements:
1. Multi-scale graph readout: Cat([AttentionPool, global_mean_pool, global_max_pool, slog(global_add_pool)]).
2. Rent's Interconnect Wirelength Scaling proxy: L_wire = N^1.18 * k_avg^0.5 to eliminate large-circuit downward bias.
3. Equivalent Gate Complexity: converts unmapped coarse AST operators into equivalent transistor counts.
4. Edge-aware message passing with residual connections and layer normalization.
5. Outlier-robust Huber Relative Loss.
"""
try:
    import _compat  # noqa: F401
except ImportError:
    from src import _compat  # noqa: F401

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import degree, softmax as seg_softmax

NODE_DIM, EDGE_RAW_DIM, EDGE_DIM, HID = 22, 3, 5, 64


def edge_features(edge_attr):
    """[width, class code, toggle] -> [width, one-hot(data, clock, ctrl), toggle]."""
    cls = F.one_hot(edge_attr[:, 1].long().clamp(0, 2), 3).float()
    return torch.cat([edge_attr[:, :1], cls, edge_attr[:, 2:3]], dim=1)


def slog(x):
    return torch.sign(x) * torch.log1p(x.abs())


class AttentionPool(nn.Module):
    """g = sum_v softmax_v(w^T h_v) * h_v  (per graph)."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, 1)

    def forward(self, h, batch, n_graphs):
        a = seg_softmax(self.gate(h), batch, num_nodes=h.size(0))
        return global_add_pool(a * h, batch, size=n_graphs)


class EdgeAwareConv(MessagePassing):
    """Message passing with node and edge feature fusion."""

    def __init__(self, in_dim, out_dim, edge_dim=EDGE_DIM):
        super().__init__(aggr="max")
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_dim + edge_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(in_dim + out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.1),
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        return self.msg_mlp(torch.cat([x_j, edge_attr], dim=1))

    def update(self, aggr_out, x):
        return self.node_mlp(torch.cat([x, aggr_out], dim=1))


class AdvancedPowerGNN(nn.Module):
    """Enhanced Multi-Scale Edge-Aware GNN with Rent's Wirelength Scaling."""

    def __init__(self, readout="multi_scale", hid=HID, num_layers=3, dropout=0.15, provenance=True, **kwargs):
        super().__init__()
        self.readout = readout
        self.hid = hid
        self.num_layers = num_layers
        self.prov = provenance

        # Node & Edge Input projections
        self.node_enc = nn.Sequential(
            nn.Linear(NODE_DIM, hid),
            nn.LayerNorm(hid),
            nn.LeakyReLU(0.1),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(EDGE_DIM, hid // 2),
            nn.LayerNorm(hid // 2),
            nn.LeakyReLU(0.1),
        )

        # Message Passing Layers with Residuals
        self.convs = nn.ModuleList([
            EdgeAwareConv(hid, hid, edge_dim=hid // 2) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)

        # Multi-scale Readout
        self.att_pool = AttentionPool(hid)

        # Macro dimensions: base_attr(7) + op_counts(13) + deg_stats(4) + depth_stats(2) + phys_stats(3) = 29
        macro_dim = 29
        g_dim = 4 * hid + macro_dim + (1 if provenance else 0)

        self.macro_norm = nn.LayerNorm(macro_dim)

        self.head = nn.Sequential(
            nn.Linear(g_dim, 192),
            nn.LayerNorm(192),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(96, 3),
        )

    def compute_macro_features(self, data, n_graphs):
        """Extract rich graph macro features directly from PyG data batch."""
        # 1. Base graph_attr: [B, 7]
        base_attr = slog(data.graph_attr)

        # 2. Op distribution: [B, 13]
        op_one_hot = data.x[:, :13]
        op_counts = global_add_pool(op_one_hot, data.batch, size=n_graphs)
        op_log = slog(op_counts)

        # 3. Fanin / Fanout stats:
        num_nodes = data.x.size(0)
        row, col = data.edge_index
        out_deg = degree(row, num_nodes=num_nodes, dtype=torch.float32)
        in_deg = degree(col, num_nodes=num_nodes, dtype=torch.float32)

        max_out = global_max_pool(out_deg.unsqueeze(1), data.batch, size=n_graphs)
        mean_out = global_mean_pool(out_deg.unsqueeze(1), data.batch, size=n_graphs)
        max_in = global_max_pool(in_deg.unsqueeze(1), data.batch, size=n_graphs)
        mean_in = global_mean_pool(in_deg.unsqueeze(1), data.batch, size=n_graphs)
        deg_stats = slog(torch.cat([max_out, mean_out, max_in, mean_in], dim=1))

        # 4. Depth stats:
        node_depth = data.node_depth.unsqueeze(1).float() if hasattr(data, 'node_depth') else data.x[:, 16:17]
        max_depth = global_max_pool(node_depth, data.batch, size=n_graphs)
        mean_depth = global_mean_pool(node_depth, data.batch, size=n_graphs)
        depth_stats = slog(torch.cat([max_depth, mean_depth], dim=1))

        # 5. Physical Rent's Interconnect Scaling & Equivalent Gate Complexity:
        n_cells = data.graph_attr[:, 0:1] # [B, 1]
        rent_wire = slog(torch.pow(n_cells.clamp_min(1.0), 1.18) * torch.sqrt(mean_out.clamp_min(1.0)))

        # Equivalent cell weights matching OP_TYPES:
        # [ADD, SUB, MUL, MUX, DFF, AND, OR, XOR, NOT, SHIFT, CMP, BUF, OTHER]
        weights = torch.tensor([4.0, 4.0, 10.0, 3.0, 6.0, 1.0, 1.0, 1.0, 0.5, 2.0, 2.0, 1.0, 1.0],
                               device=data.x.device).view(1, 13)
        equiv_cells = slog((op_counts * weights).sum(dim=1, keepdim=True))

        if hasattr(data, 'dyn_power_proxy') and data.dyn_power_proxy is not None and data.dyn_power_proxy.numel() == n_graphs:
            dyn_proxy = slog(data.dyn_power_proxy.view(n_graphs, 1))
        else:
            alpha_v = data.x[:, 18] if data.x.size(1) > 18 else torch.full((num_nodes,), 0.1, device=data.x.device)
            dyn_proxy = slog(global_add_pool(alpha_v.unsqueeze(1), data.batch, size=n_graphs))

        phys_stats = torch.cat([rent_wire, equiv_cells, dyn_proxy], dim=1)

        macros = torch.cat([base_attr, op_log, deg_stats, depth_stats, phys_stats], dim=1)
        return self.macro_norm(macros)

    def forward(self, data):
        n_graphs = int(data.num_graphs)
        h = self.node_enc(data.x)
        ef = self.edge_enc(edge_features(data.edge_attr))

        # Iterative message passing with residual connections
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, data.edge_index, ef)
            h = norm(h + self.drop(h_new))

        # Multi-scale pooling
        h_att = self.att_pool(h, data.batch, n_graphs)
        h_mean = global_mean_pool(h, data.batch, size=n_graphs)
        h_max = global_max_pool(h, data.batch, size=n_graphs)
        h_sum = slog(global_add_pool(h, data.batch, size=n_graphs))

        # Macro features
        macros = self.compute_macro_features(data, n_graphs)

        parts = [h_att, h_mean, h_max, h_sum, macros]
        if self.prov:
            prov = data.is_mutant_proxy.float().view(-1, 1)
            parts.append(prov)

        g = torch.cat(parts, dim=1)
        return self.head(g)

    @staticmethod
    def total_log(comp_log):
        return torch.logsumexp(comp_log, dim=1)
