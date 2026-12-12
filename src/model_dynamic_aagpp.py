"""Dynamic Activity-Aware Graph Power Predictor (AAGPP - Sprint 3 / Increment 3).

Ingests unmapped Yosys DFG + dynamic switching activity traces (alpha_v, P1_v).
Uses activity-guided Brody GATv2 attention layers and hybrid MAPE + Pairwise Ranking loss.
"""
import _compat  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import degree, softmax as seg_softmax

NODE_DIM, EDGE_RAW_DIM, EDGE_DIM, HID = 22, 3, 5, 64


def slog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def edge_features(edge_attr):
    """[width, class code, dynamic_toggle] -> [width, one-hot(data, clock, ctrl), dynamic_toggle]."""
    cls = F.one_hot(edge_attr[:, 1].long().clamp(0, 2), 3).float()
    return torch.cat([edge_attr[:, :1], cls, edge_attr[:, 2:3]], dim=1)


class DynamicAttentionPool(nn.Module):
    """Activity-weighted graph pooling: weights nodes by both structural role and dynamic activity."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim + 2, 1) # dim + [alpha, p1]

    def forward(self, h, act, batch, n_graphs):
        # act: [N, 2] (alpha, p1)
        feat = torch.cat([h, act], dim=1)
        a = seg_softmax(self.gate(feat), batch, num_nodes=h.size(0))
        return global_add_pool(a * h, batch, size=n_graphs)


class DynamicAAGPP(nn.Module):
    """Proposed Increment 3 Surrogate: Activity-Aware Graph Power Predictor."""

    def __init__(self, hid=HID, heads=4, dropout=0.15, provenance=True, **kwargs):
        super().__init__()
        self.hid = hid
        self.prov = provenance

        # Dynamic Node Encoder (22 features: includes alpha and P1)
        self.node_enc = nn.Sequential(
            nn.Linear(NODE_DIM, hid),
            nn.LayerNorm(hid),
            nn.LeakyReLU(0.1),
        )

        # Dynamic Edge Encoder
        self.edge_enc = nn.Sequential(
            nn.Linear(EDGE_DIM, hid // 2),
            nn.LayerNorm(hid // 2),
            nn.LeakyReLU(0.1),
        )

        # Activity-Annotated GATv2 Layers
        kw = dict(edge_dim=hid // 2, add_self_loops=True, fill_value="mean", dropout=dropout)
        self.conv1 = GATv2Conv(hid, hid, heads=heads, concat=True, **kw)       # hid -> heads*hid (256)
        self.norm1 = nn.LayerNorm(heads * hid)
        self.skip1 = nn.Linear(hid, heads * hid)

        self.conv2 = GATv2Conv(heads * hid, hid, heads=heads, concat=True, **kw) # 256 -> 256
        self.norm2 = nn.LayerNorm(heads * hid)

        self.conv3 = GATv2Conv(heads * hid, hid, heads=1, concat=False, **kw)    # 256 -> hid (64)
        self.norm3 = nn.LayerNorm(hid)
        self.skip3 = nn.Linear(heads * hid, hid)

        self.drop = nn.Dropout(dropout)

        # Activity-Aware Readout
        self.att_pool = DynamicAttentionPool(hid)

        # Macro descriptor dimension:
        # base_attr(7) + op_counts(13) + deg_stats(4) + depth_stats(2) + dyn_stats(4) = 30
        macro_dim = 30
        self.macro_norm = nn.LayerNorm(macro_dim)

        # Readout dimension:
        # att_pool(64) + mean_pool(64) + max_pool(64) + sum_pool(64) + dyn_activity_pool(64) = 320
        # + macro_dim(30) + provenance(1) = 351
        g_dim = 5 * hid + macro_dim + (1 if provenance else 0)

        self.head = nn.Sequential(
            nn.Linear(g_dim, 192),
            nn.LayerNorm(192),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(96, 3), # [P_switch, P_int, P_leak]
        )

    def extract_dynamic_macros(self, data, alpha, p1, n_graphs):
        # Base attributes
        base_attr = slog(data.graph_attr)

        # Op distribution
        op_counts = global_add_pool(data.x[:, :13], data.batch, size=n_graphs)
        op_log = slog(op_counts)

        # Degree stats
        num_nodes = data.x.size(0)
        row, col = data.edge_index
        out_deg = degree(row, num_nodes=num_nodes, dtype=torch.float32)
        in_deg = degree(col, num_nodes=num_nodes, dtype=torch.float32)
        deg_stats = slog(torch.cat([
            global_max_pool(out_deg.unsqueeze(1), data.batch, size=n_graphs),
            global_mean_pool(out_deg.unsqueeze(1), data.batch, size=n_graphs),
            global_max_pool(in_deg.unsqueeze(1), data.batch, size=n_graphs),
            global_mean_pool(in_deg.unsqueeze(1), data.batch, size=n_graphs),
        ], dim=1))

        # Depth stats
        node_depth = data.node_depth.unsqueeze(1).float() if hasattr(data, 'node_depth') else data.x[:, 16:17]
        depth_stats = slog(torch.cat([
            global_max_pool(node_depth, data.batch, size=n_graphs),
            global_mean_pool(node_depth, data.batch, size=n_graphs),
        ], dim=1))

        # Dynamic activity stats
        total_dyn = global_add_pool(alpha.unsqueeze(1), data.batch, size=n_graphs)
        mean_dyn = global_mean_pool(alpha.unsqueeze(1), data.batch, size=n_graphs)
        max_dyn = global_max_pool(alpha.unsqueeze(1), data.batch, size=n_graphs)
        mean_p1 = global_mean_pool(p1.unsqueeze(1), data.batch, size=n_graphs)
        dyn_stats = slog(torch.cat([total_dyn, mean_dyn, max_dyn, mean_p1], dim=1))

        macros = torch.cat([base_attr, op_log, deg_stats, depth_stats, dyn_stats], dim=1)
        return self.macro_norm(macros)

    def forward(self, data):
        n_graphs = int(data.num_graphs)
        
        # Dynamic activity vectors:
        alpha = data.x[:, 18] # propagated alpha
        p1 = data.x[:, 19]    # propagated P1
        act = torch.stack([alpha, p1], dim=1)

        # Encode nodes and edges
        h = self.node_enc(data.x)
        ef = self.edge_enc(edge_features(data.edge_attr))

        # Layer 1
        h1 = self.conv1(h, data.edge_index, edge_attr=ef)
        h = self.norm1(self.skip1(h) + self.drop(h1))

        # Layer 2
        h2 = self.conv2(h, data.edge_index, edge_attr=ef)
        h = self.norm2(h + self.drop(h2))

        # Layer 3
        h3 = self.conv3(h, data.edge_index, edge_attr=ef)
        h = self.norm3(self.skip3(h) + self.drop(h3))

        # Multi-scale dynamic pooling:
        h_att = self.att_pool(h, act, data.batch, n_graphs)
        h_mean = global_mean_pool(h, data.batch, size=n_graphs)
        h_max = global_max_pool(h, data.batch, size=n_graphs)
        h_sum = slog(global_add_pool(h, data.batch, size=n_graphs))
        
        # Activity-weighted representation: alpha * h
        h_act = slog(global_add_pool(alpha.unsqueeze(1) * h, data.batch, size=n_graphs))

        # Macro features
        macros = self.extract_dynamic_macros(data, alpha, p1, n_graphs)

        parts = [h_att, h_mean, h_max, h_sum, h_act, macros]
        if self.prov:
            parts.append(data.is_mutant_proxy.float().view(-1, 1))

        g = torch.cat(parts, dim=1)
        return self.head(g)

    @staticmethod
    def total_log(comp_log):
        return torch.logsumexp(comp_log, dim=1)


def pairwise_ranking_loss(pred_log, true_y, margin=0.05):
    """Pairwise ranking loss to penalize inversions in architectural exploration."""
    B = pred_log.size(0)
    if B < 2:
        return torch.tensor(0.0, device=pred_log.device)
    # Pairwise differences
    y_diff = true_y.view(-1, 1) - true_y.view(1, -1)
    p_diff = pred_log.view(-1, 1) - pred_log.view(1, -1)
    # Target sign: +1 if y_i > y_j, -1 if y_i < y_j, 0 if equal
    target_sign = torch.sign(y_diff)
    mask = target_sign != 0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred_log.device)
    # Hinge loss on ranking
    rank_loss = F.relu(margin - target_sign * p_diff)
    return rank_loss[mask].mean()

