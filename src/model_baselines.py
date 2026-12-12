"""Shared GNN skeleton + GCN / GraphSAGE baselines (EXP-005, EXP-006).

All models map a batched RTL graph to log-component powers [switching, internal, leakage];
total power = sum of the three components, i.e. log P_total = logsumexp(outputs). This keeps every
component positive (the plan's ReLU output would produce dead zeros) and lets CircuitNet's
total-only labels supervise the sum while the components stay free until Sprint 3 labels exist.
"""
import _compat  # noqa: F401  (must precede torch_geometric layers)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as seg_softmax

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


class PowerGNN(nn.Module):
    """readout: 'mean' | 'gap' (attention pooling) | 'gap_size' (gap + sum pool + graph-size features)."""

    def __init__(self, readout="mean", dropout=0.2, hid=HID, provenance=False):
        super().__init__()
        self.readout, self.hid, self.prov = readout, hid, provenance
        self.inp = nn.Sequential(nn.Linear(NODE_DIM, hid), nn.BatchNorm1d(hid), nn.ReLU())
        self.convs, self.norms, self.skips = self._build(hid)
        self.drop = dropout
        out_dim = self.conv_out
        self.pool = AttentionPool(out_dim) if readout.startswith("gap") else None
        g_dim = {"mean": out_dim, "gap": out_dim, "gap_size": 2 * out_dim + 7}[readout] + int(provenance)
        self.size_bn = nn.BatchNorm1d(7) if readout == "gap_size" else None
        self.head = nn.Sequential(nn.Linear(g_dim, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 3))

    def _build(self, hid):
        raise NotImplementedError

    def _conv(self, i, h, data, ef):
        return self.convs[i](h, data.edge_index)

    def embed(self, data):
        h = self.inp(data.x)
        ef = edge_features(data.edge_attr)
        for i, (norm, skip) in enumerate(zip(self.norms, self.skips)):
            z = F.relu(norm(self._conv(i, h, data, ef)))
            h = F.dropout(z, self.drop, self.training) + skip(h)
        return h

    def graph_vector(self, h, data):
        n_graphs = int(data.num_graphs)
        if self.readout == "mean":
            return global_mean_pool(h, data.batch, size=n_graphs)
        g = self.pool(h, data.batch, n_graphs)
        if self.readout == "gap":
            return g
        s = slog(global_add_pool(h, data.batch, size=n_graphs))
        return torch.cat([g, s, self.size_bn(slog(data.graph_attr))], dim=1)

    def forward(self, data):
        """Returns [B, 3] log-component powers."""
        g = self.graph_vector(self.embed(data), data)
        if self.prov:   # dataset-provenance flag (base vs AST mutant), same covariate as XGBoost's is_augmented
            g = torch.cat([g, data.is_mutant_proxy.float().view(-1, 1)], dim=1)
        return self.head(g)

    @staticmethod
    def total_log(comp_log):
        return torch.logsumexp(comp_log, dim=1)


class GCN(PowerGNN):
    def _build(self, hid):
        self.conv_out = hid
        return (nn.ModuleList(GCNConv(hid, hid) for _ in range(3)),
                nn.ModuleList(nn.BatchNorm1d(hid) for _ in range(3)),
                nn.ModuleList(nn.Identity() for _ in range(3)))


class GraphSAGE(PowerGNN):
    def _build(self, hid):
        self.conv_out = hid
        return (nn.ModuleList(SAGEConv(hid, hid, aggr="max") for _ in range(3)),
                nn.ModuleList(nn.BatchNorm1d(hid) for _ in range(3)),
                nn.ModuleList(nn.Identity() for _ in range(3)))
