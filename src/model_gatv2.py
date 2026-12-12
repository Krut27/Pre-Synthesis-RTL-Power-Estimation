"""Brody GATv2 with edge-feature injection (EXP-007).

e(u,v) = a^T LeakyReLU(W1 h_u + W2 h_v + We e_uv), softmax over each node's in-neighbours.
Layout follows TECHNICAL_SPECIFICATIONS 3.5: 64 -> (64 x 4 heads = 256) -> 256 -> 64, residuals.
Register feedback already yields real self-loops, so PyG's added self-loops use fill_value='mean'.
"""
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

from model_baselines import EDGE_DIM, HID, PowerGNN


class GATv2Net(PowerGNN):
    def _build(self, hid):
        kw = dict(edge_dim=EDGE_DIM, add_self_loops=True, fill_value="mean", dropout=0.1)
        self.conv_out = hid
        convs = nn.ModuleList([
            GATv2Conv(hid, hid, heads=4, concat=True, **kw),          # 64  -> 256
            GATv2Conv(4 * hid, hid, heads=4, concat=True, **kw),      # 256 -> 256
            GATv2Conv(4 * hid, hid, heads=1, concat=False, **kw),     # 256 -> 64
        ])
        norms = nn.ModuleList([nn.BatchNorm1d(4 * hid), nn.BatchNorm1d(4 * hid), nn.BatchNorm1d(hid)])
        skips = nn.ModuleList([nn.Linear(hid, 4 * hid), nn.Identity(), nn.Linear(4 * hid, hid)])
        return convs, norms, skips

    def _conv(self, i, h, data, ef):
        return self.convs[i](h, data.edge_index, edge_attr=ef)
