"""Feasibility check for Module 2: how much power signal do pooled graph features carry?

Fits XGBoost on size/width-aware aggregates of each graph (a rough ceiling proxy for a GNN
with a size read-out) and prints Spearman of the single aggregates. No GNN is trained here.
"""
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from xgboost import XGBRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import yosys_to_pyg as Y  # noqa: E402
from graph_dataset import PowerGraphDataset  # noqa: E402


def agg(g):
    op, w = g.node_op.numpy(), g.node_width.numpy().astype(float)
    cnt = np.bincount(op, minlength=Y.N_OPS)
    wsum = np.bincount(op, weights=w, minlength=Y.N_OPS)
    return np.concatenate([cnt, wsum, g.graph_attr.numpy().ravel(), [np.log1p(g.num_nodes)]])


def load(split, base_only=False):
    ds = PowerGraphDataset(split, base_only=base_only)
    X = np.stack([agg(g) for g in ds])
    y = np.array([float(g.y) for g in ds])
    return X, y


def mape(y, p):
    return float(np.mean(np.abs(y - p) / np.maximum(y, 1e-4)) * 100)


names = [f"cnt_{o}" for o in Y.OP_TYPES] + [f"wsum_{o}" for o in Y.OP_TYPES] + Y.GRAPH_ATTR_NAMES + ["log_nodes"]
for base_only in (False, True):
    Xtr, ytr = load("train", base_only)
    Xte, yte = load("test", base_only)
    print(f"\n=== base_only={base_only}: train {len(ytr)}, test {len(yte)}")
    if not base_only:
        top = sorted(((abs(spearmanr(Xtr[:, i], ytr)[0]), n) for i, n in enumerate(names) if Xtr[:, i].std() > 0), reverse=True)[:6]
        print("top single-feature |Spearman| on train:", [(n, round(r, 3)) for r, n in top])
    m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=0)
    m.fit(Xtr, np.log(ytr))
    p = np.exp(m.predict(Xte))
    print(f"XGBoost on pooled graph aggregates: MAPE {mape(yte, p):.1f}%  Spearman {spearmanr(yte, p)[0]:.3f}")
