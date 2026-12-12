"""Where does the GNN MAPE come from? Noise floor, bias, ensembling and calibration on saved checkpoints."""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from exp_log import regression_metrics  # noqa: E402
from graph_dataset import PowerGraphDataset  # noqa: E402
from train_gnn import MODELS, PowerGNN  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402


def preds(ckpt, ds):
    c = torch.load(ckpt, weights_only=False)
    a = c["args"]
    m = MODELS[a["model"]](readout=a["readout"], dropout=a["dropout"], provenance=a.get("provenance", False))
    m.load_state_dict(c["state"])
    m.eval()
    out = []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=64):
            out.append(torch.exp(PowerGNN.total_log(m(b))))
    return torch.cat(out).numpy()


def mape(y, p):
    return float(np.mean(np.abs(y - p) / np.maximum(y, 1e-4)) * 100)


ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="EXP-007")
ap.add_argument("--model", default="gatv2")
a = ap.parse_args()

val, test, train = (PowerGraphDataset(s) for s in ("val", "test", "train"))
yv = np.array([float(g.y) for g in val])
yt = np.array([float(g.y) for g in test])
ck = [os.path.join(ROOT, "models", f"{a.tag}_{a.model}_s{s}.pt") for s in range(3)]
pv = np.stack([preds(c, val) for c in ck])
pt = np.stack([preds(c, test) for c in ck])

print("single seeds test MAPE:", [round(mape(yt, p), 2) for p in pt])
ens_v, ens_t = np.exp(np.log(pv).mean(0)), np.exp(np.log(pt).mean(0))
print(f"geo-mean ensemble: val {mape(yv, ens_v):.2f}  test {mape(yt, ens_t):.2f}  rho {regression_metrics(yt, ens_t)['spearman_rho']:.4f}")
grid = np.linspace(0.5, 1.2, 141)
s = grid[np.argmin([mape(yv, ens_v * g) for g in grid])]
print(f"val-calibrated scale {s:.3f}: test MAPE {mape(yt, ens_t * s):.2f}   (median pred/true on test {np.median(ens_t / yt):.3f})")

# noise floor: predict each test design with the median label of its train siblings (same base RTL graph)
num = lambda d: d.split("_")[0]
sib = {}
for g in train:
    sib.setdefault(num(g.design_id), []).append(float(g.y))
hit = [(float(g.y), np.median(sib[num(g.design_id)])) for g in test if num(g.design_id) in sib]
y_, p_ = map(np.array, zip(*hit))
print(f"sibling-median oracle (graph-identical designs): {len(hit)}/{len(test)} test designs, MAPE {mape(y_, p_):.2f}")
mut = np.array([int(g.is_mutant_proxy) for g in test]).astype(bool)
print(f"GNN ensemble MAPE: base {mape(yt[~mut], ens_t[~mut]):.2f}  mutants {mape(yt[mut], ens_t[mut]):.2f}")
for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 30), (30, 1e9)):
    k = (yt >= lo) & (yt < hi)
    print(f"  power {lo}-{hi} mW: n={k.sum():3d} MAPE {mape(yt[k], ens_t[k]):6.1f}  median pred/true {np.median(ens_t[k] / yt[k]):.2f}")
