"""Train / evaluate the GNN zoo on the RTL graph dataset and log to experiments.csv.

    python src/train_gnn.py --model gcn   --readout mean     --exp-id EXP-005
    python src/train_gnn.py --model sage  --readout mean     --exp-id EXP-006
    python src/train_gnn.py --model gatv2 --readout gap_size --exp-id EXP-007
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_log import ROOT, log_run, regression_metrics  # noqa: E402
from graph_dataset import make_loaders  # noqa: E402
from model_baselines import GCN, GraphSAGE, PowerGNN  # noqa: E402
from model_gatv2 import GATv2Net  # noqa: E402
from model_advanced import AdvancedPowerGNN  # noqa: E402

MODELS = {"gcn": GCN, "sage": GraphSAGE, "gatv2": GATv2Net, "advanced": AdvancedPowerGNN}
NAMES = {"gcn": "GCN Baseline", "sage": "GraphSAGE (max-aggr)", "gatv2": "Static GATv2", "advanced": "Multi-Scale Edge-GNN"}


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for b in loader:
        ps.append(torch.exp(PowerGNN.total_log(model(b))))
        ys.append(b.y.view(-1))
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.no_grad()
def latency_ms(model, dataset, n=200):
    from torch_geometric.data import Batch
    model.eval()
    gs = [Batch.from_data_list([dataset[i]]) for i in range(min(n, len(dataset)))]
    model(gs[0])
    t = time.perf_counter()
    for g in gs:
        model(g)
    return (time.perf_counter() - t) / len(gs) * 1e3


def run_seed(args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sets, loaders = make_loaders(args.batch_size, base_only=args.base_only, seed=seed)
    model = MODELS[args.model](readout=args.readout, dropout=args.dropout, provenance=args.provenance)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state, bad = (1e9, -1), None, 0
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for b in loaders["train"]:
            opt.zero_grad()
            tl, y = PowerGNN.total_log(model(b)), b.y.view(-1).clamp_min(1e-4)
            loss = F.l1_loss(tl, torch.log(y))
            if args.mape_weight:   # MAPE-aligned term (spec 4.1); clipped so outliers cannot dominate
                loss = loss + args.mape_weight * ((torch.exp(tl.clamp(max=9)) - y).abs() / y).clamp(max=3).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * b.num_graphs
        sched.step()
        yv, pv = predict(model, loaders["val"])
        m = regression_metrics(yv, pv)
        if m["mape"] < best[0]:
            best, best_state, bad = (m["mape"], ep), copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f"  seed {seed} ep {ep:3d} train_L1(log) {tot / len(sets['train']):.4f} "
                  f"val MAPE {m['mape']:.1f}% rho {m['spearman_rho']:.3f}", flush=True)
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    yt, pt = predict(model, loaders["test"])
    mt = regression_metrics(yt, pt)
    mt["best_epoch"], mt["val_mape"] = best[1], best[0]
    mt["latency_ms"] = latency_ms(model, sets["test"])
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    torch.save({"state": best_state, "args": vars(args), "seed": seed},
               os.path.join(ROOT, "models", f"{args.tag or args.exp_id}_{args.model}_s{seed}.pt"))
    return mt, len(sets["train"]), len(sets["test"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--readout", choices=["mean", "gap", "gap_size", "multi_scale"], default="mean")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--tag", help="checkpoint prefix (defaults to exp-id)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--mape-weight", type=float, default=0.0)
    ap.add_argument("--provenance", action="store_true", help="feed the base/mutant flag to the head")
    ap.add_argument("--notes", default="")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    res = []
    for s in args.seeds:
        t0 = time.time()
        m, ntr, nte = run_seed(args, s)
        print(f"seed {s}: test MAPE {m['mape']:.2f}% rho {m['spearman_rho']:.4f} "
              f"(best ep {m['best_epoch']}, {time.time() - t0:.0f}s, {m['latency_ms']:.2f} ms/graph)", flush=True)
        res.append(m)
    mean = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    std = {k: float(np.std([r[k] for r in res])) for k in res[0]}
    print(f"\n{args.exp_id} {args.model}/{args.readout} over seeds {args.seeds}: "
          f"MAPE {mean['mape']:.2f}±{std['mape']:.2f}  rho {mean['spearman_rho']:.4f}±{std['spearman_rho']:.4f}  "
          f"MAE {mean['mae']:.3f} mW  latency {mean['latency_ms']:.2f} ms")
    with open(os.path.join(ROOT, "models", f"{args.tag or args.exp_id}_summary.json"), "w") as f:
        json.dump({"args": vars(args), "mean": mean, "std": std, "runs": res}, f, indent=2)
    if not args.no_log:
        feats = f"Yosys DFG (vectorless), readout={args.readout}" + (", base-only" if args.base_only else "") + (", +provenance flag" if args.provenance else "")
        note = (f"mean of {len(res)} seeds (MAPE std {std['mape']:.2f}, rho std {std['spearman_rho']:.4f}); "
                f"epochs<={args.epochs}; log-L1 loss; {args.notes}").strip()
        log_run(args.exp_id, NAMES[args.model], "Increment 2", "CircuitNet 3.0 / DFG", ntr, nte, feats, mean,
                mean["latency_ms"], note)


if __name__ == "__main__":
    main()
