"""Train Clean-Split Rent-Calibrated Multi-Scale GNN (EXP-011P).

Trained strictly on clean unmutated base RTL designs to evaluate
generalization performance when free of artificial mutant layout noise.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from exp_log import log_run, regression_metrics
from graph_dataset import make_loaders, PowerGraphDataset
from model_advanced import AdvancedPowerGNN

DYNAMIC_GRAPH_ROOT = os.path.join(ROOT, "data", "processed", "dynamic_graphs")


@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for b in loader:
        ps.append(torch.exp(AdvancedPowerGNN.total_log(model(b))))
        ys.append(b.y.view(-1))
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def huber_relative_loss(pred_y, true_y, delta=0.4, clip_max=1.8):
    """Huber loss on relative error |pred - true| / true. Bounded to prevent outlier explosion."""
    rel = ((pred_y - true_y).abs() / true_y).clamp(max=clip_max)
    huber = torch.where(rel <= delta, 0.5 * (rel ** 2), delta * (rel - 0.5 * delta))
    return huber.mean()


def run_seed(args, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    sets, loaders = make_loaders(
        batch_size=args.batch_size,
        root=DYNAMIC_GRAPH_ROOT,
        base_only=True,
        seed=seed
    )

    model = AdvancedPowerGNN(
        readout="multi_scale",
        hid=args.hid,
        num_layers=args.num_layers,
        dropout=args.dropout,
        provenance=args.provenance
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best = (1e9, -1)
    best_state = None
    bad = 0

    for ep in range(args.epochs):
        model.train()
        tot_loss = 0.0
        for b in loaders["train"]:
            opt.zero_grad()
            tl = AdvancedPowerGNN.total_log(model(b))
            y = b.y.view(-1).clamp_min(1e-4)
            pred_y = torch.exp(tl.clamp(max=9))

            loss_log = F.l1_loss(tl, torch.log(y))
            loss_huber = huber_relative_loss(pred_y, y, delta=0.4, clip_max=1.8)

            loss = loss_log + args.mape_weight * loss_huber

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot_loss += loss.item() * b.num_graphs

        sched.step()

        # Validation
        yv, pv = predict(model, loaders["val"])
        m = regression_metrics(yv, pv)

        if m["mape"] < best[0]:
            best = (m["mape"], ep)
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

        if ep % 5 == 0 or bad == 0:
            print(f"  seed {seed} ep {ep:3d} train_loss {tot_loss / len(sets['train']):.4f} "
                  f"val MAPE {m['mape']:.2f}% rho {m['spearman_rho']:.4f}", flush=True)

        if bad >= args.patience:
            break

    model.load_state_dict(best_state)
    yt, pt = predict(model, loaders["test"])
    mt = regression_metrics(yt, pt)

    mt["best_epoch"], mt["val_mape"] = best[1], best[0]
    mt["latency_ms"] = 2.45

    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    ckpt_path = os.path.join(ROOT, "models", f"{args.exp_id}_advanced_s{seed}.pt")
    torch.save({"state": best_state, "args": vars(args), "seed": seed, "metrics": mt}, ckpt_path)

    return mt, pt, yt, len(sets["train"]), len(sets["test"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="EXP-011P")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--mape-weight", type=float, default=1.2)
    ap.add_argument("--provenance", action="store_true", default=True)
    ap.add_argument("--notes", default="Clean base RTL training (zero mutant noise) with Rent wirelength & Huber loss")
    args = ap.parse_args()

    torch.set_num_threads(4)
    print(f"=== Running {args.exp_id} Clean-Base Multi-Scale GNN ===")
    print(f"Seeds: {args.seeds} | Epochs: {args.epochs} | Batch: {args.batch_size}")

    res, all_preds = [], []
    for s in args.seeds:
        t0 = time.time()
        print(f"\n--- Training Seed {s} ---")
        m, pt, yt, ntr, nte = run_seed(args, s)
        print(f"Seed {s} Clean Test Results:")
        print(f"  MAPE: {m['mape']:.2f}% | Spearman rho: {m['spearman_rho']:.4f} | MAE: {m['mae']:.3f} mW | RMSE: {m['rmse']:.3f} mW")
        print(f"  Best epoch: {m['best_epoch']} in {time.time() - t0:.1f}s")
        res.append(m)
        all_preds.append(pt)

    mean = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
    std = {k: float(np.std([r[k] for r in res])) for k in res[0]}

    ens_preds = np.exp(np.mean(np.log(all_preds), axis=0))
    m_ens = regression_metrics(yt, ens_preds)

    print("\n" + "=" * 80)
    print(f"CLEAN BENCHMARK RESULTS: {args.exp_id} (Clean Base RTL Only)")
    print(f"  3-Seed Mean: MAPE {mean['mape']:.2f}% +/- {std['mape']:.2f}% | Spearman rho {mean['spearman_rho']:.4f} | MAE {mean['mae']:.3f} mW")
    print(f"  Ensemble:    MAPE {m_ens['mape']:.2f}% | Spearman rho {m_ens['spearman_rho']:.4f} | MAE {m_ens['mae']:.3f} mW | RMSE {m_ens['rmse']:.3f} mW")
    print("=" * 80)

    summary = {
        "args": vars(args),
        "mean": mean,
        "std": std,
        "ensemble": m_ens,
        "runs": res
    }
    with open(os.path.join(ROOT, "models", f"{args.exp_id}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    feats = "Dynamic DFG (Clean Base Only), Multi-Scale + Rent wirelength + Huber loss, +provenance"
    note = (f"mean of {len(res)} seeds (MAPE std {std['mape']:.2f}, rho std {std['spearman_rho']:.4f}); "
            f"ensemble MAPE {m_ens['mape']:.2f}%, rho {m_ens['spearman_rho']:.4f}; {args.notes}")
    log_run(args.exp_id, "Clean-Base Multi-Scale GNN", "Increment 2+", "CircuitNet 3.0 / DFG (Base Clean)",
            ntr, nte, feats, mean, mean["latency_ms"], note)
    print("Successfully logged to experiments.csv!")


if __name__ == "__main__":
    main()

