"""Deep error analysis of GNN predictions on test designs."""
import os
import sys
import torch
import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader
from scipy.stats import spearmanr, pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from model_advanced import AdvancedPowerGNN
from graph_dataset import PowerGraphDataset

def analyze():
    # Load model
    ckpt_path = os.path.join(ROOT, "models", "EXP-008P_advanced_s0.pt")
    c = torch.load(ckpt_path, weights_only=False)
    model = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    model.load_state_dict(c["state"])
    model.eval()

    test_ds = PowerGraphDataset("test")
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    records = []
    with torch.no_grad():
        for b in loader:
            pred = torch.exp(AdvancedPowerGNN.total_log(model(b))).view(-1).cpu().numpy()
            true = b.y.view(-1).cpu().numpy()
            is_mut = b.is_mutant_proxy.view(-1).cpu().numpy()
            dids = b.design_id
            
            # Extract basic graph stats per graph
            # data.graph_attr: [B, 7] -> [n, eu, seq, max_depth, pi, po, sum_w]
            g_attr = b.graph_attr.cpu().numpy()
            
            for i in range(len(true)):
                rel_err = abs(true[i] - pred[i]) / max(true[i], 1e-4) * 100
                records.append({
                    "design_id": dids[i],
                    "true_mW": true[i],
                    "pred_mW": pred[i],
                    "abs_err_mW": abs(true[i] - pred[i]),
                    "mape": rel_err,
                    "ratio_pred_true": pred[i] / max(true[i], 1e-4),
                    "is_mutant": bool(is_mut[i]),
                    "n_nodes": g_attr[i, 0],
                    "n_edges": g_attr[i, 1],
                    "n_seq": g_attr[i, 2],
                    "max_depth": g_attr[i, 3],
                    "sum_width": g_attr[i, 6],
                })

    df = pd.DataFrame(records)

    print("=" * 80)
    print("RESIDUAL DISTRIBUTION & ERROR BREAKDOWN")
    print("=" * 80)
    print(f"Total test designs: {len(df)}")
    print(f"Overall Mean MAPE:   {df['mape'].mean():.2f}%")
    print(f"Overall Median MAPE: {df['mape'].median():.2f}%")
    print(f"Base designs MAPE:   {df[~df['is_mutant']]['mape'].mean():.2f}% (Median: {df[~df['is_mutant']]['mape'].median():.2f}%)")
    print(f"Mutant designs MAPE: {df[df['is_mutant']]['mape'].mean():.2f}% (Median: {df[df['is_mutant']]['mape'].median():.2f}%)")

    # Quantile bins of power
    print("\nError by Power Range:")
    print(f"{'Power Range (mW)':<20} | {'Count':<6} | {'Mean MAPE':<10} | {'Median MAPE':<12} | {'Med Pred/True':<14}")
    print("-" * 70)
    bins = [0, 1.5, 5.0, 15.0, 50.0, 1000.0]
    for lo, hi in zip(bins[:-1], bins[1:]):
        sub = df[(df['true_mW'] >= lo) & (df['true_mW'] < hi)]
        if len(sub) > 0:
            print(f"[{lo:5.1f}, {hi:6.1f}) mW  | {len(sub):<6d} | {sub['mape'].mean():8.2f}% | {sub['mape'].median():8.2f}%   | {sub['ratio_pred_true'].median():8.3f}")

    # Top 10 worst errors
    print("\n" + "=" * 80)
    print("TOP 10 WORST PREDICTIONS (HIGHEST MAPE)")
    print("=" * 80)
    print(f"{'Design ID':<35} | {'True mW':<8} | {'Pred mW':<8} | {'MAPE':<8} | {'Nodes':<6} | {'Seq':<5} | {'Mutant'}")
    print("-" * 80)
    for _, r in df.sort_values(by="mape", ascending=False).head(10).iterrows():
        print(f"{r['design_id'][:33]:<35} | {r['true_mW']:7.3f} | {r['pred_mW']:7.3f} | {r['mape']:6.1f}% | {int(r['n_nodes']):<6d} | {int(r['n_seq']):<5d} | {r['is_mutant']}")

    # What percentage of error comes from outliers?
    p90_mape = np.percentile(df['mape'], 90)
    p95_mape = np.percentile(df['mape'], 95)
    print(f"\nMAPE percentiles: 50th={df['mape'].median():.1f}%, 75th={np.percentile(df['mape'], 75):.1f}%, 90th={p90_mape:.1f}%, 95th={p95_mape:.1f}%")
    trimmed_df = df[df['mape'] <= p90_mape]
    print(f"Trimmed 90% Mean MAPE (excluding top 10% worst outliers): {trimmed_df['mape'].mean():.2f}%")

if __name__ == "__main__":
    analyze()

