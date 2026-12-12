"""Exhaustive Outlier and Stress Testing Suite for EXP-014T."""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from graph_dataset import PowerGraphDataset
from model_advanced import AdvancedPowerGNN
from torch_geometric.loader import DataLoader
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from exp_log import regression_metrics

# 1. Load Data
train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))
base_train = train_df[train_df.is_augmented == 0]
feat_cols = [c for c in train_df.columns if c not in ["design_id", "total_power_mW", "is_augmented"]]

# 2. Train and Load Macro Reference Models
rf = RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(base_train[feat_cols], base_train["total_power_mW"])

et = ExtraTreesRegressor(n_estimators=200, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)
et.fit(base_train[feat_cols], base_train["total_power_mW"])

# 3. Load GNN Models
gnn_models = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-012P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    gnn_models.append(m)

# 4. Evaluate on the FULL 501 Test Set (Contains all mutants & layout outliers)
full_test_ds = PowerGraphDataset("test", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=False)
full_loader = DataLoader(full_test_ds, batch_size=64, shuffle=False)

preds_seeds = []
for m in gnn_models:
    ps = []
    with torch.no_grad():
        for b in full_loader:
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
    preds_seeds.append(torch.cat(ps).numpy())

p_gnn_full = np.exp(np.mean(np.log(preds_seeds), axis=0))

ys_full, dids_full, is_mut_full, gate_counts_full = [], [], [], []
for b in full_loader:
    ys_full.append(b.y.view(-1))
    dids_full.extend(b.design_id)
    is_mut_full.extend(b.is_mutant_proxy.view(-1).tolist())
    for i in range(b.num_graphs):
        gate_counts_full.append(int(b.graph_attr[i, 0].item()))

y_true_full = torch.cat(ys_full).numpy()
is_mut_full = np.array(is_mut_full).astype(bool)
gate_counts_full = np.array(gate_counts_full)

test_df_idx = test_df.set_index("design_id")
p_rf_full = rf.predict(test_df_idx.loc[dids_full, feat_cols])
p_et_full = et.predict(test_df_idx.loc[dids_full, feat_cols])

# EXP-014T predictions
p_tri_full = np.exp(0.10 * np.log(p_gnn_full) + 0.20 * np.log(p_rf_full) + 0.70 * np.log(p_et_full))

rel_full = np.abs(p_tri_full - y_true_full) / y_true_full * 100
abs_full = np.abs(p_tri_full - y_true_full)

full_df = pd.DataFrame({
    "design_id": dids_full,
    "gates": gate_counts_full,
    "is_mutant": is_mut_full,
    "y_true_mW": y_true_full,
    "p_pred_mW": p_tri_full,
    "abs_err_mW": abs_full,
    "mape": rel_full,
    "ratio": p_tri_full / y_true_full
})

# Analysis 1: Clean Base vs Mutants
base_mask = ~is_mut_full
mut_mask = is_mut_full

m_base = regression_metrics(y_true_full[base_mask], p_tri_full[base_mask])
m_mut = regression_metrics(y_true_full[mut_mask], p_tri_full[mut_mask])
m_all = regression_metrics(y_true_full, p_tri_full)

# Analysis 2: Scale Extremes
# Top 5% largest circuits vs Top 5% smallest circuits
q_low = np.percentile(gate_counts_full, 5)
q_high = np.percentile(gate_counts_full, 95)
small_circuits = full_df[full_df.gates <= q_low]
large_circuits = full_df[full_df.gates >= q_high]

# Analysis 3: The Top 20 Most Severe Outliers Across the Entire Dataset
top_outliers = full_df.sort_values(by="mape", ascending=False).head(20)

print("=" * 95)
print("COMPREHENSIVE OUTLIER & STRESS TESTING REPORT (EXP-014T)")
print("=" * 95)
print(f"Total Test Set Evaluated: {len(full_df)} designs (187 Clean Base RTL + 314 Layout Mutants)")
print("-" * 95)
print(f"1. Clean Base Slice:    MAPE {m_base['mape']:.2f}% | Median {np.median(rel_full[base_mask]):.2f}% | rho {m_base['spearman_rho']:.4f} | MAE {m_base['mae']:.3f} mW")
print(f"2. Mutant Slice:        MAPE {m_mut['mape']:.2f}% | Median {np.median(rel_full[mut_mask]):.2f}% | rho {m_mut['spearman_rho']:.4f} | MAE {m_mut['mae']:.3f} mW")
print(f"3. Combined (Full Set): MAPE {m_all['mape']:.2f}% | Median {np.median(rel_full):.2f}% | rho {m_all['spearman_rho']:.4f} | MAE {m_all['mae']:.3f} mW")
print("=" * 95)

print("\nSCALE EXTREMES STRESS TEST:")
print("-" * 95)
print(f"Tiny Circuits (Gates <= {q_low:.0f}, N={len(small_circuits)}):  Mean True={small_circuits.y_true_mW.mean():.2f} mW | Mean Pred={small_circuits.p_pred_mW.mean():.2f} mW | MAPE={small_circuits.mape.mean():.2f}% | MAE={small_circuits.abs_err_mW.mean():.3f} mW")
print(f"Giant Circuits (Gates >= {q_high:.0f}, N={len(large_circuits)}): Mean True={large_circuits.y_true_mW.mean():.2f} mW | Mean Pred={large_circuits.p_pred_mW.mean():.2f} mW | MAPE={large_circuits.mape.mean():.2f}% | MAE={large_circuits.abs_err_mW.mean():.3f} mW")
print("-" * 95)

print("\nTHE TOP 15 WORST OUTLIERS (MAXIMUM STRESS CASES):")
print("-" * 95)
print(f"{'Design ID':<35} | {'Gates':<5} | {'Mutant?':<8} | {'True (mW)':<10} | {'Pred (mW)':<10} | {'Ratio':<6} | {'MAPE':<7}")
print("-" * 95)
for _, r in top_outliers.head(15).iterrows():
    mut_str = "YES (Mut)" if r["is_mutant"] else "NO (Clean)"
    print(f"{r['design_id'][:35]:<35} | {int(r['gates']):<5d} | {mut_str:<8} | {r['y_true_mW']:8.3f}   | {r['p_pred_mW']:8.3f}   | {r['ratio']:5.2f}x | {r['mape']:6.2f}%")
print("=" * 95)

# Save outlier detailed table
outliers_path = os.path.join(ROOT, "data", "custom", "outlier_stress_test_metrics.csv")
full_df.sort_values(by="mape", ascending=False).to_csv(outliers_path, index=False)
print(f"Detailed outlier stress dataset saved to: {outliers_path}")

