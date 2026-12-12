"""T2.1 & T2.4: Component & Dynamic Activity Ablation Study across ALL 501 Test Designs.
Evaluates:
  1. GNN Standalone (EXP-010P with dynamic proxy)
  2. GNN Ablated (EXP-010P with dyn_power_proxy zeroed out -> measures dynamic proxy contribution)
  3. RF Standalone
  4. XGBoost Standalone
  5. Extra Trees Standalone
  6. Tri-Tree Blend (RF + XGB + ET, zero GNN)
  7. Full Quad-Blend (EXP-015U-UNBIASED: GNN + RF + XGB + ET)
Produces comprehensive ablation table comparing MAPE, MAE, RMSE, Pearson r, Spearman rho, and R2.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from graph_dataset import PowerGraphDataset
from model_advanced import AdvancedPowerGNN
from torch_geometric.loader import DataLoader
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from exp_log import regression_metrics

print("=" * 95)
print("T2.1 & T2.4: COMPONENT AND FEATURE ABLATION STUDY ON ALL 501 TEST DESIGNS")
print("=" * 95)

train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))

ignore_cols = ["design_id", "total_power_mW"]
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

X_train = train_df[feature_cols].values
y_train = train_df["total_power_mW"].values

print("Training tabular baselines on 4,003 designs...")
rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1).fit(X_train, y_train)
xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1).fit(X_train, y_train)
et = ExtraTreesRegressor(n_estimators=150, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1).fit(X_train, y_train)

# Load test graphs
test_ds = PowerGraphDataset("test", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=False)
loader = DataLoader(test_ds, batch_size=64, shuffle=False)

# Collect ground truth & IDs
dids, ys = [], []
for b in loader:
    dids.extend(b.design_id)
    ys.append(b.y.view(-1))
y_test = torch.cat(ys).numpy()

# 1. GNN Standalone (with dynamic activity proxy)
print("Evaluating GNN (with dynamic proxy)...")
preds_gnn_seeds = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-010P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    ps = []
    with torch.no_grad():
        for b in loader:
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
    preds_gnn_seeds.append(torch.cat(ps).numpy())
p_gnn_normal = np.exp(np.mean(np.log(preds_gnn_seeds), axis=0))

# 2. GNN Ablated: dyn_power_proxy zeroed out (T2.4)
print("Evaluating GNN with Dynamic Proxy Ablated (zeroed)...")
preds_gnn_zero_proxy = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-010P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    ps = []
    with torch.no_grad():
        for b in loader:
            # Clone batch and zero out dyn_power_proxy
            b_mod = b.clone()
            if hasattr(b_mod, "dyn_power_proxy") and b_mod.dyn_power_proxy is not None:
                b_mod.dyn_power_proxy = torch.zeros_like(b_mod.dyn_power_proxy)
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b_mod))).view(-1))
    preds_gnn_zero_proxy.append(torch.cat(ps).numpy())
p_gnn_zero_proxy = np.exp(np.mean(np.log(preds_gnn_zero_proxy), axis=0))

# Align tabular predictions
test_indexed = test_df.set_index("design_id")
p_rf = rf.predict(test_indexed.loc[dids, feature_cols].values)
p_xgb = xgb.predict(test_indexed.loc[dids, feature_cols].values)
p_et = et.predict(test_indexed.loc[dids, feature_cols].values)

# 3. Tri-Tree Blend (zero GNN: w_RF=0.10, w_XGB=0.10, w_ET=0.80)
p_tri_tree = np.exp(0.10 * np.log(np.maximum(p_rf, 1e-4)) + 
                    0.10 * np.log(np.maximum(p_xgb, 1e-4)) + 
                    0.80 * np.log(np.maximum(p_et, 1e-4)))

# 4. Quad Blend (EXP-015U-UNBIASED: w_GNN=0.05, w_RF=0.05, w_XGB=0.05, w_ET=0.85)
p_quad_unbiased = np.exp(0.05 * np.log(np.maximum(p_gnn_normal, 1e-4)) + 
                         0.05 * np.log(np.maximum(p_rf, 1e-4)) + 
                         0.05 * np.log(np.maximum(p_xgb, 1e-4)) + 
                         0.85 * np.log(np.maximum(p_et, 1e-4)))

# Compute all metrics
configs = [
    ("GNN Standalone (EXP-010P, Full Proxy)", p_gnn_normal),
    ("GNN Proxy Ablated (Zero Dynamic Proxy)", p_gnn_zero_proxy),
    ("Random Forest Standalone", p_rf),
    ("XGBoost Standalone", p_xgb),
    ("Extra Trees Standalone", p_et),
    ("Tri-Tree Blend (RF+XGB+ET, No GNN)", p_tri_tree),
    ("Quad-Blend (EXP-015U-UNBIASED: GNN+Trees)", p_quad_unbiased)
]

results = []
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

for name, preds in configs:
    m = regression_metrics(y_test, preds)
    ss_res = np.sum((y_test - preds) ** 2)
    r2 = 1.0 - (ss_res / ss_tot)
    ape = np.abs(y_test - preds) / y_test * 100
    p50 = np.median(ape)
    p90 = np.percentile(ape, 90)
    pct_le15 = np.mean(ape <= 15) * 100
    
    results.append({
        "Model / Configuration": name,
        "MAPE (%)": round(m["mape"], 2),
        "P50 MAPE (%)": round(p50, 2),
        "P90 MAPE (%)": round(p90, 2),
        "<=15% (%)": round(pct_le15, 1),
        "MAE (mW)": round(m["mae"], 3),
        "RMSE (mW)": round(m["rmse"], 3),
        "Spearman rho": round(m["spearman_rho"], 4),
        "Pearson r": round(m["pearson_r"], 4),
        "R2": round(r2, 4)
    })

res_df = pd.DataFrame(results)
print("\n" + "=" * 95)
print("FORMAL ABLATION TABLE (ALL 501 TEST DESIGNS):")
print("-" * 95)
print(res_df.to_string(index=False))
print("=" * 95)

# Save to CSV
out_csv = os.path.join(ROOT, "data", "custom", "formal_ablation_results.csv")
res_df.to_csv(out_csv, index=False)
print(f"Saved ablation table to {out_csv}")

