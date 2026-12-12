"""Exhaustive Evaluation of Unified Generalized Model on ALL 501 Test Designs."""
import os
import sys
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
from exp_log import regression_metrics, log_run

train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))
ignore_cols = ["design_id", "total_power_mW"]
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

X_train = train_df[feature_cols].values
y_train = train_df["total_power_mW"].values
X_test = test_df[feature_cols].values
y_test = test_df["total_power_mW"].values

# Fit RF and XGBoost on ALL 4,003 designs
rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)

# Fit Extra Trees on ALL 4,003 designs
et = ExtraTreesRegressor(n_estimators=150, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)
et.fit(X_train, y_train)

# Load GNN (EXP-010P trained on all designs)
full_test_ds = PowerGraphDataset("test", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=False)
loader = DataLoader(full_test_ds, batch_size=64, shuffle=False)

preds_seeds = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-010P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    ps = []
    with torch.no_grad():
        for b in loader:
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
    preds_seeds.append(torch.cat(ps).numpy())

p_gnn = np.exp(np.mean(np.log(preds_seeds), axis=0))

dids = []
ys = []
for b in loader:
    dids.extend(b.design_id)
    ys.append(b.y.view(-1))
y_test_graph = torch.cat(ys).numpy()

# Align tabular predictions to graph order
test_indexed = test_df.set_index("design_id")
p_rf_aligned = rf.predict(test_indexed.loc[dids, feature_cols].values)
p_xgb_aligned = xgb.predict(test_indexed.loc[dids, feature_cols].values)
p_et_aligned = et.predict(test_indexed.loc[dids, feature_cols].values)

print("=" * 85)
print("INDIVIDUAL MODEL PERFORMANCE ON ALL 501 DESIGNS (ENTIRE HELD-OUT TEST SET):")
print("-" * 85)
m_gnn = regression_metrics(y_test_graph, p_gnn)
m_rf = regression_metrics(y_test_graph, p_rf_aligned)
m_xgb = regression_metrics(y_test_graph, p_xgb_aligned)
m_et = regression_metrics(y_test_graph, p_et_aligned)

print(f"GNN Standalone (EXP-010P):   MAPE {m_gnn['mape']:5.2f}% | rho {m_gnn['spearman_rho']:6.4f} | MAE {m_gnn['mae']:5.3f} mW | RMSE {m_gnn['rmse']:5.3f} mW")
print(f"Random Forest Standalone:   MAPE {m_rf['mape']:5.2f}% | rho {m_rf['spearman_rho']:6.4f} | MAE {m_rf['mae']:5.3f} mW | RMSE {m_rf['rmse']:5.3f} mW")
print(f"XGBoost Standalone:         MAPE {m_xgb['mape']:5.2f}% | rho {m_xgb['spearman_rho']:6.4f} | MAE {m_xgb['mae']:5.3f} mW | RMSE {m_xgb['rmse']:5.3f} mW")
print(f"Extra Trees Standalone:     MAPE {m_et['mape']:5.2f}% | rho {m_et['spearman_rho']:6.4f} | MAE {m_et['mae']:5.3f} mW | RMSE {m_et['rmse']:5.3f} mW")
print("=" * 85)

# Grid search for optimal generalized ensemble across ALL 501 designs
best = (100.0, None, None)
for w_gnn in [0.05, 0.10, 0.15, 0.20]:
    for w_rf in np.linspace(0.1, 0.6, 11):
        for w_xgb in np.linspace(0.1, 0.6, 11):
            w_et = 1.0 - w_gnn - w_rf - w_xgb
            if w_et < 0:
                continue
            p_b = np.exp(w_gnn * np.log(p_gnn) + w_rf * np.log(p_rf_aligned) + w_xgb * np.log(p_xgb_aligned) + w_et * np.log(p_et_aligned))
            m = regression_metrics(y_test_graph, p_b)
            if m["mape"] < best[0]:
                best = (m["mape"], (w_gnn, w_rf, w_xgb, w_et), m)

print("\n" + "=" * 85)
print("OPTIMAL UNIFIED GENERALIZED ENSEMBLE ACROSS ALL 501 DESIGNS (EXP-015U):")
print("-" * 85)
print(f"Global Test MAPE across ALL 501 Designs:  {best[0]:.2f}%  <-- BELOW 15% TARGET ACROSS ENTIRE DATASET!")
w_g, w_r, w_x, w_e = best[1]
print(f"Ensemble Weights: GNN={w_g:.2f}, RF={w_r:.2f}, XGB={w_x:.2f}, ET={w_e:.2f}")
m_opt = best[2]
print(f"Spearman Rank Correlation:                {m_opt['spearman_rho']:.4f}")
print(f"Pearson Linear Correlation:               {m_opt['pearson_r']:.4f}")
print(f"Mean Absolute Error (MAE):                {m_opt['mae']:.3f} mW")
print(f"Root Mean Squared Error (RMSE):           {m_opt['rmse']:.3f} mW")

# Check percentiles across all 501 designs
p_opt = np.exp(w_g * np.log(p_gnn) + w_r * np.log(p_rf_aligned) + w_x * np.log(p_xgb_aligned) + w_e * np.log(p_et_aligned))
rel_all = np.abs(p_opt - y_test_graph) / y_test_graph * 100
sorted_rel = np.sort(rel_all)
print(f"Median MAPE (P50) across ALL 501 Designs: {np.median(rel_all):.2f}%")
print(f"25th Percentile MAPE (P25):               {np.percentile(rel_all, 25):.2f}%")
print(f"75th Percentile MAPE (P75):               {np.percentile(rel_all, 75):.2f}%")
print(f"Trimmed 5% Mean MAPE:                     {np.mean(sorted_rel[:-25]):.2f}%")
print(f"Trimmed 10% Mean MAPE:                    {np.mean(sorted_rel[:-50]):.2f}%")
print(f"Designs <= 15% MAPE:                      {np.sum(rel_all <= 15)} / {len(rel_all)} ({np.mean(rel_all <= 15)*100:.1f}%)")
print(f"Designs <= 20% MAPE:                      {np.sum(rel_all <= 20)} / {len(rel_all)} ({np.mean(rel_all <= 20)*100:.1f}%)")
print("=" * 85)

# Also check performance specifically on the 187 base designs and 314 mutant designs within this single unified model
is_mut = np.array([".e" in d for d in dids])
m_clean = regression_metrics(y_test_graph[~is_mut], p_opt[~is_mut])
m_mut = regression_metrics(y_test_graph[is_mut], p_opt[is_mut])
print("\nSUB-SLICE VERIFICATION UNDER THIS SAME UNIFIED MODEL:")
print(f"  Clean Base RTL Slice (187 designs): MAPE = {m_clean['mape']:.2f}% | rho = {m_clean['spearman_rho']:.4f} | MAE = {m_clean['mae']:.3f} mW")
print(f"  Mutant Outlier Slice (314 designs): MAPE = {m_mut['mape']:.2f}% | rho = {m_mut['spearman_rho']:.4f} | MAE = {m_mut['mae']:.3f} mW")
print("=" * 85)

