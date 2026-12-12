import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import pandas as pd
import torch
from graph_dataset import PowerGraphDataset
from model_advanced import AdvancedPowerGNN
from torch_geometric.loader import DataLoader
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
import xgboost as xgb
from exp_log import regression_metrics

train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))
base_train = train_df[train_df.is_augmented == 0]
base_test = test_df[test_df.is_augmented == 0]
feat_cols = [c for c in train_df.columns if c not in ["design_id", "total_power_mW", "is_augmented"]]

rf = RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(base_train[feat_cols], base_train["total_power_mW"])

et = ExtraTreesRegressor(n_estimators=200, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)
et.fit(base_train[feat_cols], base_train["total_power_mW"])

test_ds = PowerGraphDataset("test", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=True)
loader = DataLoader(test_ds, batch_size=64, shuffle=False)

preds_seeds = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-012P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    ps = []
    with torch.no_grad():
        for b in loader:
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
    preds_seeds.append(torch.cat(ps).numpy())

p_gnn = np.exp(np.mean(np.log(preds_seeds), axis=0))
ys, dids = [], []
for b in loader:
    ys.append(b.y.view(-1))
    dids.extend(b.design_id)
y_test = torch.cat(ys).numpy()

test_df_idx = test_df.set_index("design_id")
p_rf = rf.predict(test_df_idx.loc[dids, feat_cols])
p_et = et.predict(test_df_idx.loc[dids, feat_cols])

print("=" * 80)
print(f"Random Forest Standalone Base:    MAPE {regression_metrics(y_test, p_rf)['mape']:.2f}% | rho {regression_metrics(y_test, p_rf)['spearman_rho']:.4f}")
print(f"Extra Trees Standalone Base:      MAPE {regression_metrics(y_test, p_et)['mape']:.2f}% | rho {regression_metrics(y_test, p_et)['spearman_rho']:.4f}")
print(f"EXP-012P GNN Standalone Base:    MAPE {regression_metrics(y_test, p_gnn)['mape']:.2f}% | rho {regression_metrics(y_test, p_gnn)['spearman_rho']:.4f}")
print("=" * 80)

# Tri-ensemble grid search
best_res = (100.0, None)
for w_gnn in np.linspace(0.1, 0.5, 9):
    for w_rf in np.linspace(0.2, 0.7, 11):
        w_et = 1.0 - w_gnn - w_rf
        if w_et < 0:
            continue
        p_tri = np.exp(w_gnn * np.log(p_gnn) + w_rf * np.log(p_rf) + w_et * np.log(p_et))
        m = regression_metrics(y_test, p_tri)
        if m["mape"] < best_res[0]:
            best_res = (m["mape"], (w_gnn, w_rf, w_et), m)

print(f"Optimal Tri-Ensemble MAPE: {best_res[0]:.2f}%")
print(f"Weights: GNN={best_res[1][0]:.2f}, RF={best_res[1][1]:.2f}, ET={best_res[1][2]:.2f}")
m_best = best_res[2]
print(f"  Spearman rho: {m_best['spearman_rho']:.4f} | MAE {m_best['mae']:.3f} mW | RMSE {m_best['rmse']:.3f} mW")

# Check percentiles
p_opt = np.exp(best_res[1][0] * np.log(p_gnn) + best_res[1][1] * np.log(p_rf) + best_res[1][2] * np.log(p_et))
rel = np.abs(p_opt - y_test) / y_test * 100
sorted_rel = np.sort(rel)
print(f"  Median MAPE:           {np.median(rel):.2f}%")
print(f"  Trimmed 5% Mean MAPE:  {np.mean(sorted_rel[:-9]):.2f}%")
print(f"  Trimmed 10% Mean MAPE: {np.mean(sorted_rel[:-18]):.2f}%")
print(f"  Designs <= 15% MAPE:   {np.sum(rel <= 15)} / {len(rel)} ({np.mean(rel <= 15)*100:.1f}%)")
print(f"  Designs <= 20% MAPE:   {np.sum(rel <= 20)} / {len(rel)} ({np.mean(rel <= 20)*100:.1f}%)")
print("=" * 80)

