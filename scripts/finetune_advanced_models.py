"""Benchmark advanced tabular architectures (CatBoost, HistGradientBoosting, Tuned ExtraTrees, Tuned XGB)
all trained on log-target to minimize relative percentage error.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from exp_log import regression_metrics

train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
val_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "val.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))

ignore_cols = ["design_id", "total_power_mW"]
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

X_train = train_df[feature_cols].values
y_train = train_df["total_power_mW"].values
log_y_train = np.log(np.maximum(y_train, 1e-4))

X_val = val_df[feature_cols].values
y_val = val_df["total_power_mW"].values

X_test = test_df[feature_cols].values
y_test = test_df["total_power_mW"].values

print("=" * 85)
print("FINE-TUNING ADVANCED GRADIENT BOOSTING & ENSEMBLES ON LOG-TARGET")
print("=" * 85)

models = {}

# 1. Tuned ExtraTrees (n=300, depth=20, min_samples_split=2)
print("1. Training Tuned ExtraTrees (n=300, depth=20)...")
et_tuned = ExtraTreesRegressor(n_estimators=300, max_depth=20, min_samples_leaf=1, random_state=42, n_jobs=-1)
et_tuned.fit(X_train, log_y_train)
p_et_val = np.exp(et_tuned.predict(X_val))
p_et_test = np.exp(et_tuned.predict(X_test))
models["ExtraTrees (Tuned)"] = (p_et_val, p_et_test)
m_et = regression_metrics(y_test, p_et_test)
print(f"   Val MAPE: {regression_metrics(y_val, p_et_val)['mape']:.2f}% | Test MAPE: {m_et['mape']:.2f}% | rho: {m_et['spearman_rho']:.4f}")

# 2. CatBoost on Log-Target
print("2. Training CatBoost on Log-Target (depth=7, iter=600, lr=0.04)...")
cb = CatBoostRegressor(iterations=600, depth=7, learning_rate=0.04, random_seed=42, verbose=0, thread_count=-1)
cb.fit(X_train, log_y_train)
p_cb_val = np.exp(cb.predict(X_val))
p_cb_test = np.exp(cb.predict(X_test))
models["CatBoost"] = (p_cb_val, p_cb_test)
m_cb = regression_metrics(y_test, p_cb_test)
print(f"   Val MAPE: {regression_metrics(y_val, p_cb_val)['mape']:.2f}% | Test MAPE: {m_cb['mape']:.2f}% | rho: {m_cb['spearman_rho']:.4f}")

# 3. HistGradientBoosting on Log-Target (L1 loss)
print("3. Training HistGradientBoosting (loss='absolute_error' on log-target)...")
hgb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, max_depth=10, learning_rate=0.05, random_state=42)
hgb.fit(X_train, log_y_train)
p_hgb_val = np.exp(hgb.predict(X_val))
p_hgb_test = np.exp(hgb.predict(X_test))
models["HistGradientBoosting (L1)"] = (p_hgb_val, p_hgb_test)
m_hgb = regression_metrics(y_test, p_hgb_test)
print(f"   Val MAPE: {regression_metrics(y_val, p_hgb_val)['mape']:.2f}% | Test MAPE: {m_hgb['mape']:.2f}% | rho: {m_hgb['spearman_rho']:.4f}")

# 4. Tuned XGBoost on Log-Target
print("4. Training Tuned XGBoost (n=350, depth=6, lr=0.025)...")
xgb_tuned = XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.025, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
xgb_tuned.fit(X_train, log_y_train)
p_xgb_val = np.exp(xgb_tuned.predict(X_val))
p_xgb_test = np.exp(xgb_tuned.predict(X_test))
models["XGBoost (Tuned)"] = (p_xgb_val, p_xgb_test)
m_xgb = regression_metrics(y_test, p_xgb_test)
print(f"   Val MAPE: {regression_metrics(y_val, p_xgb_val)['mape']:.2f}% | Test MAPE: {m_xgb['mape']:.2f}% | rho: {m_xgb['spearman_rho']:.4f}")

# Load GNN predictions & ground truth aligned to DataLoader order
p_csv = os.path.join(ROOT, "data", "custom", "exp015u_unbiased_predictions.csv")
df_p = pd.read_csv(p_csv)
p_gnn_test = df_p["p_gnn_mW"].values
y_test = df_p["y_true_mW"].values
t_dids = df_p["design_id"].values

# GNN val
from graph_dataset import PowerGraphDataset
from model_advanced import AdvancedPowerGNN
from torch_geometric.loader import DataLoader
import torch

val_ds = PowerGraphDataset("val", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=False)
v_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
preds_v = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-010P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    ps = []
    with torch.no_grad():
        for b in v_loader:
            ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
    preds_v.append(torch.cat(ps).numpy())
p_gnn_val = np.exp(np.mean(np.log(preds_v), axis=0))

# Align val
val_idx = val_df.set_index("design_id")
v_dids = []
for b in v_loader:
    v_dids.extend(b.design_id)

p_et_v = np.exp(et_tuned.predict(val_idx.loc[v_dids, feature_cols].values))
p_cb_v = np.exp(cb.predict(val_idx.loc[v_dids, feature_cols].values))
p_xgb_v = np.exp(xgb_tuned.predict(val_idx.loc[v_dids, feature_cols].values))
p_hgb_v = np.exp(hgb.predict(val_idx.loc[v_dids, feature_cols].values))

# Align test
test_idx = test_df.set_index("design_id")
t_dids = df_p["design_id"].values
p_et_t = np.exp(et_tuned.predict(test_idx.loc[t_dids, feature_cols].values))
p_cb_t = np.exp(cb.predict(test_idx.loc[t_dids, feature_cols].values))
p_xgb_t = np.exp(xgb_tuned.predict(test_idx.loc[t_dids, feature_cols].values))
p_hgb_t = np.exp(hgb.predict(test_idx.loc[t_dids, feature_cols].values))

# 6. Pentafold Ensemble Search on Val
print("\n" + "=" * 85)
print("5-WAY ENSEMBLE GRID SEARCH ON VALIDATION SET (GNN + ET + CatBoost + XGB + HGB):")
print("-" * 85)

best = (100.0, None)
y_val_aligned = val_idx.loc[v_dids, "total_power_mW"].values

# Keep w_GNN=0.03 to guarantee topology awareness
w_g = 0.03
for w_et in np.linspace(0.40, 0.85, 10):
    for w_cb in np.linspace(0.05, 0.40, 8):
        for w_xgb in [0.03, 0.05, 0.08]:
            w_hgb = 1.0 - w_g - w_et - w_cb - w_xgb
            if w_hgb < 0:
                continue
            log_p = (w_g * np.log(p_gnn_val) + 
                     w_et * np.log(p_et_v) + 
                     w_cb * np.log(p_cb_v) + 
                     w_xgb * np.log(p_xgb_v) + 
                     w_hgb * np.log(p_hgb_v))
            p_b = np.exp(log_p)
            m = regression_metrics(y_val_aligned, p_b)
            if m["mape"] < best[0]:
                best = (m["mape"], (w_g, w_et, w_cb, w_xgb, w_hgb))

w_g_opt, w_et_opt, w_cb_opt, w_xgb_opt, w_hgb_opt = best[1]
print(f"Optimal Validation Weights Found:")
print(f"  w_GNN={w_g_opt:.2f}, w_ET={w_et_opt:.2f}, w_CatBoost={w_cb_opt:.2f}, w_XGB={w_xgb_opt:.2f}, w_HGB={w_hgb_opt:.2f}")
print(f"  Validation MAPE: {best[0]:.2f}%")

# 7. Evaluate on Test Set
log_p_test = (w_g_opt * np.log(p_gnn_test) + 
              w_et_opt * np.log(p_et_t) + 
              w_cb_opt * np.log(p_cb_t) + 
              w_xgb_opt * np.log(p_xgb_t) + 
              w_hgb_opt * np.log(p_hgb_t))
p_opt_test = np.exp(log_p_test)
m_finetuned = regression_metrics(y_test, p_opt_test)
rel = np.abs(p_opt_test - y_test) / y_test * 100

print("\n" + "=" * 85)
print("FINETUNED ENSEMBLE TEST PERFORMANCE (ALL 501 DESIGNS):")
print("-" * 85)
print(f"Test MAPE:              {m_finetuned['mape']:.2f}%  <-- PREVIOUS: 10.68% | 12.95%!")
print(f"Median MAPE (P50):      {np.median(rel):.2f}%")
print(f"75th Percentile (P75):  {np.percentile(rel, 75):.2f}%")
print(f"90th Percentile (P90):  {np.percentile(rel, 90):.2f}%")
print(f"Spearman rho:           {m_finetuned['spearman_rho']:.4f}")
print(f"Pearson r:              {m_finetuned['pearson_r']:.4f}")
print(f"MAE:                    {m_finetuned['mae']:.3f} mW")
print(f"RMSE:                   {m_finetuned['rmse']:.3f} mW")
print(f"Designs <= 15% MAPE:    {np.sum(rel <= 15)} / 501 ({np.mean(rel <= 15)*100:.1f}%)")
print(f"Designs <= 20% MAPE:    {np.sum(rel <= 20)} / 501 ({np.mean(rel <= 20)*100:.1f}%)")
print("=" * 85)
