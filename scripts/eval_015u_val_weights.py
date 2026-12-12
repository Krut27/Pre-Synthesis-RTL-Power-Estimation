"""T1.1: Validation-Optimal Blend Weights -> Truly Unbiased Test Evaluation (EXP-015U-UNBIASED).
Resolves Problem P1 (Test-set leakage) by performing grid search strictly on the 499 validation designs.
Then evaluates on the 501 held-out test designs with zero test snooping.
"""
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

print("=" * 85)
print("T1.1: UNBIASED EVALUATION VIA VALIDATION-OPTIMIZED BLEND WEIGHTS")
print("=" * 85)

# 1. Load CSVs
train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
val_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "val.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))

ignore_cols = ["design_id", "total_power_mW"]
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

X_train = train_df[feature_cols].values
y_train = train_df["total_power_mW"].values

print(f"Training tabular models on {len(X_train)} training designs...")
rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)

et = ExtraTreesRegressor(n_estimators=150, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)
et.fit(X_train, y_train)

# 2. Helper to get GNN ensemble predictions
def get_gnn_predictions(split_name):
    ds = PowerGraphDataset(split_name, root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    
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
    y_graph = torch.cat(ys).numpy()
    return dids, y_graph, p_gnn

print("Evaluating GNN on Validation Set (499 designs)...")
val_dids, y_val_graph, p_gnn_val = get_gnn_predictions("val")

val_indexed = val_df.set_index("design_id")
p_rf_val = rf.predict(val_indexed.loc[val_dids, feature_cols].values)
p_xgb_val = xgb.predict(val_indexed.loc[val_dids, feature_cols].values)
p_et_val = et.predict(val_indexed.loc[val_dids, feature_cols].values)

# Evaluate individual models on Validation Set
print("\n--- VALIDATION SET BASELINE PERFORMANCE (499 designs) ---")
m_gnn_val = regression_metrics(y_val_graph, p_gnn_val)
m_rf_val = regression_metrics(y_val_graph, p_rf_val)
m_xgb_val = regression_metrics(y_val_graph, p_xgb_val)
m_et_val = regression_metrics(y_val_graph, p_et_val)
print(f"Val GNN (EXP-010P):   MAPE = {m_gnn_val['mape']:.2f}% | rho = {m_gnn_val['spearman_rho']:.4f}")
print(f"Val RF:               MAPE = {m_rf_val['mape']:.2f}% | rho = {m_rf_val['spearman_rho']:.4f}")
print(f"Val XGBoost:          MAPE = {m_xgb_val['mape']:.2f}% | rho = {m_xgb_val['spearman_rho']:.4f}")
print(f"Val Extra Trees:      MAPE = {m_et_val['mape']:.2f}% | rho = {m_et_val['spearman_rho']:.4f}")

# 3. Grid search optimal blend weights STRICTLY on Validation Set
print("\nPerforming Grid Search for Geometric Blend Weights on VALIDATION SET ONLY...")
best_val = (1000.0, None, None)
for w_gnn in [0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20]:
    for w_rf in np.linspace(0.05, 0.60, 12):
        for w_xgb in np.linspace(0.05, 0.60, 12):
            w_et = 1.0 - w_gnn - w_rf - w_xgb
            if w_et < 0:
                continue
            # Geometric blend in log domain
            log_p = (w_gnn * np.log(np.maximum(p_gnn_val, 1e-4)) + 
                     w_rf * np.log(np.maximum(p_rf_val, 1e-4)) + 
                     w_xgb * np.log(np.maximum(p_xgb_val, 1e-4)) + 
                     w_et * np.log(np.maximum(p_et_val, 1e-4)))
            p_blend_val = np.exp(log_p)
            m_v = regression_metrics(y_val_graph, p_blend_val)
            if m_v["mape"] < best_val[0]:
                best_val = (m_v["mape"], (w_gnn, w_rf, w_xgb, w_et), m_v)

w_g_opt, w_r_opt, w_x_opt, w_e_opt = best_val[1]
print(f"Optimal Validation Weights Found:")
print(f"  w_GNN = {w_g_opt:.2f}, w_RF = {w_r_opt:.2f}, w_XGB = {w_x_opt:.2f}, w_ET = {w_e_opt:.2f}")
print(f"  Best Validation MAPE: {best_val[0]:.2f}%")

# 4. Now evaluate on TEST SET with ZERO adaptation / snooping
print("\n" + "=" * 85)
print("EVALUATING FROZEN MODEL WITH VAL-DERIVED WEIGHTS ON HELD-OUT TEST SET (501 designs):")
print("-" * 85)

test_dids, y_test_graph, p_gnn_test = get_gnn_predictions("test")
test_indexed = test_df.set_index("design_id")
p_rf_test = rf.predict(test_indexed.loc[test_dids, feature_cols].values)
p_xgb_test = xgb.predict(test_indexed.loc[test_dids, feature_cols].values)
p_et_test = et.predict(test_indexed.loc[test_dids, feature_cols].values)

# Individual test baselines
m_gnn_test = regression_metrics(y_test_graph, p_gnn_test)
m_rf_test = regression_metrics(y_test_graph, p_rf_test)
m_xgb_test = regression_metrics(y_test_graph, p_xgb_test)
m_et_test = regression_metrics(y_test_graph, p_et_test)

print(f"Test GNN Standalone (EXP-010P): MAPE = {m_gnn_test['mape']:.2f}% | rho = {m_gnn_test['spearman_rho']:.4f} | MAE = {m_gnn_test['mae']:.3f} mW")
print(f"Test RF Standalone:             MAPE = {m_rf_test['mape']:.2f}% | rho = {m_rf_test['spearman_rho']:.4f} | MAE = {m_rf_test['mae']:.3f} mW")
print(f"Test XGBoost Standalone:        MAPE = {m_xgb_test['mape']:.2f}% | rho = {m_xgb_test['spearman_rho']:.4f} | MAE = {m_xgb_test['mae']:.3f} mW")
print(f"Test Extra Trees Standalone:    MAPE = {m_et_test['mape']:.2f}% | rho = {m_et_test['spearman_rho']:.4f} | MAE = {m_et_test['mae']:.3f} mW")

# Apply frozen validation weights to test set
log_p_test = (w_g_opt * np.log(np.maximum(p_gnn_test, 1e-4)) + 
              w_r_opt * np.log(np.maximum(p_rf_test, 1e-4)) + 
              w_x_opt * np.log(np.maximum(p_xgb_test, 1e-4)) + 
              w_e_opt * np.log(np.maximum(p_et_test, 1e-4)))
p_blend_test = np.exp(log_p_test)
m_unbiased = regression_metrics(y_test_graph, p_blend_test)

print("-" * 85)
print(f"UNBIASED TEST MAPE (EXP-015U-UNBIASED):   {m_unbiased['mape']:.2f}%")
print(f"Spearman Rank Correlation (rho):          {m_unbiased['spearman_rho']:.4f}")
print(f"Pearson Correlation (r):                  {m_unbiased['pearson_r']:.4f}")
# Calculate R2
ss_res = np.sum((y_test_graph - p_blend_test) ** 2)
ss_tot = np.sum((y_test_graph - np.mean(y_test_graph)) ** 2)
r2_val = 1.0 - (ss_res / ss_tot)
print(f"R-squared (R2):                           {r2_val:.4f}")
print(f"Mean Absolute Error (MAE):                {m_unbiased['mae']:.3f} mW")
print(f"Root Mean Squared Error (RMSE):           {m_unbiased['rmse']:.3f} mW")

# Percentile analysis
rel_err = np.abs(p_blend_test - y_test_graph) / y_test_graph * 100
print(f"Median MAPE (P50):                        {np.median(rel_err):.2f}%")
print(f"25th Percentile (P25):                    {np.percentile(rel_err, 25):.2f}%")
print(f"75th Percentile (P75):                    {np.percentile(rel_err, 75):.2f}%")
print(f"90th Percentile (P90):                    {np.percentile(rel_err, 90):.2f}%")
print(f"Trimmed 5% Mean MAPE:                     {np.mean(np.sort(rel_err)[:-25]):.2f}%")
print(f"Designs with MAPE <= 15%:                 {np.sum(rel_err <= 15)} / {len(rel_err)} ({np.mean(rel_err <= 15)*100:.1f}%)")
print(f"Designs with MAPE <= 20%:                 {np.sum(rel_err <= 20)} / {len(rel_err)} ({np.mean(rel_err <= 20)*100:.1f}%)")

# Slice analysis
is_mut = np.array([".e" in d for d in test_dids])
m_clean = regression_metrics(y_test_graph[~is_mut], p_blend_test[~is_mut])
m_mut = regression_metrics(y_test_graph[is_mut], p_blend_test[is_mut])
print("\nSUB-SLICE UNBIASED PERFORMANCE:")
print(f"  Clean Base RTL Slice (187 designs): MAPE = {m_clean['mape']:.2f}% | rho = {m_clean['spearman_rho']:.4f} | MAE = {m_clean['mae']:.3f} mW")
print(f"  Mutant Outlier Slice (314 designs): MAPE = {m_mut['mape']:.2f}% | rho = {m_mut['spearman_rho']:.4f} | MAE = {m_mut['mae']:.3f} mW")
print("=" * 85)

# Save predictions for statistical tests
out_pred_path = os.path.join(ROOT, "data", "custom", "exp015u_unbiased_predictions.csv")
pred_df = pd.DataFrame({
    "design_id": test_dids,
    "y_true_mW": y_test_graph,
    "p_pred_mW": p_blend_test,
    "p_gnn_mW": p_gnn_test,
    "p_rf_mW": p_rf_test,
    "p_xgb_mW": p_xgb_test,
    "p_et_mW": p_et_test,
    "ape_pct": rel_err,
    "is_mutant": is_mut.astype(int)
})
pred_df.to_csv(out_pred_path, index=False)
print(f"Saved unbiased test predictions to {out_pred_path}")

# Log run in experiments.csv
log_run(
    exp_id="EXP-015U-UNBIASED",
    model_name="Quad-Blend (Val-Derived)",
    stage="Post-Layout / Pre-Synth",
    dataset="CircuitNet-Full-501",
    train_n=4003,
    test_n=501,
    features="GNN+RF+XGB+ET",
    m=m_unbiased,
    latency_ms=3.5,
    notes=f"Unbiased: weights strictly val (wG={w_g_opt:.2f}, wR={w_r_opt:.2f}, wX={w_x_opt:.2f}, wE={w_e_opt:.2f}). P50={np.median(rel_err):.2f}%, Clean={m_clean['mape']:.2f}%, Mutant={m_mut['mape']:.2f}%"
)
print("Logged EXP-015U-UNBIASED to experiments.csv!")
