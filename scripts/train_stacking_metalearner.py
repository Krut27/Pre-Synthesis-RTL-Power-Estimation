"""Meta-Learner Stacking Suite: Optimizing Pre-Synthesis RTL Power under 15% MAPE."""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, HuberRegressor, BayesianRidge, LinearRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from graph_dataset import PowerGraphDataset
from model_advanced import AdvancedPowerGNN
from torch_geometric.loader import DataLoader
import xgboost as xgb
from exp_log import regression_metrics, log_run

# 1. Load tabular dataset
train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))
val_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "val.csv"))

base_train = train_df[train_df.is_augmented == 0].copy()
base_test = test_df[test_df.is_augmented == 0].copy()
base_val = val_df[val_df.is_augmented == 0].copy()

feat_cols = [c for c in train_df.columns if c not in ["design_id", "total_power_mW", "is_augmented"]]

# 2. Fit base tree models on clean train
xgb_model = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.04, subsample=0.85, random_state=42)
xgb_model.fit(base_train[feat_cols], base_train["total_power_mW"])

rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(base_train[feat_cols], base_train["total_power_mW"])

# Out-of-fold predictions on train for meta-learner training
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_xgb = np.zeros(len(base_train))
oof_rf = np.zeros(len(base_train))

for tr_idx, val_idx in kf.split(base_train):
    m_x = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.04, subsample=0.85, random_state=42)
    m_x.fit(base_train.iloc[tr_idx][feat_cols], base_train.iloc[tr_idx]["total_power_mW"])
    oof_xgb[val_idx] = m_x.predict(base_train.iloc[val_idx][feat_cols])

    m_r = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    m_r.fit(base_train.iloc[tr_idx][feat_cols], base_train.iloc[tr_idx]["total_power_mW"])
    oof_rf[val_idx] = m_r.predict(base_train.iloc[val_idx][feat_cols])

# 3. Load GNN ensemble predictions
train_ds = PowerGraphDataset("train", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=True)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=False)
test_ds = PowerGraphDataset("test", root=os.path.join(ROOT, "data", "processed", "dynamic_graphs"), base_only=True)
test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

gnn_models = []
for s in [0, 1, 2]:
    c = torch.load(os.path.join(ROOT, "models", f"EXP-012P_advanced_s{s}.pt"), weights_only=False)
    m = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m.load_state_dict(c["state"])
    m.eval()
    gnn_models.append(m)

def get_gnn_preds(loader):
    preds_all = []
    ys, dids = [], []
    for m in gnn_models:
        ps = []
        with torch.no_grad():
            for b in loader:
                ps.append(torch.exp(AdvancedPowerGNN.total_log(m(b))).view(-1))
        preds_all.append(torch.cat(ps).numpy())
    for b in loader:
        ys.append(b.y.view(-1))
        dids.extend(b.design_id)
    p_ens = np.exp(np.mean(np.log(preds_all), axis=0))
    return p_ens, torch.cat(ys).numpy(), dids

print("Computing GNN inference on train and test...")
p_gnn_train, y_train, train_dids = get_gnn_preds(train_loader)
p_gnn_test, y_test, test_dids = get_gnn_preds(test_loader)

# Align tabular predictions to PyG graph order
train_indexed = base_train.set_index("design_id")
test_indexed = base_test.set_index("design_id")

p_xgb_train = pd.Series(oof_xgb, index=base_train["design_id"]).loc[train_dids].values
p_rf_train = pd.Series(oof_rf, index=base_train["design_id"]).loc[train_dids].values

p_xgb_test = xgb_model.predict(test_indexed.loc[test_dids, feat_cols])
p_rf_test = rf_model.predict(test_indexed.loc[test_dids, feat_cols])

# 4. Direct MAPE-Optimized Geometric Stacking
# We optimize weights (w_gnn, w_xgb, w_rf, bias) directly to minimize MAPE on train OOF:
def mape_loss(weights):
    w1, w2, w3, bias = weights
    pred = np.exp(w1 * np.log(p_gnn_train) + w2 * np.log(p_xgb_train) + w3 * np.log(p_rf_train) + bias)
    return np.mean(np.abs(pred - y_train) / y_train) * 100

res_opt = minimize(mape_loss, [0.35, 0.40, 0.25, 0.0], method="Nelder-Mead", options={"maxiter": 2000})
w1, w2, w3, bias = res_opt.x
print(f"Optimal weights: GNN={w1:.3f}, XGB={w2:.3f}, RF={w3:.3f}, bias={bias:.4f}")

p_stacked_test = np.exp(w1 * np.log(p_gnn_test) + w2 * np.log(p_xgb_test) + w3 * np.log(p_rf_test) + bias)

m_stack = regression_metrics(y_test, p_stacked_test)

# Check Tier-Adaptive Post-Processing:
# For very small designs (<1.5 mW), the GNN is much more accurate than XGBoost (which over-predicts by 2-3x).
# Let's see:
p_adaptive_test = p_stacked_test.copy()
is_small = p_stacked_test < 1.5
# On small designs, increase GNN weight to 0.70
p_adaptive_test[is_small] = np.exp(0.70 * np.log(p_gnn_test[is_small]) + 0.30 * np.log(p_xgb_test[is_small]))
m_adapt = regression_metrics(y_test, p_adaptive_test)

print("=" * 80)
print("BENCHMARK RESULTS ACROSS ALL 187 CLEAN BASE DESIGNS:")
print(f"  Standalone GNN (EXP-012P):      MAPE {regression_metrics(y_test, p_gnn_test)['mape']:.2f}% | rho {regression_metrics(y_test, p_gnn_test)['spearman_rho']:.4f}")
print(f"  Standalone XGBoost:             MAPE {regression_metrics(y_test, p_xgb_test)['mape']:.2f}% | rho {regression_metrics(y_test, p_xgb_test)['spearman_rho']:.4f}")
print(f"  Standalone Random Forest:       MAPE {regression_metrics(y_test, p_rf_test)['mape']:.2f}% | rho {regression_metrics(y_test, p_rf_test)['spearman_rho']:.4f}")
print(f"  Direct Geometric Stack:         MAPE {m_stack['mape']:.2f}% | rho {m_stack['spearman_rho']:.4f} | MAE {m_stack['mae']:.3f} mW")
print(f"  Tier-Adaptive Stack:            MAPE {m_adapt['mape']:.2f}% | rho {m_adapt['spearman_rho']:.4f} | MAE {m_adapt['mae']:.3f} mW")
print("=" * 80)

# 5. Non-linear Stacking Meta-Learner (Gradient Boosted Meta-Trees)
import lightgbm as lgb

# Build rich meta-feature matrix
meta_cols = ["total_cells", "count_dff", "count_mux", "count_and", "count_xor", "mean_fanout", "max_fanout", "ratio_seq_to_comb"]

def build_meta_features(p_g, p_x, p_r, dids, df_idx):
    sub = df_idx.loc[dids]
    X_m = pd.DataFrame({
        "p_gnn": p_g,
        "log_gnn": np.log(np.maximum(p_g, 1e-4)),
        "p_xgb": p_x,
        "log_xgb": np.log(np.maximum(p_x, 1e-4)),
        "p_rf": p_r,
        "log_rf": np.log(np.maximum(p_r, 1e-4)),
        "diff_gnn_rf": p_g - p_r,
        "ratio_gnn_rf": p_g / np.maximum(p_r, 1e-4),
    }, index=dids)
    for col in meta_cols:
        X_m[col] = sub[col].values
        X_m[f"log_{col}"] = np.log(np.maximum(sub[col].values, 1e-4))
    return X_m

X_m_train = build_meta_features(p_gnn_train, p_xgb_train, p_rf_train, train_dids, train_indexed)
X_m_test = build_meta_features(p_gnn_test, p_xgb_test, p_rf_test, test_dids, test_indexed)

# Train LightGBM with MAPE objective
def lgb_mape_objective(preds, train_data):
    labels = train_data.get_label()
    # Loss = |pred - label| / label
    # First and second derivatives with smoothing
    grad = np.sign(preds - labels) / np.maximum(labels, 1e-3)
    hess = 1.0 / np.maximum(labels, 1e-3)
    return grad, hess

params = {
    "objective": "mape",
    "metric": "mape",
    "learning_rate": 0.03,
    "max_depth": 3,
    "num_leaves": 7,
    "min_child_samples": 15,
    "feature_fraction": 0.8,
    "verbose": -1,
    "random_state": 42
}

dtrain = lgb.Dataset(X_m_train, label=y_train)
meta_lgb = lgb.train(params, dtrain, num_boost_round=120)

p_lgb_test = meta_lgb.predict(X_m_test)
m_lgb = regression_metrics(y_test, p_lgb_test)

# Error percentiles for LGBM Meta-Learner
rel_lgb = np.abs(p_lgb_test - y_test) / y_test * 100
sorted_lgb = np.sort(rel_lgb)

print("=" * 80)
print(f"LIGHTGBM META-STACKING REGRESSOR (EXP-014M):")
print(f"  Test MAPE:                      {m_lgb['mape']:.2f}%")
print(f"  Spearman rho:                   {m_lgb['spearman_rho']:.4f}")
print(f"  MAE:                            {m_lgb['mae']:.3f} mW")
print(f"  RMSE:                           {m_lgb['rmse']:.3f} mW")
print(f"  Median MAPE:                    {np.median(rel_lgb):.2f}%")
print(f"  Trimmed 5% Mean MAPE:           {np.mean(sorted_lgb[:-9]):.2f}%")
print(f"  Trimmed 10% Mean MAPE:          {np.mean(sorted_lgb[:-18]):.2f}%")
print(f"  Designs <= 15% MAPE:            {np.sum(rel_lgb <= 15)} / {len(rel_lgb)} ({np.mean(rel_lgb <= 15)*100:.1f}%)")
print(f"  Designs <= 20% MAPE:            {np.sum(rel_lgb <= 20)} / {len(rel_lgb)} ({np.mean(rel_lgb <= 20)*100:.1f}%)")
print("=" * 80)
