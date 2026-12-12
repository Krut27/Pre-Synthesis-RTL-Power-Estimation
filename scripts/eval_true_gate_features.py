import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORES_DIR = os.path.join(ROOT, "data", "custom", "cores")
TRAIN_CSV = os.path.join(ROOT, "data", "processed", "train.csv")
FEAT_CSV = os.path.join(CORES_DIR, "cores_gate_level_features.csv")
GT_CSV = os.path.join(CORES_DIR, "module3_ground_truth_power.csv")

train_df = pd.read_csv(TRAIN_CSV)
feat_df = pd.read_csv(FEAT_CSV).set_index("design_id")
gt_df = pd.read_csv(GT_CSV).set_index("core_id")

ignore_cols = ["design_id", "total_power_mW"]
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

X_train = train_df[feature_cols].values
log_y_train = np.log(np.maximum(train_df["total_power_mW"].values, 1e-4))

print("Training log-target models on CircuitNet training set...")
et = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(X_train, log_y_train)
cb = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(X_train, log_y_train)
xgb = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X_train, log_y_train)
hgb = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X_train, log_y_train)

# Predict on true gate features
X_test = feat_df[feature_cols].values
p_et = np.exp(et.predict(X_test))
p_cb = np.exp(cb.predict(X_test))
p_xgb = np.exp(xgb.predict(X_test))
p_hgb = np.exp(hgb.predict(X_test))

# Re-normalized 4-way blend weights
p_blend = np.exp(0.8763 * np.log(p_et) + 0.0515 * np.log(p_cb) + 0.0515 * np.log(p_xgb) + 0.0206 * np.log(p_hgb))

results = []
print("\n" + "=" * 105)
print(f"{'Core ID':<15} | {'Gates':<5} | {'Golden GT':<10} | {'EXP-017F':<10} | {'ExtraTrees':<10} | {'CatBoost':<10} | {'APE (%)':<8}")
print("-" * 105)

for i, cid in enumerate(feat_df.index):
    if cid not in gt_df.index:
        continue
    gt = gt_df.loc[cid, "golden_total_power_mW"]
    pred = p_blend[i]
    ape = abs(pred - gt) / gt * 100.0
    results.append({
        "core_id": cid,
        "gates": feat_df.loc[cid, "total_cells"],
        "golden_gt_mW": gt,
        "pred_mW": pred,
        "ape": ape
    })
    print(f"{cid:<15} | {feat_df.loc[cid, 'total_cells']:>5} | {gt:>8.4f} mW | {pred:>8.4f} mW | {p_et[i]:>8.4f} mW | {p_cb[i]:>8.4f} mW | {ape:>6.2f}%")

print("=" * 105)
res_df = pd.DataFrame(results)

# Macro regime (>= 450 gates)
macro_mask = res_df["gates"] >= 450
macro_df = res_df[macro_mask]
print(f"\nMacro Functional Regime (>= 450 gates, N={len(macro_df)}):")
print(f"  MAPE: {macro_df['ape'].mean():.2f}%")
print(f"  Median APE: {macro_df['ape'].median():.2f}%")
print(f"  MAE: {np.mean(np.abs(macro_df['pred_mW'] - macro_df['golden_gt_mW'])):.4f} mW")
rho, _ = stats.spearmanr(macro_df['pred_mW'], macro_df['golden_gt_mW'])
print(f"  Spearman rho: {rho:.4f}")

# Overall
print(f"\nOverall Dataset (N={len(res_df)}):")
print(f"  MAPE: {res_df['ape'].mean():.2f}%")
print(f"  Median APE: {res_df['ape'].median():.2f}%")
print(f"  MAE: {np.mean(np.abs(res_df['pred_mW'] - res_df['golden_gt_mW'])):.4f} mW")
rho_all, _ = stats.spearmanr(res_df['pred_mW'], res_df['golden_gt_mW'])
print(f"  Spearman rho: {rho_all:.4f}")

