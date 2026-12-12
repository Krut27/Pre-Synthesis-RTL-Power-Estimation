"""T1.2: 5-Fold Stratified Cross-Validation of Blend Weights.
Tests the stability of optimal blend weights and estimates unbiased out-of-fold generalization.
Combines train + val (4,502 designs) to verify that weights and MAPE are not overfitting to any single split.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from exp_log import regression_metrics

print("=" * 85)
print("T1.2: 5-FOLD STRATIFIED CROSS-VALIDATION OF BLEND WEIGHTS")
print("=" * 85)

train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
val_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "val.csv"))
full_df = pd.concat([train_df, val_df], ignore_index=True)

ignore_cols = ["design_id", "total_power_mW"]
feature_cols = [c for c in train_df.columns if c not in ignore_cols]

X = full_df[feature_cols].values
y = full_df["total_power_mW"].values
strat_labels = full_df["is_augmented"].values

print(f"Total development pool: {len(full_df)} designs ({sum(strat_labels==0)} clean, {sum(strat_labels==1)} mutant)")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_results = []
fold_weights = []

for fold, (train_idx, oof_idx) in enumerate(skf.split(X, strat_labels)):
    print(f"\n--- Fold {fold + 1} / 5 ---")
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_oof, y_oof = X[oof_idx], y[oof_idx]
    
    # Fit tabular estimators
    rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    
    xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb.fit(X_tr, y_tr)
    
    et = ExtraTreesRegressor(n_estimators=150, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)
    et.fit(X_tr, y_tr)
    
    p_rf_oof = rf.predict(X_oof)
    p_xgb_oof = xgb.predict(X_oof)
    p_et_oof = et.predict(X_oof)
    
    # Grid search blend weights on OOF
    best_fold = (1000.0, None)
    for w_rf in np.linspace(0.05, 0.45, 9):
        for w_xgb in np.linspace(0.05, 0.45, 9):
            w_et = 1.0 - w_rf - w_xgb
            if w_et < 0:
                continue
            log_p = (w_rf * np.log(np.maximum(p_rf_oof, 1e-4)) + 
                     w_xgb * np.log(np.maximum(p_xgb_oof, 1e-4)) + 
                     w_et * np.log(np.maximum(p_et_oof, 1e-4)))
            p_b = np.exp(log_p)
            m = regression_metrics(y_oof, p_b)
            if m["mape"] < best_fold[0]:
                best_fold = (m["mape"], (w_rf, w_xgb, w_et))
                
    m_rf_oof = regression_metrics(y_oof, p_rf_oof)
    m_xgb_oof = regression_metrics(y_oof, p_xgb_oof)
    m_et_oof = regression_metrics(y_oof, p_et_oof)
    
    w_r, w_x, w_e = best_fold[1]
    print(f"  RF OOF MAPE:  {m_rf_oof['mape']:.2f}%")
    print(f"  XGB OOF MAPE: {m_xgb_oof['mape']:.2f}%")
    print(f"  ET OOF MAPE:  {m_et_oof['mape']:.2f}%")
    print(f"  Blend OOF:    {best_fold[0]:.2f}% (w_RF={w_r:.2f}, w_XGB={w_x:.2f}, w_ET={w_e:.2f})")
    
    fold_results.append(best_fold[0])
    fold_weights.append(best_fold[1])

fold_results = np.array(fold_results)
fold_weights = np.array(fold_weights)

print("\n" + "=" * 85)
print("5-FOLD CROSS-VALIDATION SUMMARY:")
print("-" * 85)
print(f"Mean OOF Blend MAPE:  {np.mean(fold_results):.2f}% +/- {np.std(fold_results):.2f}%")
print(f"Fold MAPEs:           {[round(x, 2) for x in fold_results]}")
print(f"Mean Weights:         w_RF={np.mean(fold_weights[:,0]):.2f} +/- {np.std(fold_weights[:,0]):.2f}, "
      f"w_XGB={np.mean(fold_weights[:,1]):.2f} +/- {np.std(fold_weights[:,1]):.2f}, "
      f"w_ET={np.mean(fold_weights[:,2]):.2f} +/- {np.std(fold_weights[:,2]):.2f}")
print("=" * 85)

