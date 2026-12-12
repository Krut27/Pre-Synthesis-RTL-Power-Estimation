"""Honest Evaluation with Strict Group Split (Zero Base-Design Leakage).

Evaluates generalization to completely unseen RTL base designs by grouping
mutants (e.g., 2553_...e0, 2553_...e1) together so no base family appears
in both train and test.

Evaluates both:
1. Pure Pre-Synthesis Features (15 RTL-level features)
2. Fast Mapped Reference Ceiling (23 features)
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from scripts.benchmark_outlier_methods_comparison import add_derived_features

# 1. Load all processed data
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
val_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "val.csv"))
test_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))

all_df = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)
all_df = add_derived_features(all_df, "design_id")

# Extract base family
all_df["base_family"] = all_df["design_id"].apply(lambda x: str(x).split(".e")[0])
groups = all_df["base_family"].values

print("=" * 80)
print("STRICT GROUP SPLIT EVALUATION (ZERO BASE-DESIGN LEAKAGE)")
print(f"Total Circuit Samples: {len(all_df)}")
print(f"Unique RTL Base Families: {len(np.unique(groups))}")
print("=" * 80)

# Feature sets
base_feature_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
all_m2_cols = base_feature_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]

POST_SYNTH_FEATURES = [
    "mean_drive_strength", "max_drive_strength",
    "count_aoi_oai", "count_inv", "count_buf",
    "mean_fanout", "max_fanout", "sum_fanout"
]
pure_presynth_cols = [c for c in all_m2_cols if c not in POST_SYNTH_FEATURES]

print(f"Feature Set A (Fast Mapped Ceiling): {len(all_m2_cols)} features")
print(f"Feature Set B (Pure Pre-Synthesis):  {len(pure_presynth_cols)} features")

y_all = all_df["total_power_mW"].values
N_all = all_df["total_cells"].values

gkf = GroupKFold(n_splits=5)

results = {
    "total_circuits": len(all_df),
    "unique_families": int(len(np.unique(groups))),
    "n_splits": 5,
    "pure_presynth": {
        "features": pure_presynth_cols,
        "fold_mapes": [],
        "overall_mape": None,
        "pearson_r": None,
        "r2": None
    },
    "mapped_ceiling": {
        "features": all_m2_cols,
        "fold_mapes": [],
        "overall_mape": None,
        "pearson_r": None,
        "r2": None
    }
}

y_true_all = []
pred_pre_all = []
pred_map_all = []

fold = 1
for train_idx, test_idx in gkf.split(all_df, groups=groups):
    t0 = time.time()
    
    # Verify zero leakage
    train_fams = set(groups[train_idx])
    test_fams = set(groups[test_idx])
    leakage = len(train_fams.intersection(test_fams))
    assert leakage == 0, f"Leakage detected in fold {fold}: {leakage} families"
    
    y_tr, y_te = y_all[train_idx], y_all[test_idx]
    N_tr, N_te = N_all[train_idx], N_all[test_idx]
    
    log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))
    
    # Train Pure Pre-Synthesis
    X_tr_pre = all_df.iloc[train_idx][pure_presynth_cols].values
    X_te_pre = all_df.iloc[test_idx][pure_presynth_cols].values
    
    et_pre = ExtraTreesRegressor(n_estimators=150, max_depth=18, random_state=42, n_jobs=-1).fit(X_tr_pre, log_d_tr)
    cb_pre = CatBoostRegressor(iterations=300, depth=7, learning_rate=0.05, random_seed=42, verbose=0).fit(X_tr_pre, log_d_tr)
    xgb_pre = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.04, random_state=42, n_jobs=-1).fit(X_tr_pre, log_d_tr)
    
    pred_d_pre = np.exp(0.80 * et_pre.predict(X_te_pre) + 0.10 * cb_pre.predict(X_te_pre) + 0.10 * xgb_pre.predict(X_te_pre))
    pred_p_pre = N_te * pred_d_pre
    
    mape_pre = np.mean(np.abs(y_te - pred_p_pre) / y_te) * 100.0
    results["pure_presynth"]["fold_mapes"].append(float(mape_pre))
    
    # Train Mapped Ceiling
    X_tr_map = all_df.iloc[train_idx][all_m2_cols].values
    X_te_map = all_df.iloc[test_idx][all_m2_cols].values
    
    et_map = ExtraTreesRegressor(n_estimators=150, max_depth=18, random_state=42, n_jobs=-1).fit(X_tr_map, log_d_tr)
    cb_map = CatBoostRegressor(iterations=300, depth=7, learning_rate=0.05, random_seed=42, verbose=0).fit(X_tr_map, log_d_tr)
    xgb_map = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.04, random_state=42, n_jobs=-1).fit(X_tr_map, log_d_tr)
    
    pred_d_map = np.exp(0.80 * et_map.predict(X_te_map) + 0.10 * cb_map.predict(X_te_map) + 0.10 * xgb_map.predict(X_te_map))
    pred_p_map = N_te * pred_d_map
    
    mape_map = np.mean(np.abs(y_te - pred_p_map) / y_te) * 100.0
    results["mapped_ceiling"]["fold_mapes"].append(float(mape_map))
    
    y_true_all.extend(y_te)
    pred_pre_all.extend(pred_p_pre)
    pred_map_all.extend(pred_p_map)
    
    print(f"Fold {fold} ({len(test_idx)} circuits, {len(test_fams)} families): "
          f"Pre-Synth MAPE = {mape_pre:.2f}% | Mapped Ceiling MAPE = {mape_map:.2f}% | Elapsed: {time.time()-t0:.1f}s")
    fold += 1

y_true_all = np.array(y_true_all)
pred_pre_all = np.array(pred_pre_all)
pred_map_all = np.array(pred_map_all)

# Aggregate metrics
results["pure_presynth"]["overall_mape"] = float(np.mean(np.abs(y_true_all - pred_pre_all) / y_true_all) * 100.0)
results["pure_presynth"]["pearson_r"] = float(pearsonr(y_true_all, pred_pre_all)[0])
results["pure_presynth"]["r2"] = float(r2_score(y_true_all, pred_pre_all))

results["mapped_ceiling"]["overall_mape"] = float(np.mean(np.abs(y_true_all - pred_map_all) / y_true_all) * 100.0)
results["mapped_ceiling"]["pearson_r"] = float(pearsonr(y_true_all, pred_map_all)[0])
results["mapped_ceiling"]["r2"] = float(r2_score(y_true_all, pred_map_all))

print("\n" + "=" * 80)
print("FINAL STRICT GROUP-SPLIT OUT-OF-FAMILY GENERALIZATION SUMMARY")
print("-" * 80)
print(f"Pure Pre-Synthesis Features (15 cols):")
print(f"  Overall Out-of-Family MAPE : {results['pure_presynth']['overall_mape']:.2f}%")
print(f"  Pearson Correlation (r)    : {results['pure_presynth']['pearson_r']:.4f}")
print(f"  R-squared (R2)             : {results['pure_presynth']['r2']:.4f}")
print("-" * 80)
print(f"Fast Mapped Reference Ceiling (23 cols):")
print(f"  Overall Out-of-Family MAPE : {results['mapped_ceiling']['overall_mape']:.2f}%")
print(f"  Pearson Correlation (r)    : {results['mapped_ceiling']['pearson_r']:.4f}")
print(f"  R-squared (R2)             : {results['mapped_ceiling']['r2']:.4f}")
print("=" * 80)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
out_file = os.path.join(ROOT, "results", "group_split_evaluation_results.json")
with open(out_file, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved honest group split results to: {out_file}")
