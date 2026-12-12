"""Ablation test: Compare full post-synthesis features vs PURE PRE-SYNTHESIS features only.

Evaluates on the exact same 3,044 circuits across all 7 benchmark suites.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from scripts.benchmark_outlier_methods_comparison import (
    add_derived_features, suites
)

# 1. Load Train Dataset
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_derived_features(train_raw, "design_id")

# All candidate features in Method 2
base_feature_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
all_m2_cols = base_feature_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]

# Define strictly POST-synthesis features to drop:
POST_SYNTH_FEATURES = [
    "mean_drive_strength", "max_drive_strength",
    "count_aoi_oai", "count_inv", "count_buf",
    "mean_fanout", "max_fanout", "sum_fanout"
]

# Define PURE PRE-SYNTHESIS features:
pure_presynth_cols = [c for c in all_m2_cols if c not in POST_SYNTH_FEATURES]

print("=" * 100)
print(f"All Features (Reference Ceiling): {len(all_m2_cols)} features")
print(f"Post-Synthesis Features Dropped:  {len(POST_SYNTH_FEATURES)} features -> {POST_SYNTH_FEATURES}")
print(f"Pure Pre-Synthesis Features:      {len(pure_presynth_cols)} features -> {pure_presynth_cols}")
print("=" * 100)

y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))

# Model training factory
def train_ensemble(X_tr, y_density):
    et = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(X_tr, y_density)
    cb = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(X_tr, y_density)
    xgb = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X_tr, y_density)
    hgb = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X_tr, y_density)
    return et, cb, xgb, hgb

def predict_ensemble(models, X, N):
    et, cb, xgb, hgb = models
    d = np.exp(0.85*et.predict(X) + 0.05*cb.predict(X) + 0.05*xgb.predict(X) + 0.05*hgb.predict(X))
    return N * d

# 2. Train Model A: Reference (All Features)
print("\n1. Training Model A: Reference Model (Post-Synthesis + Method 2, 23 features)...")
t0 = time.time()
m_ref = train_ensemble(train_df[all_m2_cols].values, log_d_tr)
print(f"Done in {time.time()-t0:.1f}s")

# 3. Train Model B: Pure Pre-Synthesis Only
print("2. Training Model B: PURE PRE-SYNTHESIS Features Only (15 features)...")
t0 = time.time()
m_pre = train_ensemble(train_df[pure_presynth_cols].values, log_d_tr)
print(f"Done in {time.time()-t0:.1f}s")

# 4. Evaluate across all 7 suites (3,044 circuits)
results_comparison = []

print("\n" + "=" * 110)
print(f"{'Benchmark Suite':32s} {'N':>5s} | {'Model A (Post-Synth)':>20s} {'Model B (Pure Pre-Synth)':>25s} {'Delta MAPE':>12s}")
print("-" * 110)

all_ape_a = []
all_ape_b = []
all_y = []
all_pred_a = []
all_pred_b = []

for s_name, df_s, y_s, k_val, id_col in suites:
    N_s = df_s["total_cells"].values
    
    # Predict Model A
    pred_a = predict_ensemble(m_ref, df_s[all_m2_cols].values, N_s) / k_val
    ape_a = np.abs(y_s - pred_a) / y_s * 100.0
    
    # Predict Model B
    pred_b = predict_ensemble(m_pre, df_s[pure_presynth_cols].values, N_s) / k_val
    ape_b = np.abs(y_s - pred_b) / y_s * 100.0
    
    mape_a = float(np.mean(ape_a))
    mape_b = float(np.mean(ape_b))
    delta = mape_b - mape_a
    
    all_ape_a.extend(ape_a)
    all_ape_b.extend(ape_b)
    all_y.extend(y_s)
    all_pred_a.extend(pred_a)
    all_pred_b.extend(pred_b)
    
    results_comparison.append({
        "suite": s_name,
        "n": len(y_s),
        "mape_model_a_post": mape_a,
        "mape_model_b_pre": mape_b,
        "delta": delta
    })
    
    delta_str = f"+{delta:.2f}%" if delta > 0 else f"{delta:.2f}%"
    print(f"{s_name:32s} {len(y_s):5d} | {mape_a:19.2f}% {mape_b:24.2f}% {delta_str:>12s}")

grand_mape_a = float(np.mean(all_ape_a))
grand_mape_b = float(np.mean(all_ape_b))
grand_med_a = float(np.median(all_ape_a))
grand_med_b = float(np.median(all_ape_b))

from scipy import stats
r_a, _ = stats.pearsonr(all_y, all_pred_a)
r_b, _ = stats.pearsonr(all_y, all_pred_b)

print("=" * 110)
print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':32s} {len(all_y):5d} | {grand_mape_a:19.2f}% {grand_mape_b:24.2f}% {grand_mape_b - grand_mape_a:+11.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':32s} {len(all_y):5d} | {grand_med_a:19.2f}% {grand_med_b:24.2f}% {grand_med_b - grand_med_a:+11.2f}%")
print(f"{'PEARSON CORRELATION (r)':32s}       | {r_a:19.4f}  {r_b:24.4f}  {r_b - r_a:+11.4f}")
print("=" * 110)

# Save comparison results
out_json = os.path.join(ROOT, "data", "custom", "presynth_vs_postsynth_ablation_results.json")
with open(out_json, "w") as f:
    json.dump({
        "model_a_post_synthesis": {"grand_mape": grand_mape_a, "median_ape": grand_med_a, "pearson_r": r_a, "features": all_m2_cols},
        "model_b_pure_presynthesis": {"grand_mape": grand_mape_b, "median_ape": grand_med_b, "pearson_r": r_b, "features": pure_presynth_cols},
        "suite_breakdown": results_comparison
    }, f, indent=2)

print(f"\nSaved ablation comparison to: {out_json}")
