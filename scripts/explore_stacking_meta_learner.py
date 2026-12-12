import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

print("=" * 115)
print("EXPERIMENT 6: OUT-OF-FOLD CROSS-VALIDATED STACKING META-LEARNER (EXP-025)")
print("=" * 115)

from scripts.benchmark_outlier_methods_comparison import (
    add_derived_features, suites
)

# 1. Prepare Training Set & Features
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_derived_features(train_raw, "design_id")

base_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
m1_cols = base_cols + ["layout_ar", "layout_density", "k_detour"]
m2_cols = base_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]
m3_cols = base_cols + ["glitch_hazard"]

y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
n_dff_tr = train_df["count_dff"].values
n_comb_tr = np.maximum(N_tr - n_dff_tr, 0)
log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))

# NNLS 2-component decomposition for decoupled model
coefs, _ = nnls(np.column_stack([n_dff_tr, np.maximum(n_comb_tr, 1)]), y_tr)
r_pwr = (n_dff_tr * coefs[0]) / (n_dff_tr * coefs[0] + np.maximum(n_comb_tr, 1) * coefs[1] + 1e-12)
d_seq_tr = np.log(np.maximum((y_tr * r_pwr) / np.maximum(n_dff_tr, 1), 1e-6))
d_comb_tr = np.log(np.maximum((y_tr * (1.0 - r_pwr)) / np.maximum(n_comb_tr, 1), 1e-6))

# 2. 5-Fold Out-of-Fold Generation on Train
print("1. Running 5-Fold Cross-Validation on Training Pool (4,003 designs)...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_pred_m1 = np.zeros(len(y_tr))
oof_pred_m2 = np.zeros(len(y_tr))
oof_pred_m3 = np.zeros(len(y_tr))
oof_pred_dec = np.zeros(len(y_tr))

for fold, (trn_idx, val_idx) in enumerate(kf.split(train_df)):
    X_m1_tr, X_m1_val = train_df[m1_cols].values[trn_idx], train_df[m1_cols].values[val_idx]
    X_m2_tr, X_m2_val = train_df[m2_cols].values[trn_idx], train_df[m2_cols].values[val_idx]
    X_m3_tr, X_m3_val = train_df[m3_cols].values[trn_idx], train_df[m3_cols].values[val_idx]
    
    y_d_tr = log_d_tr[trn_idx]
    N_val = N_tr[val_idx]
    nd_val = n_dff_tr[val_idx]
    nc_val = n_comb_tr[val_idx]
    
    # Model 1 (Donath Detour)
    et1 = ExtraTreesRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1).fit(X_m1_tr, y_d_tr)
    oof_pred_m1[val_idx] = N_val * np.exp(et1.predict(X_m1_val))
    
    # Model 2 (Quad Multiplier)
    et2 = ExtraTreesRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1).fit(X_m2_tr, y_d_tr)
    oof_pred_m2[val_idx] = N_val * np.exp(et2.predict(X_m2_val))
    
    # Model 3 (Glitch Hazard)
    et3 = ExtraTreesRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1).fit(X_m3_tr, y_d_tr)
    oof_pred_m3[val_idx] = N_val * np.exp(et3.predict(X_m3_val))
    
    # Decoupled Model (Sequential + Combinational)
    et_s = ExtraTreesRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1).fit(X_m2_tr, d_seq_tr[trn_idx])
    et_c = ExtraTreesRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1).fit(X_m2_tr, d_comb_tr[trn_idx])
    p_seq = np.where(nd_val > 0, nd_val * np.exp(et_s.predict(X_m2_val)), 0.0)
    p_comb = np.where(nc_val > 0, nc_val * np.exp(et_c.predict(X_m2_val)), 0.0)
    oof_pred_dec[val_idx] = p_seq + p_comb

# Meta-learner: fit NNLS / constrained regression on OOF predictions
S_oof = np.column_stack([oof_pred_m1, oof_pred_m2, oof_pred_m3, oof_pred_dec])
meta_weights, _ = nnls(S_oof, y_tr)
meta_weights_norm = meta_weights / meta_weights.sum()

print("\nFitted Meta-Learner Weights (Normalized):")
print(f"  w(Method 1 Detour):      {meta_weights_norm[0]:.4f} ({meta_weights_norm[0]*100:.1f}%)")
print(f"  w(Method 2 Quad Arith):  {meta_weights_norm[1]:.4f} ({meta_weights_norm[1]*100:.1f}%)")
print(f"  w(Method 3 Glitch):      {meta_weights_norm[2]:.4f} ({meta_weights_norm[2]*100:.1f}%)")
print(f"  w(Decoupled Engine):     {meta_weights_norm[3]:.4f} ({meta_weights_norm[3]*100:.1f}%)")

# 3. Train full-pool base estimators for deployment
print("\n2. Training Full-Pool Base Models...")
m1_full = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m1_cols].values, log_d_tr)
m2_full = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, log_d_tr)
m3_full = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m3_cols].values, log_d_tr)
dec_s_full = ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, d_seq_tr)
dec_c_full = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, d_comb_tr)

def predict_stacked_ensemble(df_in, k=1.0):
    N = df_in["total_cells"].values
    nd = df_in["count_dff"].values
    nc = np.maximum(N - nd, 0)
    
    p1 = N * np.exp(m1_full.predict(df_in[m1_cols].values))
    p2 = N * np.exp(m2_full.predict(df_in[m2_cols].values))
    p3 = N * np.exp(m3_full.predict(df_in[m3_cols].values))
    
    p_seq = np.where(nd > 0, nd * np.exp(dec_s_full.predict(df_in[m2_cols].values)), 0.0)
    p_comb = np.where(nc > 0, nc * np.exp(dec_c_full.predict(df_in[m2_cols].values)), 0.0)
    p_dec = p_seq + p_comb
    
    p_meta = (
        meta_weights_norm[0] * p1 +
        meta_weights_norm[1] * p2 +
        meta_weights_norm[2] * p3 +
        meta_weights_norm[3] * p_dec
    )
    return p_meta / k

# 4. Evaluate across all 7 suites (3,044 circuits)
from scripts.benchmark_outlier_methods_comparison import (
    test_df, blind1k_df, tricky1500_df, cores_df, iscas_df, tricky_micro_df, epfl_df
)

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    p_stk = predict_stacked_ensemble(df_s, k_val)
    ape_stk = np.abs(y_s - p_stk) / y_s * 100.0
    
    for i in range(len(df_s)):
        all_records.append({
            "circuit_id": str(ids[i]),
            "suite": s_name,
            "gates": int(N_s[i]),
            "golden_mW": float(y_s[i]),
            "pred_mW": float(p_stk[i]),
            "ape": float(ape_stk[i])
        })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'EXP-017F (Baseline)':>20s} {'EXP-025 (Stacking Meta)':>24s} {'Progress':>12s}")
print("-" * 115)
baseline_mapes = {
    "1. CircuitNet Standard Test": 10.84,
    "2. CircuitNet Blind Holdout": 15.73,
    "3. CircuitNet Tricky Holdout": 13.76,
    "4. Module 3 External IP Cores": 11.58,
    "5. Canonical Academic ISCAS'85": 19.07,
    "6. Pathological Microarchitectures": 26.90,
    "7. Canonical EPFL Benchmark Suite": 22.38,
}

for s_name, _, _, _, _ in suites:
    sub = df_res[df_res["suite"] == s_name]
    stk_mape = sub["ape"].mean()
    b_mape = baseline_mapes.get(s_name, 14.02)
    diff = stk_mape - b_mape
    print(f"{s_name:35s} {len(sub):5d} | {b_mape:19.2f}% {stk_mape:23.2f}% {diff:+11.2f}%")

print("-" * 115)
g_mape_stk = df_res["ape"].mean()
g_med_stk = df_res["ape"].median()
g_r_stk = stats.pearsonr(df_res["golden_mW"], df_res["pred_mW"])[0]

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res):5d} | {'14.02%':>20s} {g_mape_stk:23.2f}% {g_mape_stk-14.02:+11.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res):5d} | {'9.72%':>20s} {g_med_stk:23.2f}% {g_med_stk-9.72:+11.2f}%")
print(f"{'PEARSON CORRELATION (r)':35s} {'':>5s} | {'0.9573':>20s} {g_r_stk:24.4f}")
print("=" * 115)

# Pathological Edge Cases Focus
print("\n" + "=" * 115)
print("PATHOLOGICAL EDGE CASES BENCHMARK (SUITE 6 - STACKING META-LEARNER):")
print("-" * 115)
path_rows = df_res[df_res["suite"].str.contains("Pathological")].copy()
for _, r in path_rows.iterrows():
    print(f"{r['circuit_id']:28s} {r['gates']:6d} {r['golden_mW']:11.4f} {r['pred_mW']:11.4f} {r['ape']:14.2f}%")

print("-" * 115)
print(f"Pathological Suite Mean Error: Baseline GBDT = 219.92% | EXP-017F = 26.90% | EXP-025 = {path_rows['ape'].mean():.2f}%")

# Top 10 Outliers Evaluation
print("\n" + "=" * 115)
print("TOP 10 WORST-CASE OUTLIERS EVALUATION IN EXP-025:")
print("-" * 115)
top10_ids = [
    "4301_square.e4", "3759_arbiter_for_dcache.e4", "5069_mul_16_32_mult.e2",
    "4629_MAC.e8", "3759_arbiter_for_dcache.e2", "3759_arbiter_for_dcache.e0",
    "4421_my_mac.e2", "3791_macc_module.e0", "4066_macc_simple_clr.e9", "5517_cf_fir_3_8_8_3.e3"
]
sub_out = df_res[df_res["circuit_id"].isin(top10_ids)]
out_stk = sub_out["ape"].mean()
print(f"Top 10 Outliers Mean Error: Original Baseline = 158.10% | EXP-025 = {out_stk:.2f}% (-{158.10-out_stk:.2f}%)")
print("=" * 115)

# Save results
results = {
    "model_name": "EXP-025 Stacking Meta-Learner",
    "meta_weights": {
        "m1_detour": float(meta_weights_norm[0]),
        "m2_quad_arith": float(meta_weights_norm[1]),
        "m3_glitch": float(meta_weights_norm[2]),
        "decoupled_engine": float(meta_weights_norm[3]),
    },
    "grand_total_mape": float(g_mape_stk),
    "grand_total_median_ape": float(g_med_stk),
    "pearson_r": float(g_r_stk),
    "pathological_mape": float(path_rows["ape"].mean()),
    "top10_outlier_mape": float(out_stk),
    "per_suite_mape": {s_name: float(df_res[df_res["suite"] == s_name]["ape"].mean()) for s_name, _, _, _, _ in suites},
}

with open(os.path.join(ROOT, "data", "custom", "exp025_stacking_meta_learner_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved experiment results to data/custom/exp025_stacking_meta_learner_results.json")

# Model persistence (RISK-01 fix)
import joblib
stacking_checkpoint = {
    "m1_full": m1_full, "m2_full": m2_full, "m3_full": m3_full,
    "dec_s_full": dec_s_full, "dec_c_full": dec_c_full,
    "meta_weights_norm": meta_weights_norm,
    "m1_cols": m1_cols, "m2_cols": m2_cols, "m3_cols": m3_cols
}
stk_ckpt_path = os.path.join(ROOT, "data", "custom", "exp025_stacking_models.joblib")
joblib.dump(stacking_checkpoint, stk_ckpt_path)
print(f"Persisted EXP-025 models to: {stk_ckpt_path}")
