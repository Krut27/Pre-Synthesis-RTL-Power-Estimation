import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

print("=" * 115)
print("EXPERIMENT 4: ADAPTIVE BLENDED META-LEARNER (EXP-023: EXP-017F + EXP-018D + METHOD 2)")
print("=" * 115)

from scripts.benchmark_outlier_methods_comparison import (
    add_derived_features, suites,
    test_raw, blind1k_raw, tricky1500_raw, cores_feat_raw, iscas_raw, tricky_micro_raw, epfl_raw
)

# 1. Feature sets
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_derived_features(train_raw)

base_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
m2_cols = base_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]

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

# A. Train Stream 1: Single-Stream Power-Density (Winner Method 2)
print("\n1. Training Single-Stream Ensemble (EXP-017F + Method 2)...")
et_single = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, log_d_tr)
cb_single = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[m2_cols].values, log_d_tr)
xgb_single = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, log_d_tr)
hgb_single = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(train_df[m2_cols].values, log_d_tr)

# B. Train Stream 2: Decoupled Sequential-Combinational Engine (EXP-018D + Method 2)
print("2. Training Decoupled Sequential/Combinational Engine (EXP-018D + Method 2)...")
et_seq = ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, d_seq_tr)
cb_seq = CatBoostRegressor(iterations=300, depth=7, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[m2_cols].values, d_seq_tr)
et_comb = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, d_comb_tr)
cb_comb = CatBoostRegressor(iterations=400, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[m2_cols].values, d_comb_tr)

# Predictors
def predict_single(df_in, k=1.0):
    X = df_in[m2_cols].values
    N = df_in["total_cells"].values
    d = np.exp(0.85*et_single.predict(X) + 0.05*cb_single.predict(X) + 0.05*xgb_single.predict(X) + 0.05*hgb_single.predict(X))
    return (N * d) / k

def predict_decoupled(df_in, k=1.0):
    X = df_in[m2_cols].values
    nd = df_in["count_dff"].values
    nc = np.maximum(df_in["total_cells"].values - nd, 0)
    p_seq = np.where(nd > 0, nd * np.exp(0.85*et_seq.predict(X) + 0.15*cb_seq.predict(X)), 0.0)
    p_comb = np.where(nc > 0, nc * np.exp(0.85*et_comb.predict(X) + 0.15*cb_comb.predict(X)), 0.0)
    return (p_seq + p_comb) / k

def predict_adaptive_blend(df_in, k=1.0):
    p_s = predict_single(df_in, k)
    p_d = predict_decoupled(df_in, k)
    
    # Adaptive gate: sequential ratio
    r_seq = (df_in["count_dff"].values / np.maximum(df_in["total_cells"].values, 1.0))
    
    # Sigmoidal blending weight: for r_seq > 0.25 (highly sequential / shift reg), weight decoupled stream heavily
    # for r_seq < 0.10 (predominantly combinational), weight single-stream heavily
    w_decoupled = 1.0 / (1.0 + np.exp(-12.0 * (r_seq - 0.25)))
    
    p_blend = (1.0 - w_decoupled) * p_s + w_decoupled * p_d
    return p_blend

# Test datasets
from scripts.benchmark_outlier_methods_comparison import (
    test_df, blind1k_df, tricky1500_df, cores_df, iscas_df, tricky_micro_df, epfl_df
)

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    ps = predict_single(df_s, k_val)
    pd_ = predict_decoupled(df_s, k_val)
    pb = predict_adaptive_blend(df_s, k_val)
    
    ape_s = np.abs(y_s - ps) / y_s * 100.0
    ape_d = np.abs(y_s - pd_) / y_s * 100.0
    ape_b = np.abs(y_s - pb) / y_s * 100.0
    
    for i in range(len(df_s)):
        all_records.append({
            "circuit_id": str(ids[i]),
            "suite": s_name,
            "gates": int(N_s[i]),
            "dff": int(df_s["count_dff"].values[i]),
            "golden_mW": float(y_s[i]),
            "pred_single": float(ps[i]),
            "ape_single": float(ape_s[i]),
            "pred_decoupled": float(pd_[i]),
            "ape_decoupled": float(ape_d[i]),
            "pred_blend": float(pb[i]),
            "ape_blend": float(ape_b[i])
        })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 125)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'Single (Method 2)':>18s} {'Decoupled (18D+M2)':>20s} {'Adaptive Blend':>18s}")
print("-" * 125)
for s_name, _, _, _, _ in suites:
    sub = df_res[df_res["suite"] == s_name]
    s_mape = sub["ape_single"].mean()
    d_mape = sub["ape_decoupled"].mean()
    b_mape = sub["ape_blend"].mean()
    print(f"{s_name:35s} {len(sub):5d} | {s_mape:17.2f}% {d_mape:19.2f}% {b_mape:17.2f}%")

print("-" * 125)
g_s = df_res["ape_single"].mean()
g_d = df_res["ape_decoupled"].mean()
g_b = df_res["ape_blend"].mean()

med_s = df_res["ape_single"].median()
med_d = df_res["ape_decoupled"].median()
med_b = df_res["ape_blend"].median()

r_s = stats.pearsonr(df_res["golden_mW"], df_res["pred_single"])[0]
r_d = stats.pearsonr(df_res["golden_mW"], df_res["pred_decoupled"])[0]
r_b = stats.pearsonr(df_res["golden_mW"], df_res["pred_blend"])[0]

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res):5d} | {g_s:17.2f}% {g_d:19.2f}% {g_b:17.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res):5d} | {med_s:17.2f}% {med_d:19.2f}% {med_b:17.2f}%")
print(f"{'PEARSON CORRELATION (r)':35s} {'':>5s} | {r_s:18.4f} {r_d:20.4f} {r_b:18.4f}")
print("=" * 125)

# Pathological Edge Cases Focus (Suite 6)
print("\n" + "=" * 125)
print("PATHOLOGICAL EDGE CASES BENCHMARK (SUITE 6 - EXACT CIRCUIT BREAKDOWN):")
print("-" * 125)
print(f"{'Circuit Identifier':28s} {'Gates':>6s} {'DFF':>5s} {'Golden(mW)':>11s} {'Single M2 APE':>16s} {'Decoupled APE':>16s} {'Adaptive APE':>15s}")
print("-" * 125)
path_rows = df_res[df_res["suite"].str.contains("Pathological")].copy()
for _, r in path_rows.iterrows():
    print(f"{r['circuit_id']:28s} {r['gates']:6d} {r['dff']:5d} {r['golden_mW']:11.4f} {r['ape_single']:15.2f}% {r['ape_decoupled']:15.2f}% {r['ape_blend']:14.2f}%")

# Top 10 Outliers Evaluation
print("\n" + "=" * 125)
print("TOP 10 WORST-CASE OUTLIERS EVALUATION:")
print("-" * 125)
top10_ids = [
    "4301_square.e4", "3759_arbiter_for_dcache.e4", "5069_mul_16_32_mult.e2",
    "4629_MAC.e8", "3759_arbiter_for_dcache.e2", "3759_arbiter_for_dcache.e0",
    "4421_my_mac.e2", "3791_macc_module.e0", "4066_macc_simple_clr.e9", "5517_cf_fir_3_8_8_3.e3"
]
sub_out = df_res[df_res["circuit_id"].isin(top10_ids)]
out_s = sub_out["ape_single"].mean()
out_d = sub_out["ape_decoupled"].mean()
out_b = sub_out["ape_blend"].mean()

print(f"Top 10 Outliers Mean Error: Single M2 = {out_s:.2f}% | Decoupled = {out_d:.2f}% | Adaptive Blend = {out_b:.2f}%")
print("=" * 125)

# Save results to JSON
results = {
    "Single (EXP-017F+M2)": {"grand_mape": float(g_s), "median_ape": float(med_s), "r": float(r_s), "top10_outlier_mape": float(out_s)},
    "Decoupled (EXP-018D+M2)": {"grand_mape": float(g_d), "median_ape": float(med_d), "r": float(r_d), "top10_outlier_mape": float(out_d)},
    "Adaptive Blend (EXP-023)": {"grand_mape": float(g_b), "median_ape": float(med_b), "r": float(r_b), "top10_outlier_mape": float(out_b)},
    "pathological_edge_cases": path_rows.to_dict(orient="records"),
    "top10_outliers": sub_out.to_dict(orient="records")
}
with open(os.path.join(ROOT, "data", "custom", "adaptive_blend_experiment_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved adaptive blend experiment results to: data/custom/adaptive_blend_experiment_results.json")

# Model persistence (RISK-01 fix)
import joblib
models_checkpoint = {
    "et_single": et_single, "cb_single": cb_single, "xgb_single": xgb_single, "hgb_single": hgb_single,
    "et_seq": et_seq, "cb_seq": cb_seq, "et_comb": et_comb, "cb_comb": cb_comb,
    "m2_cols": m2_cols
}
model_ckpt_path = os.path.join(ROOT, "data", "custom", "exp023_adaptive_blend_models.joblib")
joblib.dump(models_checkpoint, model_ckpt_path)
print(f"Persisted EXP-023 models to: {model_ckpt_path}")
