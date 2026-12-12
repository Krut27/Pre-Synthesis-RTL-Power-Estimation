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
print("EXPERIMENT 3: THREE-STREAM DECOUPLED POWER ENGINE (COMB + SEQ + CTS CLOCK TREE)")
print("=" * 115)

from scripts.explore_arbiter_contention_model import add_arbiter_mutex_features, suites_arb

# 1. Load and prepare training data
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_arbiter_mutex_features(train_raw, "design_id")

base_feature_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
enhanced_cols = base_feature_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw", "mux_ratio", "is_arbiter", "mutex_signature", "mutex_attenuation"]

y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
n_dff_tr = train_df["count_dff"].values
n_comb_tr = np.maximum(N_tr - n_dff_tr, 0)
n_cts_tr = np.sqrt(np.maximum(N_tr, 1.0) * np.maximum(n_dff_tr, 0.0))

# 3-Component Non-Negative Least Squares Decomposition on Training Set
# y ~ c0 * n_comb + c1 * n_dff + c2 * n_cts
A_decomp = np.column_stack([n_comb_tr, n_dff_tr, n_cts_tr])
coefs_3, _ = nnls(A_decomp, y_tr)
print(f"Fitted Physical Coefficients: c_comb={coefs_3[0]:.6f}, c_dff={coefs_3[1]:.6f}, c_cts={coefs_3[2]:.6f}")

# Component power allocations:
p_comb_est = n_comb_tr * coefs_3[0]
p_dff_est = n_dff_tr * coefs_3[1]
p_cts_est = n_cts_tr * coefs_3[2]
p_tot_est = np.maximum(p_comb_est + p_dff_est + p_cts_est, 1e-12)

r_comb = p_comb_est / p_tot_est
r_dff = p_dff_est / p_tot_est
r_cts = p_cts_est / p_tot_est

# Target log densities:
d_comb_tr = np.log(np.maximum((y_tr * r_comb) / np.maximum(n_comb_tr, 1), 1e-6))
d_dff_tr = np.log(np.maximum((y_tr * r_dff) / np.maximum(n_dff_tr, 1), 1e-6))
d_cts_tr = np.log(np.maximum((y_tr * r_cts) / np.maximum(n_cts_tr, 1), 1e-6))

# Train dedicated stream models
print("\n--- Training Stream 1: Combinational Cloud Ensemble ---")
et_comb = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[enhanced_cols].values, d_comb_tr)
cb_comb = CatBoostRegressor(iterations=400, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[enhanced_cols].values, d_comb_tr)

print("\n--- Training Stream 2: Sequential DFF Core Ensemble ---")
et_dff = ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1).fit(train_df[enhanced_cols].values, d_dff_tr)
cb_dff = CatBoostRegressor(iterations=300, depth=7, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[enhanced_cols].values, d_dff_tr)

print("\n--- Training Stream 3: Clock Tree Synthesis (CTS) Network Ensemble ---")
et_cts = ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1).fit(train_df[enhanced_cols].values, d_cts_tr)
cb_cts = CatBoostRegressor(iterations=300, depth=7, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[enhanced_cols].values, d_cts_tr)

def predict_three_stream(df_in, k_val=1.0):
    X = df_in[enhanced_cols].values
    N = df_in["total_cells"].values
    nd = df_in["count_dff"].values
    nc = np.maximum(N - nd, 0)
    ncts = np.sqrt(np.maximum(N, 1.0) * np.maximum(nd, 0.0))
    
    # Stream predictions
    d_c = np.exp(0.85 * et_comb.predict(X) + 0.15 * cb_comb.predict(X))
    d_d = np.exp(0.85 * et_dff.predict(X) + 0.15 * cb_dff.predict(X))
    d_k = np.exp(0.85 * et_cts.predict(X) + 0.15 * cb_cts.predict(X))
    
    p_c = np.where(nc > 0, nc * d_c, 0.0)
    p_d = np.where(nd > 0, nd * d_d, 0.0)
    p_k = np.where(nd > 0, ncts * d_k, 0.0)
    
    return (p_c + p_d + p_k) / k_val

# Compare with 2-Stream Decoupled (EXP-018D) and Single-Stream (EXP-021)
from scripts.explore_arbiter_contention_model import models_arb

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites_arb:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    p_single = (N_s * np.exp(0.85*models_arb[0].predict(df_s[enhanced_cols].values) + 0.05*models_arb[1].predict(df_s[enhanced_cols].values) + 0.05*models_arb[2].predict(df_s[enhanced_cols].values) + 0.05*models_arb[3].predict(df_s[enhanced_cols].values))) / k_val
    p_three = predict_three_stream(df_s, k_val)
    
    ape_single = np.abs(y_s - p_single) / y_s * 100.0
    ape_three = np.abs(y_s - p_three) / y_s * 100.0
    
    for i in range(len(df_s)):
        all_records.append({
            "circuit_id": str(ids[i]),
            "suite": s_name,
            "golden_mW": float(y_s[i]),
            "pred_single": float(p_single[i]),
            "ape_single": float(ape_single[i]),
            "pred_three": float(p_three[i]),
            "ape_three": float(ape_three[i])
        })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'Single-Stream Power-Density':>28s} {'Three-Stream (Comb+Seq+CTS)':>30s} {'Delta':>10s}")
print("-" * 115)
for s_name, _, _, _, _ in suites_arb:
    sub = df_res[df_res["suite"] == s_name]
    s_mape = sub["ape_single"].mean()
    t_mape = sub["ape_three"].mean()
    diff = t_mape - s_mape
    print(f"{s_name:35s} {len(sub):5d} | {s_mape:27.2f}% {t_mape:29.2f}% {diff:+9.2f}%")

print("-" * 115)
g_s = df_res["ape_single"].mean()
g_t = df_res["ape_three"].mean()
med_s = df_res["ape_single"].median()
med_t = df_res["ape_three"].median()

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res):5d} | {g_s:27.2f}% {g_t:29.2f}% {g_t-g_s:+9.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res):5d} | {med_s:27.2f}% {med_t:29.2f}% {med_t-med_s:+9.2f}%")
print("=" * 115)

# Pathological Edge Cases Focus
print("\n" + "=" * 115)
print("PATHOLOGICAL EDGE CASES BREAKDOWN (THREE-STREAM VS SINGLE-STREAM):")
print("-" * 115)
path_rows = df_res[df_res["suite"].str.contains("Pathological")].copy()
print(f"{'Circuit Identifier':28s} {'Golden(mW)':>11s} {'Single-Stream APE':>20s} {'Three-Stream APE':>20s}")
print("-" * 115)
for _, r in path_rows.iterrows():
    print(f"{r['circuit_id']:28s} {r['golden_mW']:11.4f} {r['ape_single']:19.2f}% {r['ape_three']:19.2f}%")

# Save findings
results = {
    "Single-Stream (EXP-021)": {"grand_mape": float(g_s), "med_ape": float(med_s)},
    "Three-Stream (EXP-022)": {"grand_mape": float(g_t), "med_ape": float(med_t)},
    "pathological_breakdown": path_rows.to_dict(orient="records")
}
with open(os.path.join(ROOT, "data", "custom", "three_stream_experiment_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved experiment results to data/custom/three_stream_experiment_results.json")
