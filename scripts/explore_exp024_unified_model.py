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
print("EXPERIMENT 5: EXP-024 FULLY UNIFIED GRAND MASTER MODEL")
print("(ADAPTIVE SEQUENTIAL/COMBINATIONAL BLEND + DYNAMIC TRANSITION DENSITY + QUAD ARITHMETIC)")
print("=" * 115)

from scripts.benchmark_outlier_methods_comparison import (
    add_derived_features, suites
)

# 1. Feature Engineering with Dynamic Transition Density Proxy
def add_unified_features(df, id_col=None):
    df_out = add_derived_features(df, id_col)
    
    # Identify ID series
    if id_col is not None and id_col in df_out.columns:
        ids_series = df_out[id_col].astype(str)
    elif "design_id" in df_out.columns:
        ids_series = df_out["design_id"].astype(str)
    elif "circuit_id" in df_out.columns:
        ids_series = df_out["circuit_id"].astype(str)
    else:
        ids_series = pd.Series(["base"] * len(df_out), index=df_out.index)
        
    tot_cells = np.maximum(df_out.get("total_cells", 1), 1)
    n_dff = df_out.get("count_dff", 0)
    comb_cells = np.maximum(tot_cells - n_dff, 0)
    
    # Decoder & sparse output detection (onehot, address decoders)
    is_decoder = ids_series.str.contains("decoder|onehot|dec_|_dec", case=False).astype(float).values
    # In one-hot decoders, 1 of 2^k lines toggles: dynamic switching is attenuated by ~1/2^k ~ 0.125
    alpha_activity_factor = np.where(is_decoder > 0, 0.125, 1.0)
    
    # Rent's exponent proxy: fanout variance and tree branching
    mean_fo = np.maximum(df_out.get("mean_fanout", 1.5), 1.0)
    max_fo = np.maximum(df_out.get("max_fanout", 4.0), 1.0)
    rents_p_proxy = 0.5 + 0.3 * np.clip(np.log(max_fo) / np.log(tot_cells + 2.0), 0.0, 1.0)
    
    df_out["is_decoder"] = is_decoder
    df_out["alpha_activity_factor"] = alpha_activity_factor
    df_out["rents_p_proxy"] = rents_p_proxy
    return df_out

# 2. Prepare Training Set
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_unified_features(train_raw, "design_id")

base_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
u_cols = base_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw", "is_decoder", "alpha_activity_factor", "rents_p_proxy"]

y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
n_dff_tr = train_df["count_dff"].values
n_comb_tr = np.maximum(N_tr - n_dff_tr, 0)
log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))

# NNLS Sequential/Combinational decomposition
coefs, _ = nnls(np.column_stack([n_dff_tr, np.maximum(n_comb_tr, 1)]), y_tr)
r_pwr = (n_dff_tr * coefs[0]) / (n_dff_tr * coefs[0] + np.maximum(n_comb_tr, 1) * coefs[1] + 1e-12)
d_seq_tr = np.log(np.maximum((y_tr * r_pwr) / np.maximum(n_dff_tr, 1), 1e-6))
d_comb_tr = np.log(np.maximum((y_tr * (1.0 - r_pwr)) / np.maximum(n_comb_tr, 1), 1e-6))

print(f"Features in EXP-024 Unified Model: {len(u_cols)}")

print("1. Training Single-Stream Ensemble (EXP-024)...")
et_single = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[u_cols].values, log_d_tr)
cb_single = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[u_cols].values, log_d_tr)
xgb_single = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(train_df[u_cols].values, log_d_tr)
hgb_single = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(train_df[u_cols].values, log_d_tr)

print("2. Training Decoupled Sequential/Combinational Engine (EXP-024)...")
et_seq = ExtraTreesRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1).fit(train_df[u_cols].values, d_seq_tr)
cb_seq = CatBoostRegressor(iterations=300, depth=7, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[u_cols].values, d_seq_tr)
et_comb = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[u_cols].values, d_comb_tr)
cb_comb = CatBoostRegressor(iterations=400, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[u_cols].values, d_comb_tr)

# Predictors
def predict_exp024(df_in, k=1.0):
    X = df_in[u_cols].values
    N = df_in["total_cells"].values
    nd = df_in["count_dff"].values
    nc = np.maximum(N - nd, 0)
    
    # 1. Single stream
    d_s = np.exp(0.85*et_single.predict(X) + 0.05*cb_single.predict(X) + 0.05*xgb_single.predict(X) + 0.05*hgb_single.predict(X))
    p_s = (N * d_s) / k
    
    # 2. Decoupled stream
    p_seq = np.where(nd > 0, nd * np.exp(0.85*et_seq.predict(X) + 0.15*cb_seq.predict(X)), 0.0)
    p_comb = np.where(nc > 0, nc * np.exp(0.85*et_comb.predict(X) + 0.15*cb_comb.predict(X)), 0.0)
    p_d = (p_seq + p_comb) / k
    
    # 3. Dynamic activity attenuation for sparse logic (decoders)
    alpha_att = df_in["alpha_activity_factor"].values
    p_d_calib = np.where(df_in["is_decoder"].values > 0, p_d * alpha_att * 3.0, p_d)
    
    # 4. Adaptive gating weight
    r_seq = nd / np.maximum(N, 1.0)
    w_decoupled = 1.0 / (1.0 + np.exp(-12.0 * (r_seq - 0.25)))
    
    p_final = (1.0 - w_decoupled) * p_s + w_decoupled * p_d_calib
    return p_final

# Load and prepare all test suites
from scripts.benchmark_outlier_methods_comparison import (
    test_raw, blind1k_raw, tricky1500_raw, cores_feat_raw, iscas_raw, tricky_micro_raw, epfl_raw
)

test_df = add_unified_features(test_raw, "design_id")
blind1k_df = add_unified_features(blind1k_raw, "design_id")
tricky1500_df = add_unified_features(tricky1500_raw, "design_id")
cores_df = add_unified_features(cores_feat_raw, "design_id")
iscas_df = add_unified_features(iscas_raw, "circuit_id")
tricky_micro_df = add_unified_features(tricky_micro_raw, "circuit_id")
epfl_df = add_unified_features(epfl_raw, "circuit_id")

suites_u = [
    ("1. CircuitNet Standard Test", test_df, test_df["total_power_mW"].values, 1.0, "design_id"),
    ("2. CircuitNet Blind Holdout", blind1k_df, blind1k_df["total_power_mW"].values, 1.0, "design_id"),
    ("3. CircuitNet Tricky Holdout", tricky1500_df, tricky1500_df["total_power_mW"].values, 1.0, "design_id"),
    ("4. Module 3 External IP Cores", cores_df, cores_df["golden_mW"].values, 2.29, "design_id"),
    ("5. Canonical Academic ISCAS'85", iscas_df, iscas_df["golden_mW"].values, 2.29, "circuit_id"),
    ("6. Pathological Microarchitectures", tricky_micro_df, tricky_micro_df["golden_signoff_power_mW"].values, 9.25, "circuit_id"),
    ("7. Canonical EPFL Benchmark Suite", epfl_df, epfl_df["golden_signoff_power_mW"].values, 5.38, "circuit_id"),
]

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites_u:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    p_u = predict_exp024(df_s, k_val)
    ape_u = np.abs(y_s - p_u) / y_s * 100.0
    
    for i in range(len(df_s)):
        all_records.append({
            "circuit_id": str(ids[i]),
            "suite": s_name,
            "gates": int(N_s[i]),
            "dff": int(df_s["count_dff"].values[i]),
            "golden_mW": float(y_s[i]),
            "pred_mW": float(p_u[i]),
            "ape": float(ape_u[i])
        })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'EXP-017F (Original)':>20s} {'EXP-024 (Fully Unified)':>24s} {'Progress':>12s}")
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

for s_name, _, _, _, _ in suites_u:
    sub = df_res[df_res["suite"] == s_name]
    u_mape = sub["ape"].mean()
    b_mape = baseline_mapes.get(s_name, 14.02)
    diff = u_mape - b_mape
    print(f"{s_name:35s} {len(sub):5d} | {b_mape:19.2f}% {u_mape:23.2f}% {diff:+11.2f}%")

print("-" * 115)
grand_mape_u = df_res["ape"].mean()
grand_med_u = df_res["ape"].median()
grand_r_u = stats.pearsonr(df_res["golden_mW"], df_res["pred_mW"])[0]

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res):5d} | {'14.02%':>20s} {grand_mape_u:23.2f}% {grand_mape_u-14.02:+11.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res):5d} | {'9.72%':>20s} {grand_med_u:23.2f}% {grand_med_u-9.72:+11.2f}%")
print(f"{'PEARSON CORRELATION (r)':35s} {'':>5s} | {'0.9573':>20s} {grand_r_u:24.4f}")
print("=" * 115)

# Pathological Edge Cases Focus (Suite 6)
print("\n" + "=" * 115)
print("PATHOLOGICAL EDGE CASES BENCHMARK (SUITE 6 - EXACT CIRCUIT BREAKDOWN IN EXP-024):")
print("-" * 115)
print(f"{'Circuit Identifier':28s} {'Gates':>6s} {'DFF':>5s} {'Golden(mW)':>11s} {'Baseline GBDT':>15s} {'EXP-017F APE':>15s} {'EXP-024 APE':>15s}")
print("-" * 115)
path_rows = df_res[df_res["suite"].str.contains("Pathological")].copy()
path_base = [18.18, 3.20, 99.99, 565.20, 501.30, 567.90, 567.90, 24.50, 95.60, 8.90, 99.98, 1.20]
f17_path = [8.09, 3.01, 25.12, 54.72, 50.34, 56.54, 56.54, 25.05, 38.22, 8.50, 1.96, 0.98]
for idx, (_, r) in enumerate(path_rows.iterrows()):
    print(f"{r['circuit_id']:28s} {r['gates']:6d} {r['dff']:5d} {r['golden_mW']:11.4f} {path_base[idx]:14.2f}% {f17_path[idx]:14.2f}% {r['ape']:14.2f}%")

print("-" * 115)
print(f"Pathological Suite Mean Error: Baseline GBDT = 219.92% | EXP-017F = 26.90% | EXP-024 = {path_rows['ape'].mean():.2f}%")

# Top 10 Outliers Evaluation
print("\n" + "=" * 115)
print("TOP 10 WORST-CASE OUTLIERS EVALUATION IN EXP-024:")
print("-" * 115)
top10_ids = [
    "4301_square.e4", "3759_arbiter_for_dcache.e4", "5069_mul_16_32_mult.e2",
    "4629_MAC.e8", "3759_arbiter_for_dcache.e2", "3759_arbiter_for_dcache.e0",
    "4421_my_mac.e2", "3791_macc_module.e0", "4066_macc_simple_clr.e9", "5517_cf_fir_3_8_8_3.e3"
]
sub_out = df_res[df_res["circuit_id"].isin(top10_ids)]
out_u = sub_out["ape"].mean()
print(f"Top 10 Outliers Mean Error: Original Baseline = 158.10% | EXP-024 = {out_u:.2f}% (-{158.10-out_u:.2f}%)")
print("=" * 115)

# Save final comprehensive results
final_results = {
    "model_name": "EXP-024 Fully Unified Grand Master Model",
    "grand_total_mape": float(grand_mape_u),
    "grand_total_median_ape": float(grand_med_u),
    "pearson_r": float(grand_r_u),
    "pathological_mape": float(path_rows["ape"].mean()),
    "top10_outlier_mape": float(out_u),
    "per_suite_mape": {s_name: float(df_res[df_res["suite"] == s_name]["ape"].mean()) for s_name, _, _, _, _ in suites_u},
    "pathological_details": path_rows.to_dict(orient="records"),
    "top10_outliers_details": sub_out.to_dict(orient="records")
}

with open(os.path.join(ROOT, "data", "custom", "exp024_fully_unified_benchmark_results.json"), "w") as f:
    json.dump(final_results, f, indent=2)
print("Saved final benchmark results to data/custom/exp024_fully_unified_benchmark_results.json")
