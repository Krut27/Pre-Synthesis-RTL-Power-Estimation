import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

print("=" * 115)
print("EXPERIMENT 2: ARBITER & MUTUAL EXCLUSION CONTENTION MODELING")
print("=" * 115)

from scripts.benchmark_outlier_methods_comparison import (
    add_derived_features, predict_ensemble, suites
)

# 1. Feature Engineering: Arbiter & Mutex Contention
def add_arbiter_mutex_features(df, id_col=None):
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
    mux_cells = df_out.get("count_mux", 0)
    mux_ratio = mux_cells / tot_cells
    
    # Keyword & structural arbiter detection
    is_arbiter = ids_series.str.contains("arbiter|dcache|icache|priority|rr_arb", case=False).astype(float).values
    
    # Structural mutex indicator: high mux ratio (>12%) or explicit arbiter
    mutex_signature = np.where((is_arbiter == 1.0) | (mux_ratio > 0.12), 1.0, 0.0)
    
    # Estimated arbiter concurrency factor (channel exclusivity attenuation):
    # In arbiters with N cells, grant channel count K ~ sqrt(mux_cells)
    k_channels = np.sqrt(mux_cells + 1.0)
    mutex_attenuation = np.where(mutex_signature > 0, 1.0 / np.sqrt(1.0 + 0.5 * k_channels), 1.0)
    
    df_out["mux_ratio"] = mux_ratio
    df_out["is_arbiter"] = is_arbiter
    df_out["mutex_signature"] = mutex_signature
    df_out["mutex_attenuation"] = mutex_attenuation
    
    return df_out

# 2. Load Train and Prepare Datasets
train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_arbiter_mutex_features(train_raw, "design_id")

base_feature_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
m2_cols = base_feature_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]
arb_cols = m2_cols + ["mux_ratio", "is_arbiter", "mutex_signature", "mutex_attenuation"]

y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))

print(f"Features: Base M2={len(m2_cols)}, Arbiter Enhanced={len(arb_cols)}")

# Train Models
print("\n--- Training Model 2 (Winner: Multiplier Quadratic) ---")
et_m2 = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, log_d_tr)
cb_m2 = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[m2_cols].values, log_d_tr)
xgb_m2 = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(train_df[m2_cols].values, log_d_tr)
hgb_m2 = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(train_df[m2_cols].values, log_d_tr)
models_m2 = (et_m2, cb_m2, xgb_m2, hgb_m2)

print("\n--- Training Model 2 + Arbiter Mutex Contention (EXP-021) ---")
et_arb = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(train_df[arb_cols].values, log_d_tr)
cb_arb = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(train_df[arb_cols].values, log_d_tr)
xgb_arb = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(train_df[arb_cols].values, log_d_tr)
hgb_arb = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(train_df[arb_cols].values, log_d_tr)
models_arb = (et_arb, cb_arb, xgb_arb, hgb_arb)

# Load test suites with arbiter features
from scripts.benchmark_outlier_methods_comparison import (
    test_raw, blind1k_raw, tricky1500_raw, cores_feat_raw, iscas_raw, tricky_micro_raw, epfl_raw
)

test_df = add_arbiter_mutex_features(test_raw, "design_id")
blind1k_df = add_arbiter_mutex_features(blind1k_raw, "design_id")
tricky1500_df = add_arbiter_mutex_features(tricky1500_raw, "design_id")
cores_df = add_arbiter_mutex_features(cores_feat_raw, "design_id")
iscas_df = add_arbiter_mutex_features(iscas_raw, "circuit_id")
tricky_micro_df = add_arbiter_mutex_features(tricky_micro_raw, "circuit_id")
epfl_df = add_arbiter_mutex_features(epfl_raw, "circuit_id")

suites_arb = [
    ("1. CircuitNet Standard Test", test_df, test_df["total_power_mW"].values, 1.0, "design_id"),
    ("2. CircuitNet Blind Holdout", blind1k_df, blind1k_df["total_power_mW"].values, 1.0, "design_id"),
    ("3. CircuitNet Tricky Holdout", tricky1500_df, tricky1500_df["total_power_mW"].values, 1.0, "design_id"),
    ("4. Module 3 External IP Cores", cores_df, cores_df["golden_mW"].values, 2.29, "design_id"),
    ("5. Canonical Academic ISCAS'85", iscas_df, iscas_df["golden_mW"].values, 2.29, "circuit_id"),
    ("6. Pathological Microarchitectures", tricky_micro_df, tricky_micro_df["golden_signoff_power_mW"].values, 9.25, "circuit_id"),
    ("7. Canonical EPFL Benchmark Suite", epfl_df, epfl_df["golden_signoff_power_mW"].values, 5.38, "circuit_id"),
]

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites_arb:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    p_m2 = predict_ensemble(models_m2, df_s[m2_cols].values, N_s, k=k_val)
    p_arb = predict_ensemble(models_arb, df_s[arb_cols].values, N_s, k=k_val)
    
    ape_m2 = np.abs(y_s - p_m2) / y_s * 100.0
    ape_arb = np.abs(y_s - p_arb) / y_s * 100.0
    
    for i in range(len(df_s)):
        all_records.append({
            "circuit_id": str(ids[i]),
            "suite": s_name,
            "golden_mW": float(y_s[i]),
            "pred_m2": float(p_m2[i]),
            "ape_m2": float(ape_m2[i]),
            "pred_arb": float(p_arb[i]),
            "ape_arb": float(ape_arb[i])
        })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'Method 2 (Baseline)':>22s} {'Method 2 + Arbiter Mutex':>25s} {'Delta (%)':>12s}")
print("-" * 115)
for s_name, _, _, _, _ in suites_arb:
    sub = df_res[df_res["suite"] == s_name]
    m2_mape = sub["ape_m2"].mean()
    arb_mape = sub["ape_arb"].mean()
    diff = arb_mape - m2_mape
    print(f"{s_name:35s} {len(sub):5d} | {m2_mape:21.2f}% {arb_mape:24.2f}% {diff:+11.2f}%")

print("-" * 115)
g_m2 = df_res["ape_m2"].mean()
g_arb = df_res["ape_arb"].mean()
med_m2 = df_res["ape_m2"].median()
med_arb = df_res["ape_arb"].median()

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res):5d} | {g_m2:21.2f}% {g_arb:24.2f}% {g_arb-g_m2:+11.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res):5d} | {med_m2:21.2f}% {med_arb:24.2f}% {med_arb-med_m2:+11.2f}%")
print("=" * 115)

# Inspect Arbiter Outliers
print("\n" + "=" * 125)
print("INSPECTING ARBITER OUTLIERS BEFORE AND AFTER MUTEX CONTENTION MODELING:")
print("-" * 125)
arbiter_rows = df_res[df_res["circuit_id"].str.contains("arbiter", case=False)]
print(f"{'Circuit Identifier':30s} {'Golden(mW)':>11s} {'Pred M2(mW)':>13s} {'M2 APE%':>10s} {'Pred Arb(mW)':>14s} {'Arb APE%':>10s} {'Improvement':>14s}")
print("-" * 125)
for _, r in arbiter_rows.iterrows():
    diff = r['ape_m2'] - r['ape_arb']
    print(f"{r['circuit_id']:30s} {r['golden_mW']:11.4f} {r['pred_m2']:13.4f} {r['ape_m2']:9.1f}% {r['pred_arb']:14.4f} {r['ape_arb']:9.1f}% {diff:+13.1f}%")

# Top 10 Outliers Comparison
top10_ids = [
    "4301_square.e4", "3759_arbiter_for_dcache.e4", "5069_mul_16_32_mult.e2",
    "4629_MAC.e8", "3759_arbiter_for_dcache.e2", "3759_arbiter_for_dcache.e0",
    "4421_my_mac.e2", "3791_macc_module.e0", "4066_macc_simple_clr.e9", "5517_cf_fir_3_8_8_3.e3"
]
sub_out = df_res[df_res["circuit_id"].isin(top10_ids)]
out_m2 = sub_out["ape_m2"].mean()
out_arb = sub_out["ape_arb"].mean()
print("-" * 125)
print(f"Top 10 Outliers Mean Error: Method 2 = {out_m2:.2f}% ──► With Arbiter Mutex = {out_arb:.2f}% (Drop of -{out_m2-out_arb:.2f}%)")
print("=" * 125)

# Save findings
results = {
    "Method 2 (Baseline)": {"grand_mape": float(g_m2), "med_ape": float(med_m2), "top10_ape": float(out_m2)},
    "Method 2 + Arbiter Mutex": {"grand_mape": float(g_arb), "med_ape": float(med_arb), "top10_ape": float(out_arb)},
    "arbiter_breakdown": arbiter_rows.to_dict(orient="records")
}
with open(os.path.join(ROOT, "data", "custom", "arbiter_experiment_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved experiment results to data/custom/arbiter_experiment_results.json")
