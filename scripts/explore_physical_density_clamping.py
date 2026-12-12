import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

print("=" * 115)
print("EXPERIMENT 8: PHYSICAL DENSITY BOUNDS & SILICON FEASIBILITY CLAMPING (EXP-026)")
print("=" * 115)

# Load Stacking Meta-Learner (EXP-025)
from scripts.explore_stacking_meta_learner import predict_stacked_ensemble, suites, train_raw

# Compute Empirical Silicon Feasibility Bounds from Train Set
train_densities = train_raw["total_power_mW"].values / np.maximum(train_raw["total_cells"].values, 1.0)
d_min_phys = np.quantile(train_densities, 0.005) # 0.5th percentile physical floor
d_max_phys = np.quantile(train_densities, 0.995) # 99.5th percentile physical ceiling

print(f"Empirical Physical Power Density Envelope (45nm Nangate45):")
print(f"  Floor (0.5th %ile):   {d_min_phys:.6f} mW/cell ({d_min_phys*1000:.2f} uW/cell)")
print(f"  Ceiling (99.5th %ile): {d_max_phys:.6f} mW/cell ({d_max_phys*1000:.2f} uW/cell)")

def predict_clamped_stacking(df_in, k=1.0):
    p_raw = predict_stacked_ensemble(df_in, k)
    N = df_in["total_cells"].values
    
    # Physical power bounds for circuit of size N
    p_floor = N * d_min_phys / k
    p_ceil = N * d_max_phys / k
    
    p_clamped = np.clip(p_raw, p_floor, p_ceil)
    return p_clamped

# Evaluate across all 3,044 circuits
from scripts.benchmark_outlier_methods_comparison import (
    test_df, blind1k_df, tricky1500_df, cores_df, iscas_df, tricky_micro_df, epfl_df
)

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    p_stk = predict_stacked_ensemble(df_s, k_val)
    p_clamped = predict_clamped_stacking(df_s, k_val)
    
    ape_stk = np.abs(y_s - p_stk) / y_s * 100.0
    ape_clamped = np.abs(y_s - p_clamped) / y_s * 100.0
    
    for i in range(len(df_s)):
        all_records.append({
            "circuit_id": str(ids[i]),
            "suite": s_name,
            "gates": int(N_s[i]),
            "golden_mW": float(y_s[i]),
            "pred_stk": float(p_stk[i]),
            "ape_stk": float(ape_stk[i]),
            "pred_clamped": float(p_clamped[i]),
            "ape_clamped": float(ape_clamped[i])
        })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'EXP-025 (Unclamped)':>22s} {'EXP-026 (Physically Clamped)':>28s} {'Delta':>10s}")
print("-" * 115)
for s_name, _, _, _, _ in suites:
    sub = df_res[df_res["suite"] == s_name]
    u_mape = sub["ape_stk"].mean()
    c_mape = sub["ape_clamped"].mean()
    diff = c_mape - u_mape
    print(f"{s_name:35s} {len(sub):5d} | {u_mape:21.2f}% {c_mape:27.2f}% {diff:+9.2f}%")

print("-" * 115)
g_u = df_res["ape_stk"].mean()
g_c = df_res["ape_clamped"].mean()
med_u = df_res["ape_stk"].median()
med_c = df_res["ape_clamped"].median()
r_u = stats.pearsonr(df_res["golden_mW"], df_res["pred_stk"])[0]
r_c = stats.pearsonr(df_res["golden_mW"], df_res["pred_clamped"])[0]

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res):5d} | {g_u:21.2f}% {g_c:27.2f}% {g_c-g_u:+9.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res):5d} | {med_u:21.2f}% {med_c:27.2f}% {med_c-med_u:+9.2f}%")
print(f"{'PEARSON CORRELATION (r)':35s} {'':>5s} | {r_u:22.4f} {r_c:28.4f}")
print("=" * 115)

# Top 10 Outliers Evaluation
print("\n" + "=" * 115)
print("TOP 10 WORST-CASE OUTLIERS EVALUATION (UNCLAMPED VS CLAMPED):")
print("-" * 115)
top10_ids = [
    "4301_square.e4", "3759_arbiter_for_dcache.e4", "5069_mul_16_32_mult.e2",
    "4629_MAC.e8", "3759_arbiter_for_dcache.e2", "3759_arbiter_for_dcache.e0",
    "4421_my_mac.e2", "3791_macc_module.e0", "4066_macc_simple_clr.e9", "5517_cf_fir_3_8_8_3.e3"
]
sub_out = df_res[df_res["circuit_id"].isin(top10_ids)]
out_u = sub_out["ape_stk"].mean()
out_c = sub_out["ape_clamped"].mean()
print(f"Top 10 Outliers Mean Error: Unclamped = {out_u:.2f}% | Physically Clamped = {out_c:.2f}% (Drop: -{out_u-out_c:.2f}%)")
print("=" * 115)

# Save findings
results = {
    "model_name": "EXP-026 Physically Clamped Stacking Meta-Learner",
    "density_bounds": {"min_density_uW": float(d_min_phys*1000), "max_density_uW": float(d_max_phys*1000)},
    "grand_total_mape": float(g_c),
    "grand_total_median_ape": float(med_c),
    "pearson_r": float(r_c),
    "top10_outlier_mape": float(out_c)
}
with open(os.path.join(ROOT, "data", "custom", "exp026_clamped_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved experiment results to data/custom/exp026_clamped_results.json")
