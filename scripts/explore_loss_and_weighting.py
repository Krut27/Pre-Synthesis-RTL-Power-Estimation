import os
import sys
import json
import time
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
print("EXPERIMENT 1: EXPLORING LOSS FORMULATIONS AND SAMPLE WEIGHTING FOR MAPE OPTIMIZATION")
print("=" * 115)

# Load data with derived features from winner Method 2
from scripts.benchmark_outlier_methods_comparison import (
    add_derived_features, predict_ensemble, suites,
    test_raw, blind1k_raw, tricky1500_raw, cores_feat_raw, iscas_raw, tricky_micro_raw, epfl_raw
)

train_raw = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
train_df = add_derived_features(train_raw)

base_cols = [c for c in train_raw.columns if c not in ["design_id", "total_power_mW"]]
m2_cols = base_cols + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]

X_tr = train_df[m2_cols].values
y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))

# Weighting schemes:
# 1. Unweighted (Baseline)
w_none = np.ones(len(y_tr))

# 2. Power-Normalized Weights: w_i = 1 / sqrt(y_tr)
w_inv_sqrt = 1.0 / np.sqrt(np.maximum(y_tr, 0.1))
w_inv_sqrt = w_inv_sqrt / w_inv_sqrt.mean()

# 3. Size-Normalized Weights: w_i = 1 / log(1 + N_tr)
w_size = 1.0 / np.log1p(N_tr)
w_size = w_size / w_size.mean()

# Models to compare:
# Config A: Baseline MSE
print("\n--- Training Config A: Standard MSE on Log-Density ---")
et_a = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr)
cb_a = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0, loss_function="RMSE").fit(X_tr, log_d_tr)
xgb_a = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr)
hgb_a = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X_tr, log_d_tr)
models_a = (et_a, cb_a, xgb_a, hgb_a)

# Config B: Absolute Error (MAE / L1 / Median Objective)
print("\n--- Training Config B: L1 / MAE Objective (Median Regressor) ---")
cb_b = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0, loss_function="MAE").fit(X_tr, log_d_tr)
hgb_b = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X_tr, log_d_tr)
xgb_b = XGBRegressor(objective="reg:absoluteerror", n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr)
et_b = ExtraTreesRegressor(criterion="absolute_error", n_estimators=100, max_depth=15, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr)
models_b = (et_b, cb_b, xgb_b, hgb_b)

# Config C: Power-Weighted MSE (Balances small vs large circuits)
print("\n--- Training Config C: Power-Weighted Training (w = 1/sqrt(P)) ---")
et_c = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr, sample_weight=w_inv_sqrt)
cb_c = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(X_tr, log_d_tr, sample_weight=w_inv_sqrt)
xgb_c = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr, sample_weight=w_inv_sqrt)
hgb_c = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X_tr, log_d_tr, sample_weight=w_inv_sqrt)
models_c = (et_c, cb_c, xgb_c, hgb_c)

# Testbeds
configs = [
    ("Config A (MSE Log-Density)", models_a),
    ("Config B (MAE / L1 Objective)", models_b),
    ("Config C (Power-Weighted MSE)", models_c),
]

# Evaluate across 3,044 circuits
from scripts.benchmark_outlier_methods_comparison import (
    test_df, blind1k_df, tricky1500_df, cores_df, iscas_df, tricky_micro_df, epfl_df
)

all_records = []
for s_name, df_s, y_s, k_val, id_col in suites:
    N_s = df_s["total_cells"].values
    ids = df_s[id_col].values if id_col in df_s.columns else [f"{s_name}_{i}" for i in range(len(df_s))]
    
    for cfg_name, cfg_models in configs:
        p = predict_ensemble(cfg_models, df_s[m2_cols].values, N_s, k=k_val)
        ape = np.abs(y_s - p) / y_s * 100.0
        for i in range(len(df_s)):
            all_records.append({
                "circuit_id": str(ids[i]),
                "suite": s_name,
                "config": cfg_name,
                "golden_mW": float(y_s[i]),
                "pred_mW": float(p[i]),
                "ape": float(ape[i])
            })

df_res = pd.DataFrame(all_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'Config A (MSE)':>16s} {'Config B (MAE/L1)':>18s} {'Config C (Weighted)':>20s}")
print("-" * 115)
for s_name, _, _, _, _ in suites:
    sub = df_res[df_res["suite"] == s_name]
    sub_a = sub[sub["config"] == "Config A (MSE Log-Density)"]["ape"].mean()
    sub_b = sub[sub["config"] == "Config B (MAE / L1 Objective)"]["ape"].mean()
    sub_c = sub[sub["config"] == "Config C (Power-Weighted MSE)"]["ape"].mean()
    print(f"{s_name:35s} {len(sub)//3:5d} | {sub_a:15.2f}% {sub_b:17.2f}% {sub_c:19.2f}%")

print("-" * 115)
g_a = df_res[df_res["config"] == "Config A (MSE Log-Density)"]["ape"].mean()
g_b = df_res[df_res["config"] == "Config B (MAE / L1 Objective)"]["ape"].mean()
g_c = df_res[df_res["config"] == "Config C (Power-Weighted MSE)"]["ape"].mean()

med_a = df_res[df_res["config"] == "Config A (MSE Log-Density)"]["ape"].median()
med_b = df_res[df_res["config"] == "Config B (MAE / L1 Objective)"]["ape"].median()
med_c = df_res[df_res["config"] == "Config C (Power-Weighted MSE)"]["ape"].median()

print(f"{'GRAND TOTAL (ALL 3,044 CIRCUITS) MAPE':35s} {len(df_res)//3:5d} | {g_a:15.2f}% {g_b:17.2f}% {g_c:19.2f}%")
print(f"{'GRAND TOTAL MEDIAN APE':35s} {len(df_res)//3:5d} | {med_a:15.2f}% {med_b:17.2f}% {med_c:19.2f}%")
print("=" * 115)

# Top 10 Outliers Comparison
top10_ids = [
    "4301_square.e4", "3759_arbiter_for_dcache.e4", "5069_mul_16_32_mult.e2",
    "4629_MAC.e8", "3759_arbiter_for_dcache.e2", "3759_arbiter_for_dcache.e0",
    "4421_my_mac.e2", "3791_macc_module.e0", "4066_macc_simple_clr.e9", "5517_cf_fir_3_8_8_3.e3"
]
sub_out = df_res[df_res["circuit_id"].isin(top10_ids)]
out_a = sub_out[sub_out["config"] == "Config A (MSE Log-Density)"]["ape"].mean()
out_b = sub_out[sub_out["config"] == "Config B (MAE / L1 Objective)"]["ape"].mean()
out_c = sub_out[sub_out["config"] == "Config C (Power-Weighted MSE)"]["ape"].mean()

print(f"\nTOP 10 OUTLIERS MEAN ERROR:")
print(f"  Config A (MSE):          {out_a:.2f}%")
print(f"  Config B (MAE/L1):       {out_b:.2f}%")
print(f"  Config C (Weighted MSE): {out_c:.2f}%")

# Save findings
results = {
    "Config A (MSE Log-Density)": {"grand_mape": float(g_a), "med_ape": float(med_a), "top10_ape": float(out_a)},
    "Config B (MAE / L1 Objective)": {"grand_mape": float(g_b), "med_ape": float(med_b), "top10_ape": float(out_b)},
    "Config C (Power-Weighted MSE)": {"grand_mape": float(g_c), "med_ape": float(med_c), "top10_ape": float(out_c)},
}
with open(os.path.join(ROOT, "data", "custom", "loss_experiment_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved experiment results to data/custom/loss_experiment_results.json")
