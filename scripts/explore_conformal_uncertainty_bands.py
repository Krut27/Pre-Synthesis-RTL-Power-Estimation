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
print("EXPERIMENT 7: CONFORMAL PREDICTION BANDS & QUANTILE UNCERTAINTY ESTIMATION")
print("=" * 115)

# Load Stacking Meta-Learner and OOF residuals
from scripts.explore_stacking_meta_learner import (
    predict_stacked_ensemble, S_oof, meta_weights_norm, y_tr, train_df, suites,
    test_df, blind1k_df, tricky1500_df, cores_df, iscas_df, tricky_micro_df, epfl_df
)

# 1. Compute Out-of-Fold Percentage Residuals on Training Data
p_tr_pred = (
    meta_weights_norm[0] * S_oof[:, 0] +
    meta_weights_norm[1] * S_oof[:, 1] +
    meta_weights_norm[2] * S_oof[:, 2] +
    meta_weights_norm[3] * S_oof[:, 3]
)

rel_residuals = (y_tr - p_tr_pred) / p_tr_pred # (y - y_hat) / y_hat

# Conformal Quantiles for 80% and 90% Confidence Intervals
q10 = np.quantile(rel_residuals, 0.10)
q90 = np.quantile(rel_residuals, 0.90)
q05 = np.quantile(rel_residuals, 0.05)
q95 = np.quantile(rel_residuals, 0.95)

print(f"Calibrated Conformal Residuals on OOF Training Pool:")
print(f"  80% Interval: [{q10:+.4f}, {q90:+.4f}] (i.e. [{1.0+q10:.3f}x, {1.0+q90:.3f}x])")
print(f"  90% Interval: [{q05:+.4f}, {q95:+.4f}] (i.e. [{1.0+q05:.3f}x, {1.0+q95:.3f}x])")

# 2. Evaluate Empirical Coverage across all 3,044 circuits in 7 suites
all_coverage_records = []
for s_name, df_s, y_s, k_val, id_col in suites:
    p_hat = predict_stacked_ensemble(df_s, k_val)
    
    # Conformal bands:
    p_lower_80 = np.maximum(p_hat * (1.0 + q10), 0.0)
    p_upper_80 = p_hat * (1.0 + q90)
    
    p_lower_90 = np.maximum(p_hat * (1.0 + q05), 0.0)
    p_upper_90 = p_hat * (1.0 + q95)
    
    in_80 = (y_s >= p_lower_80) & (y_s <= p_upper_80)
    in_90 = (y_s >= p_lower_90) & (y_s <= p_upper_90)
    
    cov_80 = np.mean(in_80) * 100.0
    cov_90 = np.mean(in_90) * 100.0
    
    all_coverage_records.append({
        "suite": s_name,
        "N": len(df_s),
        "coverage_80": float(cov_80),
        "coverage_90": float(cov_90)
    })

df_cov = pd.DataFrame(all_coverage_records)

print("\n" + "=" * 115)
print(f"{'Benchmark Suite':35s} {'N':>5s} | {'80% Target Coverage':>24s} {'90% Target Coverage':>24s}")
print("-" * 115)
for _, r in df_cov.iterrows():
    print(f"{r['suite']:35s} {int(r['N']):5d} | {r['coverage_80']:23.2f}% {r['coverage_90']:23.2f}%")

total_n = df_cov["N"].sum()
overall_cov_80 = np.sum(df_cov["coverage_80"] * df_cov["N"]) / total_n
overall_cov_90 = np.sum(df_cov["coverage_90"] * df_cov["N"]) / total_n

print("-" * 115)
print(f"{'OVERALL EMPIRICAL COVERAGE (3,044 CIRCUITS)':35s} {int(total_n):5d} | {overall_cov_80:23.2f}% {overall_cov_90:23.2f}%")
print("=" * 115)

# Save findings
results = {
    "conformal_calibration_quantiles": {
        "q05": float(q05), "q10": float(q10), "q90": float(q90), "q95": float(q95)
    },
    "overall_coverage_80pct_target": float(overall_cov_80),
    "overall_coverage_90pct_target": float(overall_cov_90),
    "per_suite_coverage": df_cov.to_dict(orient="records")
}
with open(os.path.join(ROOT, "data", "custom", "conformal_prediction_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("Saved conformal prediction results to data/custom/conformal_prediction_results.json")
