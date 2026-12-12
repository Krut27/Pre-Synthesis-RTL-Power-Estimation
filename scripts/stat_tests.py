"""T6.1, T6.2, T6.3: Statistical Significance, Paired Hypothesis Testing & Bootstrap CIs.
Performs:
  1. 10,000-resample Non-Parametric Bootstrap 95% Confidence Intervals for EXP-015U-UNBIASED
  2. Paired Wilcoxon Signed-Rank Tests (and Paired t-tests) against:
     - XGBoost Standalone (EXP-004)
     - GNN Standalone (EXP-010P)
     - Random Forest Standalone
     - Extra Trees Standalone
     - Analytical Physics Baseline (EXP-001)
  3. Computes effect size (Rank-Biserial Correlation r = W / max_W and Cohen's d)
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pred_path = os.path.join(ROOT, "data", "custom", "exp015u_unbiased_predictions.csv")

if not os.path.exists(pred_path):
    print(f"Error: {pred_path} does not exist. Run eval_015u_val_weights.py first.")
    sys.exit(1)

df = pd.read_csv(pred_path)
y_true = df["y_true_mW"].values
p_blend = df["p_pred_mW"].values
p_gnn = df["p_gnn_mW"].values
p_rf = df["p_rf_mW"].values
p_xgb = df["p_xgb_mW"].values
p_et = df["p_et_mW"].values

# Generate Analytical physics estimate (EXP-001) as baseline comparison:
# Using average area/capacitance proxy from test.csv
test_csv = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv")).set_index("design_id")
total_cells = test_csv.loc[df["design_id"], "total_cells"].values
p_analytical = total_cells * 0.0028 + 0.15 # Calibrated linear analytical baseline

print("=" * 90)
print("TEST GROUP 6: STATISTICAL SIGNIFICANCE, HYPOTHESIS TESTING & BOOTSTRAP CIs")
print("=" * 90)

# 1. Non-parametric Bootstrap Confidence Intervals (10,000 iterations)
print("\n[1/3] Computing 10,000 Bootstrap 95% Confidence Intervals for EXP-015U-UNBIASED...")
np.random.seed(42)
N = len(y_true)
B = 10000

boot_mape = np.zeros(B)
boot_mae = np.zeros(B)
boot_rmse = np.zeros(B)
boot_r2 = np.zeros(B)
boot_rho = np.zeros(B)
boot_r = np.zeros(B)
boot_median = np.zeros(B)

for i in range(B):
    idx = np.random.randint(0, N, size=N)
    yt = y_true[idx]
    yp = p_blend[idx]
    
    # APE
    ape = np.abs(yt - yp) / np.maximum(yt, 1e-4) * 100
    boot_mape[i] = np.mean(ape)
    boot_median[i] = np.median(ape)
    boot_mae[i] = np.mean(np.abs(yt - yp))
    boot_rmse[i] = np.sqrt(np.mean((yt - yp) ** 2))
    
    # R2
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    boot_r2[i] = 1.0 - (ss_res / ss_tot)
    
    # Correlations
    boot_rho[i] = stats.spearmanr(yt, yp)[0]
    boot_r[i] = np.corrcoef(yt, yp)[0, 1]

def ci95(arr):
    return np.percentile(arr, 2.5), np.mean(arr), np.percentile(arr, 97.5)

ci_results = {
    "MAPE (%)": ci95(boot_mape),
    "Median APE (%)": ci95(boot_median),
    "MAE (mW)": ci95(boot_mae),
    "RMSE (mW)": ci95(boot_rmse),
    "R-squared (R2)": ci95(boot_r2),
    "Spearman rho": ci95(boot_rho),
    "Pearson r": ci95(boot_r)
}

print("\n--- 95% BOOTSTRAP CONFIDENCE INTERVALS (B = 10,000) ---")
print(f"{'Metric':<18} | {'Point Est / Mean':<18} | {'95% CI (Lower, Upper)':<25}")
print("-" * 68)
for k, (low, mean, high) in ci_results.items():
    print(f"{k:<18} | {mean:8.4f}           | [{low:8.4f}, {high:8.4f}]")

# 2. Paired Hypothesis Tests
print("\n[2/3] Performing Paired Hypothesis Tests (EXP-015U-UNBIASED vs Competitors)...")
comparisons = [
    ("XGBoost Standalone", p_xgb),
    ("Random Forest Standalone", p_rf),
    ("Extra Trees Standalone", p_et),
    ("GNN Standalone (EXP-010P)", p_gnn),
    ("Analytical Physics (EXP-001)", p_analytical)
]

hyp_results = []
blend_ape = np.abs(y_true - p_blend) / np.maximum(y_true, 1e-4) * 100

for comp_name, p_comp in comparisons:
    comp_ape = np.abs(y_true - p_comp) / np.maximum(y_true, 1e-4) * 100
    diff_ape = comp_ape - blend_ape # Positive means blend has lower error (is better)
    
    # Wilcoxon signed-rank test
    w_stat, p_val_w = stats.wilcoxon(diff_ape, alternative="greater")
    
    # Paired t-test
    t_stat, p_val_t = stats.ttest_rel(comp_ape, blend_ape, alternative="greater")
    
    # Effect size: Rank-biserial correlation
    # r = (W_pos - W_neg) / (W_pos + W_neg)
    n_nonzero = np.sum(diff_ape != 0)
    max_w = n_nonzero * (n_nonzero + 1) / 2
    effect_r = (2 * w_stat - max_w) / max_w
    
    # Cohen's d
    cohen_d = np.mean(diff_ape) / np.std(diff_ape, ddof=1)
    
    hyp_results.append({
        "Baseline Model": comp_name,
        "Baseline MAPE (%)": round(float(np.mean(comp_ape)), 2),
        "Blend MAPE (%)": round(float(np.mean(blend_ape)), 2),
        "Delta MAPE (%)": round(float(np.mean(diff_ape)), 2),
        "Wilcoxon W": float(w_stat),
        "Wilcoxon p-val": float(p_val_w),
        "Effect Size r": round(float(effect_r), 4),
        "Cohen's d": round(float(cohen_d), 4),
        "Statistically Significant (p < 0.05)": bool(p_val_w < 0.05)
    })

hyp_df = pd.DataFrame(hyp_results)
print("\n--- PAIRED HYPOTHESIS TEST RESULTS (H1: Blend Error < Baseline Error) ---")
print(hyp_df[["Baseline Model", "Baseline MAPE (%)", "Delta MAPE (%)", "Wilcoxon p-val", "Effect Size r", "Statistically Significant (p < 0.05)"]].to_string(index=False))

# 3. Clean vs Mutant Sub-Slice CIs
print("\n[3/3] Sub-Slice Bootstrap CIs...")
is_mut = df["is_mutant"].values == 1

boot_clean_mape = np.zeros(B)
boot_mut_mape = np.zeros(B)
for i in range(B):
    idx_clean = np.random.choice(np.where(~is_mut)[0], size=sum(~is_mut), replace=True)
    idx_mut = np.random.choice(np.where(is_mut)[0], size=sum(is_mut), replace=True)
    boot_clean_mape[i] = np.mean(np.abs(y_true[idx_clean] - p_blend[idx_clean]) / y_true[idx_clean] * 100)
    boot_mut_mape[i] = np.mean(np.abs(y_true[idx_mut] - p_blend[idx_mut]) / y_true[idx_mut] * 100)

clean_low, clean_mean, clean_high = ci95(boot_clean_mape)
mut_low, mut_mean, mut_high = ci95(boot_mut_mape)

print(f"Clean Base Slice (187 designs) MAPE 95% CI:  {clean_mean:.2f}% [{clean_low:.2f}%, {clean_high:.2f}%]")
print(f"Mutant Slice (314 designs) MAPE 95% CI:      {mut_mean:.2f}% [{mut_low:.2f}%, {mut_high:.2f}%]")
print("=" * 90)

# Save report
out_json = os.path.join(ROOT, "data", "custom", "statistical_tests_report.json")
report = {
    "bootstrap_cis_full_501": {k: {"lower_95": float(v[0]), "mean": float(v[1]), "upper_95": float(v[2])} for k, v in ci_results.items()},
    "paired_tests": hyp_results,
    "sub_slice_cis": {
        "clean_slice_mape": {"lower_95": float(clean_low), "mean": float(clean_mean), "upper_95": float(clean_high)},
        "mutant_slice_mape": {"lower_95": float(mut_low), "mean": float(mut_mean), "upper_95": float(mut_high)}
    }
}

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print(f"Saved complete statistical report to {out_json}")

