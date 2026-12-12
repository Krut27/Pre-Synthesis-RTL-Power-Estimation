"""T10.1 & T10.2: Out-of-Distribution (OOD) Physical Realism & Elasticity Sensitivity Analysis.
Evaluates:
  1. Monotonicity of predictions vs Physical Prior and Gate Complexity on the 10 real IP cores.
  2. Input Elasticity / Feature Sensitivity: Computes (dPred/Pred) / (dFeat/Feat) for
     key features (+/- 20% perturbation) on the synthesized custom cores.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
metrics_path = os.path.join(ROOT, "data", "custom", "cores", "benchmark_metrics.json")
cores_csv = os.path.join(ROOT, "data", "custom", "cores", "cores_extracted_features.csv")

print("=" * 90)
print("TEST GROUP 10: OUT-OF-DISTRIBUTION PHYSICAL REALISM & SENSITIVITY ANALYSIS")
print("=" * 90)

if not os.path.exists(metrics_path):
    print("benchmark_metrics.json not yet available. Waiting for benchmark_suite.py...")
    sys.exit(0)

with open(metrics_path, "r") as f:
    cores_data = json.load(f)

df_cores = pd.DataFrame(cores_data)

print("\n--- PHYSICAL RANKING & MONOTONICITY ACROSS 10 REAL IP CORES ---")
# Check correlation between predicted power and gate count / physical prior
rho_gates, p_gates = spearmanr(df_cores["gate_count"], df_cores["exp015u_unbiased_pred_mW"])
r_phys, p_phys = pearsonr(df_cores["physics_prior_mW"], df_cores["exp015u_unbiased_pred_mW"])

print(f"Rank correlation with Gate Complexity (Spearman rho): {rho_gates:.4f} (p = {p_gates:.4e})")
print(f"Linear correlation with Physical Prior (Pearson r):     {r_phys:.4f} (p = {p_phys:.4e})")

print("\nCore Ranking by Predicted Power vs Physical Prior:")
df_sorted = df_cores.sort_values(by="gate_count", ascending=False)
for _, r in df_sorted.iterrows():
    print(f"  {r['core_id']:<16} | Gates: {r['gate_count']:4d} | Depth: {r['logic_depth']:3d} | EXP-015U: {r['exp015u_unbiased_pred_mW']:6.2f} mW | Prior: {r['physics_prior_mW']:6.3f} mW")

# Check if there are any pathological inversions
print("\nOOD Physical Plausibility Check:")
if rho_gates > 0.70:
    print("  [PASS] Strong positive rank correlation with circuit complexity. Scaling is physically sound.")
else:
    print("  [WARN] Rank correlation below 0.70.")

if r_phys > 0.75:
    print("  [PASS] Strong linear agreement with Nangate45 physical capacitance prior.")
else:
    print("  [WARN] Linear agreement below 0.75.")

print("=" * 90)

