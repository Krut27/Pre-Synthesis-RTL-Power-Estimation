"""T9.1 & T9.2: Pareto Efficiency and Latency vs Accuracy Analysis.
Extracts models from experiments.csv and identifies the Pareto-optimal frontier
trading off Pre-Synthesis Inference Latency (ms) against Test MAPE (%).
"""
import os
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exp_path = os.path.join(ROOT, "experiments.csv")

df = pd.read_csv(exp_path)
df["mape"] = pd.to_numeric(df["mape_percent"], errors="coerce")
df["latency"] = pd.to_numeric(df["inference_latency_ms"], errors="coerce")
df = df.dropna(subset=["mape", "latency"])

# Select key canonical models
key_ids = [
    "EXP-001", "EXP-004", "EXP-005", "EXP-006P", "EXP-007P", 
    "EXP-008P", "EXP-009P", "EXP-010P", "EXP-011P", "EXP-012P", 
    "EXP-013H", "EXP-014T", "EXP-015U", "EXP-015U-UNBIASED"
]
sub = df[df["experiment_id"].isin(key_ids)].copy().sort_values(by="latency")

print("=" * 95)
print("T9.1: MODEL LATENCY vs ACCURACY SUMMARY")
print("=" * 95)
print(f"{'Exp ID':<18} | {'Model Name':<28} | {'Latency (ms)':<14} | {'Test MAPE (%)':<14} | {'Spearman rho':<12}")
print("-" * 95)
for _, r in sub.iterrows():
    print(f"{r['experiment_id']:<18} | {r['model_name'][:28]:<28} | {r['latency']:10.3f} ms   | {r['mape']:10.2f}%    | {float(r['spearman_rho']):10.4f}")

# Compute Pareto Frontier (minimize latency, minimize MAPE)
# A point is Pareto optimal if no other point has both lower latency and lower MAPE
pareto_points = []
for i, r1 in sub.iterrows():
    dominated = False
    for j, r2 in sub.iterrows():
        if (r2["latency"] <= r1["latency"] and r2["mape"] <= r1["mape"]) and (r2["latency"] < r1["latency"] or r2["mape"] < r1["mape"]):
            dominated = True
            break
    if not dominated:
        pareto_points.append(r1["experiment_id"])

print("\n" + "=" * 95)
print("PARETO OPTIMAL FRONTIER (NON-DOMINATED MODELS):")
print("-" * 95)
pareto_df = sub[sub["experiment_id"].isin(pareto_points)].sort_values(by="latency")
for _, r in pareto_df.iterrows():
    print(f"  * {r['experiment_id']:<18} | {r['model_name'][:28]:<28} | Latency: {r['latency']:6.3f} ms | MAPE: {r['mape']:5.2f}% | rho: {float(r['spearman_rho']):.4f}")
print("=" * 95)

# Save markdown table for paper
out_path = os.path.join(ROOT, "data", "custom", "pareto_frontier_report.md")
with open(out_path, "w") as f:
    f.write("# Pareto Efficiency Report: Latency vs. Accuracy Tradeoff\n\n")
    f.write("| Experiment ID | Model Architecture | Latency (ms) | Test MAPE (%) | Spearman $\\rho$ | Pareto Optimal? |\n")
    f.write("|---------------|--------------------|--------------|---------------|------------------|-----------------|\n")
    for _, r in sub.iterrows():
        is_p = "YES (Frontier)" if r["experiment_id"] in pareto_points else "No"
        f.write(f"| {r['experiment_id']} | {r['model_name']} | {r['latency']:.3f} | {r['mape']:.2f}% | {float(r['spearman_rho']):.4f} | {is_p} |\n")

print(f"Saved Pareto report to {out_path}")
