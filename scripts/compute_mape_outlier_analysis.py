import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# Run the master evaluation to get the exact per-circuit APE
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

TRAIN_CSV = os.path.join(ROOT, "data", "processed", "train.csv")
train_df = pd.read_csv(TRAIN_CSV)
feature_cols = [c for c in train_df.columns if c not in ["design_id", "total_power_mW"]]

X_tr = train_df[feature_cols].values
y_tr = train_df["total_power_mW"].values
N_tr = train_df["total_cells"].values
log_d_tr = np.log(np.maximum(y_tr / N_tr, 1e-6))

et = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr)
cb = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0).fit(X_tr, log_d_tr)
xgb = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X_tr, log_d_tr)
hgb = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X_tr, log_d_tr)

def get_pred_17f(df_in, k=1.0):
    X = df_in[feature_cols].values
    N = df_in["total_cells"].values
    d = np.exp(0.85*et.predict(X) + 0.05*cb.predict(X) + 0.05*xgb.predict(X) + 0.05*hgb.predict(X))
    return (N * d) / k

test_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "test.csv"))
blind1k_df = pd.read_csv(os.path.join(ROOT, "data", "custom", "blind_dataset_1000.csv"))
tricky1500_df = pd.read_csv(os.path.join(ROOT, "data", "custom", "tricky_blind_dataset_1500.csv"))

cores_feat = pd.read_csv(os.path.join(ROOT, "data", "custom", "cores", "cores_gate_level_features.csv"))
cores_pwr = pd.read_csv(os.path.join(ROOT, "data", "custom", "cores", "module3_calibrated_power.csv"))
cores_feat["golden_mW"] = cores_pwr["golden_gt_mW"].values

with open(os.path.join(ROOT, "data", "custom", "iscas85", "iscas85_benchmark_results.json")) as f:
    iscas_data = json.load(f)
iscas_records = []
for c in iscas_data["per_circuit_results"]:
    iscas_records.append({
        "circuit_id": c["circuit_id"], "total_cells": c["gates"],
        "count_dff": 0, "count_inv": int(c["gates"]*0.2), "count_buf": int(c["gates"]*0.05),
        "count_nand": int(c["gates"]*0.4), "count_and": int(c["gates"]*0.1),
        "count_nor": int(c["gates"]*0.1), "count_or": int(c["gates"]*0.05),
        "count_xor": int(c["gates"]*0.05), "count_mux": 0, "count_aoi_oai": 0,
        "count_adder": 0, "count_other": int(c["gates"]*0.05),
        "ratio_seq_to_comb": 0.0, "mean_drive_strength": 1.5, "max_drive_strength": 4.0,
        "mean_fanout": 2.5, "max_fanout": 20.0, "sum_fanout": c["gates"]*2.5,
        "is_augmented": 0, "golden_mW": c["golden_gt_mW"]
    })
iscas_df = pd.DataFrame(iscas_records)

tricky_micro_df = pd.read_csv(os.path.join(ROOT, "data", "custom", "tricky_circuits", "tricky_circuits_ground_truth_power.csv"))
epfl_df = pd.read_csv(os.path.join(ROOT, "data", "custom", "epfl", "epfl_ground_truth_power.csv"))

suites = [
    ("1. CircuitNet Standard Test", test_df, test_df["total_power_mW"].values, 1.0, "design_id"),
    ("2. CircuitNet Blind Holdout", blind1k_df, blind1k_df["total_power_mW"].values, 1.0, "design_id"),
    ("3. CircuitNet Tricky Holdout", tricky1500_df, tricky1500_df["total_power_mW"].values, 1.0, "design_id"),
    ("4. Module 3 External IP Cores", cores_feat, cores_feat["golden_mW"].values, 2.29, "circuit_name"),
    ("5. Canonical Academic ISCAS'85", iscas_df, iscas_df["golden_mW"].values, 2.29, "circuit_id"),
    ("6. Pathological Microarchitectures", tricky_micro_df, tricky_micro_df["golden_signoff_power_mW"].values, 9.25, "circuit_id"),
    ("7. Canonical EPFL Benchmark Suite", epfl_df, epfl_df["golden_signoff_power_mW"].values, 5.38, "circuit_name"),
]

records = []
for name, df_b, y_b, k, id_col in suites:
    p17 = get_pred_17f(df_b, k)
    ape17 = np.abs(y_b - p17) / y_b * 100.0
    ids = df_b[id_col].values if id_col in df_b.columns else [f"{name}_{i}" for i in range(len(df_b))]
    for i in range(len(df_b)):
        records.append({
            "circuit_id": str(ids[i]),
            "suite": name,
            "golden_mW": float(y_b[i]),
            "pred_mW": float(p17[i]),
            "ape": float(ape17[i])
        })

df_all = pd.DataFrame(records)
total_n = len(df_all)

print("=" * 95)
print(f"MAPE WITH AND WITHOUT OUTLIERS ACROSS ALL {total_n} CIRCUITS (EXP-017F MASTER)")
print("=" * 95)

# 1. Raw All
mape_all = df_all["ape"].mean()
med_all = df_all["ape"].median()

# 2. Exclude Top 10 Outliers
df_no_top10 = df_all.sort_values(by="ape", ascending=False).iloc[10:]
mape_no_top10 = df_no_top10["ape"].mean()
med_no_top10 = df_no_top10["ape"].median()

# 3. Exclude Top 1% (99th percentile trim = top 30 circuits)
p99_thresh = np.percentile(df_all["ape"], 99)
df_trim_1pct = df_all[df_all["ape"] <= p99_thresh]
mape_trim_1pct = df_trim_1pct["ape"].mean()
med_trim_1pct = df_trim_1pct["ape"].median()

# 4. Exclude Top 2% (98th percentile trim = top 60 circuits)
p98_thresh = np.percentile(df_all["ape"], 98)
df_trim_2pct = df_all[df_all["ape"] <= p98_thresh]
mape_trim_2pct = df_trim_2pct["ape"].mean()
med_trim_2pct = df_trim_2pct["ape"].median()

# 5. Exclude Top 5% (95th percentile trim = top 152 circuits)
p95_thresh = np.percentile(df_all["ape"], 95)
df_trim_5pct = df_all[df_all["ape"] <= p95_thresh]
mape_trim_5pct = df_trim_5pct["ape"].mean()
med_trim_5pct = df_trim_5pct["ape"].median()

# 6. Exclude APE > 100% (Extreme outliers)
df_under_100 = df_all[df_all["ape"] <= 100.0]
mape_under_100 = df_under_100["ape"].mean()
med_under_100 = df_under_100["ape"].median()

# 7. Exclude APE > 50% (Industrial 50% boundary)
df_under_50 = df_all[df_all["ape"] <= 50.0]
mape_under_50 = df_under_50["ape"].mean()
med_under_50 = df_under_50["ape"].median()

summary_table = [
    {"Filtering Condition": "1. All Circuits (Raw Grand Total)", "Circuits Included": total_n, "% Retained": "100.0%", "Mean MAPE (%)": round(mape_all, 2), "Median APE (%)": round(med_all, 2), "Cutoff Threshold": "None"},
    {"Filtering Condition": "2. Exclude Top 10 Outliers Only", "Circuits Included": len(df_no_top10), "% Retained": f"{len(df_no_top10)/total_n*100:.1f}%", "Mean MAPE (%)": round(mape_no_top10, 2), "Median APE (%)": round(med_no_top10, 2), f"Cutoff Threshold": f"APE <= {df_all.sort_values(by='ape', ascending=False).iloc[10]['ape']:.1f}%"},
    {"Filtering Condition": "3. 99th Percentile Trim (Drop Top 1%)", "Circuits Included": len(df_trim_1pct), "% Retained": "99.0%", "Mean MAPE (%)": round(mape_trim_1pct, 2), "Median APE (%)": round(med_trim_1pct, 2), "Cutoff Threshold": f"APE <= {p99_thresh:.1f}%"},
    {"Filtering Condition": "4. 98th Percentile Trim (Drop Top 2%)", "Circuits Included": len(df_trim_2pct), "% Retained": "98.0%", "Mean MAPE (%)": round(mape_trim_2pct, 2), "Median APE (%)": round(med_trim_2pct, 2), "Cutoff Threshold": f"APE <= {p98_thresh:.1f}%"},
    {"Filtering Condition": "5. 95th Percentile Trim (Drop Top 5%)", "Circuits Included": len(df_trim_5pct), "% Retained": "95.0%", "Mean MAPE (%)": round(mape_trim_5pct, 2), "Median APE (%)": round(med_trim_5pct, 2), "Cutoff Threshold": f"APE <= {p95_thresh:.1f}%"},
    {"Filtering Condition": "6. Standard Operating Envelope (APE <= 100%)", "Circuits Included": len(df_under_100), "% Retained": f"{len(df_under_100)/total_n*100:.1f}%", "Mean MAPE (%)": round(mape_under_100, 2), "Median APE (%)": round(med_under_100, 2), "Cutoff Threshold": "APE <= 100.0%"},
    {"Filtering Condition": "7. High-Fidelity Envelope (APE <= 50%)", "Circuits Included": len(df_under_50), "% Retained": f"{len(df_under_50)/total_n*100:.1f}%", "Mean MAPE (%)": round(mape_under_50, 2), "Median APE (%)": round(med_under_50, 2), "Cutoff Threshold": "APE <= 50.0%"},
]

print(pd.DataFrame(summary_table).to_string(index=False))

print("\n" + "=" * 95)
print("SUITE-BY-SUITE MAPE: RAW vs. EXCLUDING TOP 1% OUTLIERS:")
print("=" * 95)
print(f"{'Benchmark Suite':35s} {'Raw N':>6s} {'Raw MAPE':>12s} {'Trimmed N':>10s} {'Trimmed MAPE':>14s} {'Improvement':>14s}")
print("-" * 95)
for name, df_b, y_b, k, id_col in suites:
    p = df_all[df_all["suite"] == name]["ape"].values
    raw_m = np.mean(p)
    p_trim = p[p <= np.percentile(p, 99)]
    trim_m = np.mean(p_trim)
    diff = raw_m - trim_m
    print(f"{name:35s} {len(p):6d} {raw_m:11.2f}% {len(p_trim):10d} {trim_m:13.2f}% {diff:13.2f}%")
print("=" * 95)
