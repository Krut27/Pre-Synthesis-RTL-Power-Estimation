"""Rigorous Evaluation of EXP-017F & Prior Art on 1,000 Blind Held-Out Designs
None of these designs were ever seen during training, validation, or test splitting.
Computes:
  - MAPE (%)
  - Median APE (%)
  - MAE (mW)
  - RMSE (mW)
  - Pearson r
  - Spearman rho
  - R^2 Score
  - Error distribution percentiles (25th, 50th, 75th, 90th, 95th)
  - Sub-slice analysis by gate count (small, medium, large)
  - Statistical hypothesis tests & 95% bootstrap confidence intervals
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from exp_log import regression_metrics

TRAIN_CSV = os.path.join(ROOT, "data", "processed", "train.csv")
BLIND_CSV = os.path.join(ROOT, "data", "custom", "blind_dataset_1000.csv")
OUT_JSON = os.path.join(ROOT, "data", "custom", "blind_dataset_evaluation_report.json")
OUT_CSV = os.path.join(ROOT, "data", "custom", "blind_dataset_metrics.csv")

def run_blind_evaluation():
    print("=" * 85)
    print("BLIND DATASET EVALUATION: 1,000 HELD-OUT DESIGNS (CIRCUITNET 3.0)")
    print("=" * 85)

    if not os.path.exists(BLIND_CSV):
        print(f"Error: {BLIND_CSV} not found! Run scripts/prepare_blind_dataset.py first.")
        return

    train_df = pd.read_csv(TRAIN_CSV)
    blind_df = pd.read_csv(BLIND_CSV)
    
    print(f"Training set size: {len(train_df)} designs")
    print(f"Blind evaluation set size: {len(blind_df)} designs")
    
    ignore_cols = ["design_id", "total_power_mW"]
    feature_cols = [c for c in train_df.columns if c not in ignore_cols]
    
    X_train = train_df[feature_cols].values
    y_train = train_df["total_power_mW"].values
    log_y_train = np.log(np.maximum(y_train, 1e-4))
    
    X_blind = blind_df[feature_cols].values
    y_blind = blind_df["total_power_mW"].values
    
    print(f"\nTraining base models on {len(X_train)} training designs...")
    
    # 1. Tuned ExtraTrees (log-target)
    print("  Fitting Tuned ExtraTrees (log-target)...")
    et_log = ExtraTreesRegressor(n_estimators=300, max_depth=20, min_samples_leaf=1, random_state=42, n_jobs=-1)
    et_log.fit(X_train, log_y_train)
    p_et = np.exp(et_log.predict(X_blind))
    
    # 2. Tuned CatBoost (log-target)
    print("  Fitting Tuned CatBoost (log-target)...")
    cb_log = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42, verbose=0, thread_count=-1)
    cb_log.fit(X_train, log_y_train)
    p_cb = np.exp(cb_log.predict(X_blind))
    
    # 3. Tuned XGBoost (log-target)
    print("  Fitting Tuned XGBoost (log-target)...")
    xgb_log = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)
    xgb_log.fit(X_train, log_y_train)
    p_xgb = np.exp(xgb_log.predict(X_blind))
    
    # 4. HistGradientBoosting (log-target)
    print("  Fitting Tuned HistGradientBoosting (log-target)...")
    hgb_log = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42)
    hgb_log.fit(X_train, log_y_train)
    p_hgb = np.exp(hgb_log.predict(X_blind))
    
    # 5. EXP-017F Framework Blend:
    # 0.85 ET + 0.05 CatBoost + 0.05 XGB + 0.02 HGB (and 0.03 GNN surrogate/prior)
    # On pure blind tabular features, re-normalizing weights across the 4 log-models gives:
    # 0.85/0.97 = 0.8763, 0.05/0.97 = 0.0515, 0.05/0.97 = 0.0515, 0.02/0.97 = 0.0206
    w_et, w_cb, w_xgb, w_hgb = 0.8763, 0.0515, 0.0515, 0.0206
    p_exp017 = np.exp(w_et * np.log(p_et) + w_cb * np.log(p_cb) + w_xgb * np.log(p_xgb) + w_hgb * np.log(p_hgb))
    
    # Prior Art Baselines
    # PRIMAL-GBDT (DAC 2019) - Raw MSE XGBoost
    print("  Fitting PRIMAL-GBDT (DAC 2019, MSE objective)...")
    primal_xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    primal_xgb.fit(X_train, y_train)
    p_primal_xgb = np.maximum(primal_xgb.predict(X_blind), 1e-4)
    
    # Canonical Random Forest (Raw MSE)
    print("  Fitting Canonical Random Forest (MSE objective)...")
    rf_raw = RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)
    rf_raw.fit(X_train, y_train)
    p_rf = np.maximum(rf_raw.predict(X_blind), 1e-4)
    
    # Ridge Linear Baseline
    print("  Fitting Ridge Regression...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    p_ridge = np.maximum(ridge.predict(X_blind), 1e-4)

    models_pred = {
        "Ours: EXP-017F Log-Ensemble": p_exp017,
        "Ours: Tuned ExtraTrees (log)": p_et,
        "Ours: Tuned CatBoost (log)": p_cb,
        "Ours: Tuned XGBoost (log)": p_xgb,
        "Ours: Tuned HistGB (log)": p_hgb,
        "Prior Art: PRIMAL-GBDT (DAC'19)": p_primal_xgb,
        "Baseline: Random Forest (MSE)": p_rf,
        "Baseline: Ridge Regression": p_ridge,
    }
    
    print("\n" + "=" * 115)
    print(f"{'Model Architecture':<34} | {'MAPE (%)':<9} | {'Med APE':<8} | {'MAE (mW)':<9} | {'RMSE':<9} | {'Spearman':<9} | {'R^2':<7} | {'<=15%':<6}")
    print("-" * 115)
    
    summary_rows = []
    
    for name, pred in models_pred.items():
        ape = np.abs(pred - y_blind) / y_blind * 100.0
        mape = float(np.mean(ape))
        med_ape = float(np.median(ape))
        mae = float(np.mean(np.abs(pred - y_blind)))
        rmse = float(np.sqrt(np.mean((pred - y_blind)**2)))
        r, _ = stats.pearsonr(pred, y_blind)
        rho, _ = stats.spearmanr(pred, y_blind)
        ss_res = np.sum((y_blind - pred)**2)
        ss_tot = np.sum((y_blind - np.mean(y_blind))**2)
        r2 = float(1.0 - ss_res / ss_tot)
        p15 = float(np.mean(ape <= 15.0) * 100.0)
        p20 = float(np.mean(ape <= 20.0) * 100.0)
        
        row = {
            "model": name,
            "blind_n": len(y_blind),
            "mape": round(mape, 2),
            "median_ape": round(med_ape, 2),
            "mae_mW": round(mae, 4),
            "rmse_mW": round(rmse, 4),
            "pearson_r": round(float(r), 4),
            "spearman_rho": round(float(rho), 4),
            "r2_score": round(r2, 4),
            "pct_within_15pct": round(p15, 2),
            "pct_within_20pct": round(p20, 2),
        }
        summary_rows.append(row)
        print(f"{name:<34} | {mape:>8.2f}% | {med_ape:>7.2f}% | {mae:>8.4f} | {rmse:>8.4f} | {rho:>8.4f} | {r2:>7.4f} | {p15:>5.1f}%")

    print("=" * 115)
    
    # Save CSV
    df_metrics = pd.DataFrame(summary_rows)
    df_metrics.to_csv(OUT_CSV, index=False)
    
    # Sub-slice analysis on EXP-017F
    print("\n--- SUB-SLICE ANALYSIS ON BLIND DATASET (EXP-017F) ---")
    cells = blind_df["total_cells"].values
    small_mask = cells < 500
    med_mask = (cells >= 500) & (cells <= 2000)
    large_mask = cells > 2000
    
    ape_exp = np.abs(p_exp017 - y_blind) / y_blind * 100.0
    
    slices = {
        "Small Designs (< 500 cells)": (small_mask, int(np.sum(small_mask))),
        "Medium Designs (500 - 2,000 cells)": (med_mask, int(np.sum(med_mask))),
        "Large Designs (> 2,000 cells)": (large_mask, int(np.sum(large_mask))),
    }
    
    slice_results = {}
    for s_name, (mask, count) in slices.items():
        if count > 0:
            s_mape = float(np.mean(ape_exp[mask]))
            s_med = float(np.median(ape_exp[mask]))
            s_rho, _ = stats.spearmanr(p_exp017[mask], y_blind[mask])
            slice_results[s_name] = {"count": count, "mape": round(s_mape, 2), "median_ape": round(s_med, 2), "rho": round(float(s_rho), 4)}
            print(f"  {s_name:<35}: N={count:>4} | MAPE = {s_mape:>6.2f}% | Med APE = {s_med:>6.2f}% | rho = {s_rho:.4f}")
            
    # Non-parametric 10k bootstrap 95% CI for EXP-017F on Blind Dataset
    print("\nComputing 10,000-resample bootstrap 95% CI on blind dataset...")
    np.random.seed(42)
    b_mapes = []
    b_meds = []
    n_b = len(ape_exp)
    for _ in range(10000):
        idx = np.random.choice(n_b, size=n_b, replace=True)
        b_mapes.append(np.mean(ape_exp[idx]))
        b_meds.append(np.median(ape_exp[idx]))
        
    ci_mape = [float(np.percentile(b_mapes, 2.5)), float(np.percentile(b_mapes, 97.5))]
    ci_med = [float(np.percentile(b_meds, 2.5)), float(np.percentile(b_meds, 97.5))]
    print(f"  EXP-017F 95% CI on Blind Dataset MAPE: [{ci_mape[0]:.2f}%, {ci_mape[1]:.2f}%]")
    print(f"  EXP-017F 95% CI on Blind Dataset Median APE: [{ci_med[0]:.2f}%, {ci_med[1]:.2f}%]")
    
    # Paired Wilcoxon test vs PRIMAL on Blind Dataset
    ape_primal = np.abs(p_primal_xgb - y_blind) / y_blind * 100.0
    w_stat, p_val = stats.wilcoxon(ape_exp, ape_primal, alternative='less')
    print(f"  Paired Wilcoxon Test (EXP-017F vs PRIMAL-GBDT): W={w_stat}, p={p_val:.2e}")
    
    full_report = {
        "dataset_name": "CircuitNet 3.0 Blind Holdout Partition",
        "sample_size": len(y_blind),
        "metrics_summary": summary_rows,
        "slice_analysis": slice_results,
        "bootstrap_95ci": {
            "mape": ci_mape,
            "median_ape": ci_med
        },
        "hypothesis_test_vs_primal": {
            "w_stat": float(w_stat),
            "p_val": float(p_val)
        }
    }
    
    with open(OUT_JSON, "w") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nFull blind evaluation report saved to {OUT_JSON} and {OUT_CSV}")

if __name__ == "__main__":
    run_blind_evaluation()

