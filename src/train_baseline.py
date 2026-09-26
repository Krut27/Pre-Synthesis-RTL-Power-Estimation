import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from scipy.stats import spearmanr, kendalltau

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")

def evaluate_predictions(y_true, y_pred, model_name="Model"):
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-4))) * 100
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    rho, _ = spearmanr(y_true, y_pred)
    tau, _ = kendalltau(y_true, y_pred)
    pearson = np.corrcoef(y_true, y_pred)[0, 1]
    
    print(f"\n=================== {model_name} ===================")
    print(f"  MAPE:        {mape:.2f}%")
    print(f"  MAE:         {mae:.4f} mW")
    print(f"  RMSE:        {rmse:.4f} mW")
    print(f"  Spearman rho: {rho:.4f}")
    print(f"  Kendall tau:  {tau:.4f}")
    print(f"  Pearson r:    {pearson:.4f}")
    return {
        "model": model_name,
        "mape": mape, "mae": mae, "rmse": rmse,
        "spearman_rho": rho, "kendall_tau": tau, "pearson_r": pearson
    }

def run_baselines():
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    
    # Feature columns
    ignore_cols = ["design_id", "total_power_mW"]
    feature_cols = [c for c in train_df.columns if c not in ignore_cols]
    
    X_train = train_df[feature_cols].values
    y_train = train_df["total_power_mW"].values
    
    X_test = test_df[feature_cols].values
    y_test = test_df["total_power_mW"].values
    
    results = []

    # 1. Baseline 1: Analytical Physics Heuristic (Linear scaling with capacitance heuristic)
    # P_est = alpha_typ * C_cell_avg * V^2 * f * total_cells
    # In CircuitNet 45nm, average cell power is ~1.5 - 3 uW / cell (0.002 mW/cell)
    # We calibrate a single physical constant k = mean(y_train) / mean(X_train[:, total_cells])
    k_analytical = np.mean(y_train) / np.mean(train_df["total_cells"].values)
    y_pred_analytical = test_df["total_cells"].values * k_analytical
    res_ana = evaluate_predictions(y_test, y_pred_analytical, model_name="1. Analytical Physics Heuristic")
    results.append(res_ana)

    # 2. Baseline 2: Ridge Regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    y_pred_ridge = np.maximum(0, ridge.predict(X_test))
    res_ridge = evaluate_predictions(y_test, y_pred_ridge, model_name="2. Ridge Regression")
    results.append(res_ridge)

    # 3. Baseline 3: Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = np.maximum(0, rf.predict(X_test))
    res_rf = evaluate_predictions(y_test, y_pred_rf, model_name="3. Random Forest Regressor")
    results.append(res_rf)

    # 4. Baseline 4: XGBoost Regressor
    xgb = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb.fit(X_train, y_train)
    y_pred_xgb = np.maximum(0, xgb.predict(X_test))
    res_xgb = evaluate_predictions(y_test, y_pred_xgb, model_name="4. XGBoost Regressor (Increment 1)")
    results.append(res_xgb)

    # Summary table
    res_df = pd.DataFrame(results)
    out_table = os.path.join(DATA_DIR, "increment1_baseline_results.csv")
    res_df.to_csv(out_table, index=False)
    print("\n\n################### SUMMARY OF INCREMENT 1 ###################")
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    run_baselines()
