"""Shared metrics and experiments.csv writer."""
import csv
import os
import time

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_CSV = os.path.join(ROOT, "experiments.csv")


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "mape": float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1e-4)) * 100),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "spearman_rho": float(spearmanr(y_true, y_pred)[0]),
        "kendall_tau": float(kendalltau(y_true, y_pred)[0]),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


def log_run(exp_id, model_name, stage, dataset, train_n, test_n, features, m, latency_ms, notes, status="COMPLETED"):
    """Replace the row with this experiment_id (e.g. a SCHEDULED placeholder) or append a new one."""
    with open(EXP_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    new = [exp_id, time.strftime("%Y-%m-%d %H:%M"), model_name, stage, dataset, train_n, test_n, features,
           f"{m['mape']:.2f}", f"{m['mae']:.4f}", f"{m['rmse']:.4f}", f"{m['spearman_rho']:.4f}",
           f"{m['kendall_tau']:.4f}", f"{m['pearson_r']:.4f}", f"{latency_ms:.3f}", status, notes]
    assert len(new) == len(head), (len(new), len(head))
    for i, r in enumerate(rows[1:], 1):
        if r and r[0] == exp_id:
            rows[i] = new
            break
    else:
        rows.append(new)
    with open(EXP_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
