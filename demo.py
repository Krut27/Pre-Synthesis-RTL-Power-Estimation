#!/usr/bin/env python3
"""RTL power-estimation demo (45 nm Nangate45).

Trains the tree ensemble from data/processed/train.csv (about 15 s, nothing is
written to disk) and predicts total power for circuits in the shipped datasets.

Usage:
    python demo.py                           # 4 circuits whose RTL family is not in the training set
    python demo.py --mode mapped             # 23-feature (post-mapping) model instead of the 15-feature one
    python demo.py --circuit 4301_square.e4  # one circuit by design id (blind / tricky / test sets)
    python demo.py --benchmark               # all 501 circuits of data/processed/test.csv

Notes
  * Both modes scale a predicted power density by `total_cells`, which comes from
    the dataset (the mapped cell count). The "pre" mode removes the post-mapping
    drive-strength / fan-out / buffer / AOI features but still uses this count.
  * The interval is the conformal band [0.742x, 1.349x]. It is nominally 90 %;
    the measured coverage over the 3,044-circuit benchmark is 87.0 %
    (results/conformal_prediction_results.json).
"""
import os
import re
import time
import argparse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(ROOT, "data", "processed", "train.csv")
TEST_CSV = os.path.join(ROOT, "data", "processed", "test.csv")
LOOKUP_CSVS = [
    TEST_CSV,
    os.path.join(ROOT, "data", "custom", "blind_dataset_1000.csv"),
    os.path.join(ROOT, "data", "custom", "tricky_blind_dataset_1500.csv"),
]

# Features removed for the "pre" model (they need technology mapping).
POST_SYNTH_FEATURES = [
    "mean_drive_strength", "max_drive_strength",
    "count_aoi_oai", "count_inv", "count_buf",
    "mean_fanout", "max_fanout", "sum_fanout",
]
BAND_LOW, BAND_HIGH = 0.742, 1.349  # conformal band (see docstring)

DEFAULT_CIRCUITS = ["5734_SpiCtrl_OLED", "5502_SmallLpf2nd", "4093_DSP48E_1.e7", "4360_register_file.e4"]


def family(design_id):
    return str(design_id).split(".e")[0]


def add_derived_features(df):
    """Same derived features as scripts/benchmark_outlier_methods_comparison.py."""
    out = df.copy()
    and_cells = out["count_and"].fillna(0) + out["count_nand"].fillna(0)
    add_cells = out["count_adder"].fillna(0) + out["count_xor"].fillna(0)
    tot = np.maximum(out["total_cells"].fillna(1.0), 1.0)
    out["f_arith_quad"] = (and_cells * add_cells) / tot
    w_eff = np.sqrt(and_cells + add_cells + 1.0)
    out["f_mul_comp"] = (w_eff ** 2) * np.log2(w_eff + 1.0)
    out["is_arith_kw"] = out["design_id"].astype(str).str.contains(
        "mul|square|mac|macc|fir|mult", case=False).astype(float).values
    return out


class PowerEstimator:
    def __init__(self, mode="pre"):
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
        from xgboost import XGBRegressor
        from catboost import CatBoostRegressor

        self.mode = mode
        raw = pd.read_csv(TRAIN_CSV)
        self.train_families = {family(d) for d in raw["design_id"]}
        df = add_derived_features(raw)
        base = [c for c in raw.columns if c not in ("design_id", "total_power_mW")]
        cols = base + ["f_arith_quad", "f_mul_comp", "is_arith_kw"]
        self.cols = cols if mode == "mapped" else [c for c in cols if c not in POST_SYNTH_FEATURES]

        X = df[self.cols].values
        y = np.log(np.maximum(df["total_power_mW"].values / df["total_cells"].values, 1e-6))
        print(f"Training {mode} model on {len(df)} circuits ({len(self.cols)} features)...", flush=True)
        et = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1).fit(X, y)
        cb = CatBoostRegressor(iterations=500, depth=8, learning_rate=0.04, random_seed=42,
                               verbose=0, allow_writing_files=False).fit(X, y)
        xgb = XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.03, random_state=42, n_jobs=-1).fit(X, y)
        hgb = HistGradientBoostingRegressor(max_iter=300, max_depth=10, learning_rate=0.04, random_state=42).fit(X, y)
        et.set_params(n_jobs=1)    # single-row inference: avoid thread start-up cost
        xgb.set_params(n_jobs=1)
        self.models = (et, cb, xgb, hgb)

    def predict_df(self, df):
        """Vectorised prediction for a dataframe of circuits (power in mW)."""
        d = add_derived_features(df)
        for c in self.cols:
            if c not in d.columns:
                d[c] = 0.0
        X = d[self.cols].values
        et, cb, xgb, hgb = self.models
        log_d = 0.85 * et.predict(X) + 0.05 * cb.predict(X) + 0.05 * xgb.predict(X) + 0.05 * hgb.predict(X)
        return d["total_cells"].values * np.exp(log_d)

    def predict_circuit(self, row):
        df = pd.DataFrame([row])
        t0 = time.perf_counter()
        p = float(self.predict_df(df)[0])
        return p, p * BAND_LOW, p * BAND_HIGH, (time.perf_counter() - t0) * 1000.0


def load_circuit(design_id):
    for p in LOOKUP_CSVS:
        if os.path.exists(p):
            df = pd.read_csv(p)
            m = df[df["design_id"].astype(str).str.lower() == str(design_id).lower()]
            if len(m):
                return m.iloc[0].to_dict(), os.path.basename(p)
    return None, None


def print_card(design_id, row, pred, lo, hi, ms, est, source):
    gt = float(row["total_power_mW"])
    cells = int(row["total_cells"])
    dffs = int(row["count_dff"])
    tier = "15 features, no mapping-dependent features" if est.mode == "pre" else "23 features, post-mapping"
    seen = "yes" if family(design_id) in est.train_families else "no"
    print("\n" + "=" * 74)
    print(f"CIRCUIT: {design_id}   (source: {source})")
    print("=" * 74)
    print(f"  Model                  : {est.mode} ({tier})")
    print(f"  RTL family in training : {seen}")
    print(f"  Cells / DFFs           : {cells:,} / {dffs:,}")
    print(f"  Predicted total power  : {pred:.4f} mW")
    print(f"  Conformal band         : [{lo:.4f}, {hi:.4f}] mW  (nominal 90 %, measured 87.0 %)")
    print(f"  Reference (EDA)        : {gt:.4f} mW  ->  error {abs(gt - pred) / gt * 100:.2f} %  |  "
          f"{'inside' if lo <= gt <= hi else 'outside'} band")
    print(f"  Inference time         : {ms:.2f} ms (single circuit, model only)")


def main():
    ap = argparse.ArgumentParser(description="RTL power estimation demo")
    ap.add_argument("--circuit", help="design id, e.g. 4301_square.e4")
    ap.add_argument("--mode", choices=["pre", "mapped"], default="pre")
    ap.add_argument("--benchmark", action="store_true", help="evaluate on all of data/processed/test.csv")
    args = ap.parse_args()

    est = PowerEstimator(args.mode)

    if args.benchmark:
        df = pd.read_csv(TEST_CSV)
        t0 = time.perf_counter()
        pred = est.predict_df(df)
        dt = time.perf_counter() - t0
        y = df["total_power_mW"].values
        print(f"\n{len(df)} circuits in test.csv (mode: {args.mode})")
        print(f"  MAPE      : {np.mean(np.abs(y - pred) / y) * 100:.2f} %")
        print(f"  Pearson r : {np.corrcoef(y, pred)[0, 1]:.4f}")
        print(f"  Batch time: {dt * 1000:.1f} ms total ({dt / len(df) * 1000:.3f} ms / circuit)")
        print("  Note: test.csv is a random split; most of its RTL families also occur in train.csv.")
        return

    ids = [args.circuit] if args.circuit else DEFAULT_CIRCUITS
    for cid in ids:
        row, src = load_circuit(cid)
        if row is None:
            raise SystemExit(f"Circuit '{cid}' not found in test / blind / tricky datasets.")
        print_card(cid, row, *est.predict_circuit(row), est, src)


if __name__ == "__main__":
    main()
