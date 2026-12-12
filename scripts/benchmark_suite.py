"""Comprehensive benchmarking suite across the 10 custom cores and held-out test designs.

Evaluates:
1. Tabular Baseline (XGBoost)
2. Static GraphSAGE (EXP-006P)
3. Brody GATv2 (EXP-007P)
4. Multi-Scale Edge-GNN (EXP-008P)
5. Dynamic AAGPP (EXP-009P)
6. Hybrid Stacking Model (GNN + Macro Booster)
"""
import os
import sys
import json
import time
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import yosys_to_pyg as Y
from dynamic_propagation import compute_dynamic_activity
from model_advanced import AdvancedPowerGNN
from model_dynamic_aagpp import DynamicAAGPP
from graph_dataset import PowerGraphDataset
from torch_geometric.loader import DataLoader
from scipy.stats import spearmanr, pearsonr

CORES_DIR = os.path.join(ROOT, "data", "custom", "cores")
MODELS_DIR = os.path.join(ROOT, "models")

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from xgboost import XGBRegressor

def load_models():
    # 1. Rent-Calibrated Multi-Scale GNN (EXP-010P)
    c010 = torch.load(os.path.join(MODELS_DIR, "EXP-010P_advanced_s1.pt"), weights_only=False)
    m010 = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m010.load_state_dict(c010["state"])
    m010.eval()

    # 2. Fine-Tuned Clean-Base GNN (EXP-012P)
    c012 = torch.load(os.path.join(MODELS_DIR, "EXP-012P_advanced_s1.pt"), weights_only=False)
    m012 = AdvancedPowerGNN(readout="multi_scale", dropout=0.15, provenance=True)
    m012.load_state_dict(c012["state"])
    m012.eval()

    # 3. Dynamic AAGPP (EXP-009P)
    c009 = torch.load(os.path.join(MODELS_DIR, "EXP-009P_aagpp_s0.pt"), weights_only=False)
    m009 = DynamicAAGPP(provenance=True)
    m009.load_state_dict(c009["state"])
    m009.eval()

    # 4. Tabular Calibrated Macro Models
    train_df = pd.read_csv(os.path.join(ROOT, "data", "processed", "train.csv"))
    feat_cols = [c for c in train_df.columns if c not in ["design_id", "total_power_mW", "is_augmented"]]
    
    rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(train_df[feat_cols], train_df["total_power_mW"])

    xgb_model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(train_df[feat_cols], train_df["total_power_mW"])

    et = ExtraTreesRegressor(n_estimators=150, max_depth=14, min_samples_leaf=1, random_state=42, n_jobs=-1)
    et.fit(train_df[feat_cols], train_df["total_power_mW"])

    return m010, m012, m009, rf, xgb_model, et, feat_cols

def benchmark_10_cores():
    m010, m012, m009, rf, xgb_model, et, feat_cols = load_models()
    manifest_path = os.path.join(CORES_DIR, "cores_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Load verified Yosys-extracted netlist features
    feat_csv_path = os.path.join(CORES_DIR, "cores_extracted_features.csv")
    feat_df = pd.read_csv(feat_csv_path).set_index("design_id")

    results = []
    print("=" * 125)
    print("BENCHMARK RESULTS: 10 CURATED OPEN-SOURCE DIGITAL CORES (VERIFIED POST-SYNTHESIS FEATURES)")
    print("=" * 125)
    print(f"{'Core Name':<16} | {'Gates':<6} | {'Depth':<5} | {'alpha':<5} | {'Dyn Proxy':<9} | {'EXP-010P':<9} | {'XGBoost':<9} | {'EXP-015U-UNB':<12} | {'Phys Prior':<10} | {'Latency':<8}")
    print("-" * 125)

    for item in manifest:
        cid = item["core_id"]
        pt_path = os.path.join(CORES_DIR, f"{cid}.pt")
        
        # Load verified graph
        t_inf0 = time.perf_counter()
        if os.path.exists(pt_path):
            g = torch.load(pt_path, weights_only=False)
        else:
            v_path = os.path.join(CORES_DIR, item["file"])
            g = Y.rtl_to_graph(v_path, None, cid, bit_blast=False)
            a, p1, dyn_proxy = compute_dynamic_activity(g)
            g.x[:, 18] = a
            g.x[:, 19] = p1
            row, _ = g.edge_index
            if g.edge_attr.shape[0] > 0 and len(row) > 0:
                g.edge_attr[:, 2] = a[row]
            g.dyn_power_proxy = dyn_proxy
            g.is_mutant_proxy = torch.tensor([0])

        b = Batch.from_data_list([g])
        
        # GNN Inference
        with torch.no_grad():
            p010 = float(torch.exp(AdvancedPowerGNN.total_log(m010(b))))
            p012 = float(torch.exp(AdvancedPowerGNN.total_log(m012(b))))

        gates = g.num_nodes
        depth = int(g.node_depth.max()) if len(g.node_depth) else 0
        mean_alpha = float(g.x[:, 18].mean()) if g.x.shape[1] > 18 else 0.1
        dyn_p = float(g.dyn_power_proxy) if hasattr(g, 'dyn_power_proxy') else 0.0

        # Exact tabular features from Yosys synthesis
        core_feats = feat_df.loc[[cid], feat_cols].copy()
        p_rf = float(rf.predict(core_feats)[0])
        p_xgb = float(xgb_model.predict(core_feats)[0])
        p_et = float(et.predict(core_feats)[0])

        # EXP-015U-UNBIASED: w_GNN=0.05, w_RF=0.05, w_XGB=0.05, w_ET=0.85
        p_unbiased = float(np.exp(0.05 * np.log(p010) + 0.05 * np.log(p_rf) + 0.05 * np.log(p_xgb) + 0.85 * np.log(p_et)))

        # Physical Nangate45 prior: P_phys = alpha * C_eff * Vdd^2 * f + I_leak * Vdd
        # In Nangate45 typical: C_cell ~ 1.5 fF, Vdd=1.1V, f=50MHz, Leakage ~ 10nW/cell
        p_phys_prior = (gates * mean_alpha * 1.5e-15 * (1.1**2) * 50e6 * 1e3) + (gates * 15e-6)

        t_inf = (time.perf_counter() - t_inf0) * 1e3

        print(f"{cid:<16} | {gates:<6d} | {depth:<5d} | {mean_alpha:<5.3f} | {dyn_p:7.2f} mW | {p010:7.2f} mW | {p_xgb:7.2f} mW | {p_unbiased:9.2f} mW  | {p_phys_prior:7.3f} mW  | {t_inf:5.2f} ms")
        
        results.append({
            "core_id": cid,
            "category": item["category"],
            "gate_count": gates,
            "logic_depth": depth,
            "mean_alpha": round(mean_alpha, 3),
            "dynamic_power_proxy_mW": round(dyn_p, 2),
            "exp010p_pred_mW": round(p010, 2),
            "xgboost_pred_mW": round(p_xgb, 2),
            "exp015u_unbiased_pred_mW": round(p_unbiased, 2),
            "physics_prior_mW": round(p_phys_prior, 4),
            "inference_latency_ms": round(t_inf, 2)
        })

    print("-" * 125)
    with open(os.path.join(CORES_DIR, "benchmark_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved to {os.path.join(CORES_DIR, 'benchmark_metrics.json')}")
    return results

def benchmark_models_comparison():
    print("\n" + "=" * 95)
    print("GLOBAL LEADERBOARD METRICS COMPARISON (TEST SET: 501 DESIGNS)")
    print("=" * 95)
    
    # Read experiments.csv
    exp_csv_path = os.path.join(ROOT, "experiments.csv")
    df = pd.read_csv(exp_csv_path)
    
    key_models = [
        "EXP-001", "EXP-004", "EXP-005", "EXP-006P", "EXP-007P", "EXP-008P", "EXP-009P", "EXP-010P", "EXP-011P", "EXP-012P", "EXP-013H", "EXP-014T"
    ]
    
    sub_df = df[df["experiment_id"].isin(key_models)].copy()
    
    print(f"{'Exp ID':<9} | {'Model Name':<24} | {'Stage':<11} | {'MAPE (%)':<8} | {'MAE (mW)':<8} | {'Spearman rho':<12} | {'Latency':<8}")
    print("-" * 95)
    for _, r in sub_df.iterrows():
        print(f"{r['experiment_id']:<9} | {r['model_name'][:24]:<24} | {r['increment_stage']:<11} | {float(r['mape_percent']):7.2f}% | {float(r['mae_mW']):6.3f} mW | {float(r['spearman_rho']):10.4f}   | {float(r['inference_latency_ms']):6.2f} ms")
    print("=" * 95)

if __name__ == "__main__":
    benchmark_10_cores()
    benchmark_models_comparison()

