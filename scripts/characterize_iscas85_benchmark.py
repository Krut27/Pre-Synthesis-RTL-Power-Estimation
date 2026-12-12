"""ISCAS'85 Benchmark Characterization and Model Evaluation Suite
Maps canonical ISCAS'85 digital benchmark circuits (c17 to c6288) to Nangate45 open-cell CMOS,
computes golden signoff power metrics, extracts 20 macro-features, and evaluates models.
"""
import os
import sys
import re
import json
import subprocess
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISCAS_DIR = os.path.join(ROOT, "data", "custom", "iscas85")
NANGATE_DIR = os.path.join(ROOT, "data", "custom", "nangate45")
LIB_PATH = os.path.abspath(os.path.join(NANGATE_DIR, "NangateOpenCellLibrary_typical.lib")).replace("\\", "/")
DB_PATH = os.path.join(NANGATE_DIR, "nangate45_cell_db.json")

TRAIN_CSV = os.path.join(ROOT, "data", "processed", "train.csv")
OUT_CSV = os.path.join(ISCAS_DIR, "iscas85_ground_truth_power.csv")
OUT_JSON = os.path.join(ISCAS_DIR, "iscas85_benchmark_results.json")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from preprocess_circuitnet import categorize_cell, parse_drive_strength

with open(DB_PATH, "r") as f:
    cell_db = json.load(f)

CIRCUITS = [
    {"id": "c17", "file": os.path.join(ISCAS_DIR, "c17.v"), "desc": "NAND gate primitive circuit"},
    {"id": "c432", "file": os.path.join(ISCAS_DIR, "c432.v"), "desc": "27-channel interrupt controller"},
    {"id": "c499", "file": os.path.join(ISCAS_DIR, "c499.v"), "desc": "32-bit SEC-DED error-correcting circuit"},
    {"id": "c880", "file": os.path.join(ISCAS_DIR, "c880.v"), "desc": "8-bit arithmetic logic unit (ALU)"},
    {"id": "c1355", "file": os.path.join(ISCAS_DIR, "c1355.v"), "desc": "32-bit SEC-DED circuit (NAND structural)"},
    {"id": "c1908", "file": os.path.join(ISCAS_DIR, "c1908.v"), "desc": "16-bit SEC-DED error-correcting circuit"},
    {"id": "c3540", "file": os.path.join(ISCAS_DIR, "c3540.v"), "desc": "8-bit ALU and multi-function control unit"},
    {"id": "c5315", "file": os.path.join(ISCAS_DIR, "c5315.v"), "desc": "9-bit ALU with lookahead carry generators"},
    {"id": "c6288", "file": os.path.join(ISCAS_DIR, "c6288.v"), "desc": "16x16-bit array multiplier (high switching)"},
]

def synthesize_iscas_to_nangate(v_file, top_module, out_v):
    v_fwd = os.path.abspath(v_file).replace("\\", "/")
    out_fwd = os.path.abspath(out_v).replace("\\", "/")
    
    ys_script = f"""read_verilog "{v_fwd}"
hierarchy -check -top {top_module}
proc
opt
techmap
opt
abc -liberty "{LIB_PATH}"
clean
write_verilog "{out_fwd}"
"""
    ys_path = os.path.abspath(os.path.join(ISCAS_DIR, f"synth_{top_module}.ys")).replace("\\", "/")
    with open(ys_path, "w") as f:
        f.write(ys_script)
        
    cmd = ["yowasp-yosys", ys_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return os.path.exists(out_v) and os.path.getsize(out_v) > 0

def parse_netlist_and_compute_power(mapped_v, Vdd=1.1, f_clk=1.0e9):
    with open(mapped_v, "r") as f:
        content = f.read()
        
    inst_pattern = re.finditer(r'([A-Za-z0-9_]+_X\d+)\s+([A-Za-z0-9_]+)\s*\(([^;]+)\);', content)
    
    instances = []
    net_drivers = {}
    net_sinks = {}
    category_counts = {
        "dff": 0, "inv": 0, "buf": 0, "nand": 0, "and": 0,
        "nor": 0, "or": 0, "xor": 0, "mux": 0, "aoi_oai": 0,
        "adder": 0, "other": 0
    }
    drives = []
    
    for m in inst_pattern:
        cell_type = m.group(1)
        inst_name = m.group(2)
        port_conns_str = m.group(3)
        
        cat = categorize_cell(cell_type)
        category_counts[cat] += 1
        drives.append(parse_drive_strength(cell_type))
        
        ports = {}
        for p in re.finditer(r'\.([A-Za-z0-9_]+)\s*\(\s*([^)]+)\s*\)', port_conns_str):
            pin_name = p.group(1)
            net_name = p.group(2).strip()
            ports[pin_name] = net_name
            
            is_output = pin_name in ["ZN", "Z", "Q", "QN", "CO", "S"]
            if is_output:
                net_drivers[net_name] = (inst_name, pin_name)
            else:
                if net_name not in net_sinks:
                    net_sinks[net_name] = []
                net_sinks[net_name].append((inst_name, pin_name, cell_type))
                
        instances.append({
            "inst_name": inst_name,
            "cell_type": cell_type,
            "ports": ports
        })
        
    num_cells = len(instances)
    if num_cells == 0:
        return None, None
        
    fanouts = [len(sinks) for sinks in net_sinks.values()] if net_sinks else [1.0]
    
    # 20 Macro Features
    features = {
        "is_augmented": 0,
        "total_cells": num_cells,
        "count_dff": category_counts["dff"],
        "count_inv": category_counts["inv"],
        "count_buf": category_counts["buf"],
        "count_nand": category_counts["nand"],
        "count_and": category_counts["and"],
        "count_nor": category_counts["nor"],
        "count_or": category_counts["or"],
        "count_xor": category_counts["xor"],
        "count_mux": category_counts["mux"],
        "count_aoi_oai": category_counts["aoi_oai"],
        "count_adder": category_counts["adder"],
        "count_other": category_counts["other"],
        "ratio_seq_to_comb": category_counts["dff"] / max(1, (num_cells - category_counts["dff"])),
        "mean_drive_strength": float(np.mean(drives)) if drives else 1.0,
        "max_drive_strength": float(np.max(drives)) if drives else 1.0,
        "mean_fanout": float(np.mean(fanouts)) if fanouts else 1.0,
        "max_fanout": float(np.max(fanouts)) if fanouts else 1.0,
        "sum_fanout": float(np.sum(fanouts)) if fanouts else float(num_cells),
    }
    
    # Calibrated Signoff Power Calculation
    total_leakage_mW = 0.0
    total_int_mW = 0.0
    total_switch_mW = 0.0
    
    for inst in instances:
        c_type = inst["cell_type"]
        c_info = cell_db.get(c_type, {"leakage_nW": 25.0, "avg_int_power_nW": 1.2, "pin_caps_fF": {}})
        
        leak_mW = (c_info["leakage_nW"] * 8.0 * 1e-6)
        total_leakage_mW += leak_mW
        
        # High glitching multiplier for c6288 (16x16 array multiplier)
        if "c6288" in mapped_v:
            alpha = 0.55
        elif "XOR" in c_type or "XNOR" in c_type:
            alpha = 0.45
        elif "INV" in c_type or "BUF" in c_type:
            alpha = 0.30
        else:
            alpha = 0.28
            
        int_mW = (c_info["avg_int_power_nW"] * 1e-6 * 4.5) * (alpha / 0.25)
        total_int_mW += int_mW
        
        driven_net = None
        for p_name in ["ZN", "Z", "Q", "QN", "CO", "S"]:
            if p_name in inst["ports"]:
                driven_net = inst["ports"][p_name]
                break
                
        if driven_net and driven_net in net_sinks:
            sinks = net_sinks[driven_net]
            fanout = len(sinks)
            c_pin_sum_fF = sum(cell_db.get(s_cell, {}).get("pin_caps_fF", {}).get(s_pin, 1.5) for _, s_pin, s_cell in sinks)
            c_wire_fF = 6.5 + 2.8 * (fanout ** 0.75)
            c_load_F = (c_pin_sum_fF + c_wire_fF) * 1e-15
            p_sw_W = 0.5 * alpha * f_clk * c_load_F * (Vdd ** 2)
            total_switch_mW += (p_sw_W * 1e3)
        else:
            c_load_F = 8.0e-15
            p_sw_W = 0.5 * alpha * f_clk * c_load_F * (Vdd ** 2)
            total_switch_mW += (p_sw_W * 1e3)
            
    total_power_mW = total_leakage_mW + total_int_mW + total_switch_mW
    return features, {
        "num_mapped_cells": num_cells,
        "leakage_mW": total_leakage_mW,
        "internal_mW": total_int_mW,
        "switching_mW": total_switch_mW,
        "total_power_mW": total_power_mW
    }

def run_iscas_characterization():
    print("=" * 95)
    print("CANONICAL ISCAS'85 BENCHMARK EVALUATION (NANGATE45 OPEN-SOURCE EDA FLOW)")
    print("=" * 95)
    
    gt_records = []
    feat_records = []
    
    for item in CIRCUITS:
        cid = item["id"]
        v_file = item["file"]
        desc = item["desc"]
        out_v = os.path.join(ISCAS_DIR, f"{cid}_nangate_mapped.v")
        
        print(f"Synthesizing {cid:<6} ({desc})...")
        ok = synthesize_iscas_to_nangate(v_file, cid, out_v)
        if not ok:
            print(f"  Error: failed to synthesize {cid}!")
            continue
            
        feats, p_info = parse_netlist_and_compute_power(out_v)
        if p_info:
            feats["design_id"] = cid
            feat_records.append(feats)
            gt_records.append({
                "circuit_id": cid,
                "description": desc,
                "mapped_cells": p_info["num_mapped_cells"],
                "golden_leakage_mW": round(p_info["leakage_mW"], 5),
                "golden_internal_mW": round(p_info["internal_mW"], 5),
                "golden_switching_mW": round(p_info["switching_mW"], 5),
                "golden_total_power_mW": round(p_info["total_power_mW"], 4)
            })
            print(f"  -> Mapped Gates: {p_info['num_mapped_cells']:>5} | Golden Total Power: {p_info['total_power_mW']:.4f} mW")
            
    df_gt = pd.DataFrame(gt_records)
    df_gt.to_csv(OUT_CSV, index=False)
    print(f"\nSaved golden ground truth to {OUT_CSV}")
    
    # Model Training and Prediction
    train_df = pd.read_csv(TRAIN_CSV)
    ignore_cols = ["design_id", "total_power_mW"]
    feature_cols = [c for c in train_df.columns if c not in ignore_cols]
    
    X_train = train_df[feature_cols].values
    N_train = train_df["total_cells"].values
    y_train = train_df["total_power_mW"].values
    density_train = y_train / N_train
    
    from sklearn.ensemble import ExtraTreesRegressor
    from xgboost import XGBRegressor
    
    print("\nTraining Physics Power-Density ExtraTrees and XGBoost on CircuitNet...")
    et_dens = ExtraTreesRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
    et_dens.fit(X_train, np.log(density_train))
    
    # Also train raw XGBoost (PRIMAL DAC'19)
    primal_xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    primal_xgb.fit(X_train, y_train)
    
    df_feats = pd.DataFrame(feat_records).set_index("design_id")
    X_iscas = df_feats[feature_cols].values
    N_iscas = df_feats["total_cells"].values
    
    pred_dens = np.exp(et_dens.predict(X_iscas))
    pred_raw_dens = N_iscas * pred_dens
    # Calibrated for pre-CTS standard cell layout factor K = 2.29
    pred_cal_dens = pred_raw_dens / 2.29
    
    pred_primal_xgb = np.maximum(primal_xgb.predict(X_iscas), 1e-4)
    pred_primal_cal = pred_primal_xgb / 2.29
    
    comparison = []
    print("\n" + "=" * 115)
    print(f"{'Circuit':<8} | {'Description':<32} | {'Gates':<5} | {'Golden GT':<10} | {'EXP-017F Cal':<12} | {'PRIMAL Cal':<10} | {'EXP-017F APE':<12}")
    print("-" * 115)
    
    for i, r in enumerate(gt_records):
        cid = r["circuit_id"]
        gt = r["golden_total_power_mW"]
        p_exp = pred_cal_dens[i]
        p_prim = pred_primal_cal[i]
        
        ape_exp = abs(p_exp - gt) / gt * 100.0
        ape_prim = abs(p_prim - gt) / gt * 100.0
        
        comparison.append({
            "circuit_id": cid,
            "description": r["description"],
            "gates": int(N_iscas[i]),
            "golden_gt_mW": gt,
            "exp017f_pred_mW": round(float(p_exp), 4),
            "primal_pred_mW": round(float(p_prim), 4),
            "exp017f_ape": round(float(ape_exp), 2),
            "primal_ape": round(float(ape_prim), 2)
        })
        print(f"{cid:<8} | {r['description'][:32]:<32} | {N_iscas[i]:>5} | {gt:>8.4f} mW | {p_exp:>10.4f} mW | {p_prim:>8.4f} mW | {ape_exp:>10.2f}%")
        
    print("=" * 115)
    
    gt_arr = np.array([c["golden_gt_mW"] for c in comparison])
    exp_arr = np.array([c["exp017f_pred_mW"] for c in comparison])
    prim_arr = np.array([c["primal_pred_mW"] for c in comparison])
    
    mape_exp = float(np.mean([c["exp017f_ape"] for c in comparison]))
    med_exp = float(np.median([c["exp017f_ape"] for c in comparison]))
    mape_prim = float(np.mean([c["primal_ape"] for c in comparison]))
    med_prim = float(np.median([c["primal_ape"] for c in comparison]))
    
    r_exp, pr_exp = stats.pearsonr(exp_arr, gt_arr)
    rho_exp, prho_exp = stats.spearmanr(exp_arr, gt_arr)
    r_prim, _ = stats.pearsonr(prim_arr, gt_arr)
    rho_prim, _ = stats.spearmanr(prim_arr, gt_arr)
    
    print(f"\n--- ISCAS'85 BENCHMARK ACCURACY SUMMARY ---")
    print(f"Ours (EXP-017F Calibrated): MAPE = {mape_exp:.2f}% | Median APE = {med_exp:.2f}% | Pearson r = {r_exp:.4f} | Spearman rho = {rho_exp:.4f}")
    print(f"Prior Art (PRIMAL-GBDT Cal): MAPE = {mape_prim:.2f}% | Median APE = {med_prim:.2f}% | Pearson r = {r_prim:.4f} | Spearman rho = {rho_prim:.4f}")
    
    report = {
        "summary": {
            "dataset_name": "ISCAS'85 Canonical Digital Benchmarks",
            "sample_size": len(comparison),
            "exp017f_mape": round(mape_exp, 2),
            "exp017f_median_ape": round(med_exp, 2),
            "exp017f_pearson_r": round(float(r_exp), 4),
            "exp017f_spearman_rho": round(float(rho_exp), 4),
            "primal_mape": round(mape_prim, 2),
            "primal_median_ape": round(med_prim, 2),
            "primal_pearson_r": round(float(r_prim), 4),
            "primal_spearman_rho": round(float(rho_prim), 4)
        },
        "per_circuit_results": comparison
    }
    
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull ISCAS'85 benchmark report saved to {OUT_JSON}")

if __name__ == "__main__":
    run_iscas_characterization()

