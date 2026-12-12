"""Extract true Nangate45 gate-level features from mapped netlists (*_nangate_mapped.v)
using the exact feature definitions from preprocess_circuitnet.py:
  total_cells, count_dff, count_inv, count_buf, count_nand, count_and, count_nor,
  count_or, count_xor, count_mux, count_aoi_oai, count_adder, count_other,
  ratio_seq_to_comb, mean_drive_strength, max_drive_strength, mean_fanout, max_fanout, sum_fanout
"""
import os
import sys
import re
import glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORES_DIR = os.path.join(ROOT, "data", "custom", "cores")
OUT_CSV = os.path.join(CORES_DIR, "cores_gate_level_features.csv")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from preprocess_circuitnet import categorize_cell, parse_drive_strength

def parse_mapped_verilog(v_path):
    with open(v_path, "r") as f:
        content = f.read()

    inst_pattern = re.finditer(r'([A-Za-z0-9_]+_X\d+)\s+([A-Za-z0-9_]+)\s*\(([^;]+)\);', content)
    
    category_counts = {
        "dff": 0, "inv": 0, "buf": 0, "nand": 0, "and": 0,
        "nor": 0, "or": 0, "xor": 0, "mux": 0, "aoi_oai": 0,
        "adder": 0, "other": 0
    }
    
    drives = []
    net_sinks = {}
    net_drivers = {}
    
    total_cells = 0
    for m in inst_pattern:
        total_cells += 1
        cell_name = m.group(1)
        inst_name = m.group(2)
        port_conns_str = m.group(3)
        
        cat = categorize_cell(cell_name)
        category_counts[cat] += 1
        
        drive = parse_drive_strength(cell_name)
        drives.append(drive)
        
        for p in re.finditer(r'\.([A-Za-z0-9_]+)\s*\(\s*([^)]+)\s*\)', port_conns_str):
            pin_name = p.group(1)
            net_name = p.group(2).strip()
            
            if pin_name in ["ZN", "Z", "Q", "QN", "CO", "S"]:
                net_drivers[net_name] = inst_name
            else:
                if net_name not in net_sinks:
                    net_sinks[net_name] = []
                net_sinks[net_name].append(inst_name)
                
    if total_cells == 0:
        return None
        
    fanouts = [len(sinks) for sinks in net_sinks.values()] if net_sinks else [1.0]
    
    cid = os.path.basename(v_path).replace("_nangate_mapped.v", "")
    row = {
        "design_id": cid,
        "is_augmented": 0,
        "total_cells": total_cells,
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
        "ratio_seq_to_comb": category_counts["dff"] / max(1, (total_cells - category_counts["dff"])),
        "mean_drive_strength": float(np.mean(drives)) if drives else 1.0,
        "max_drive_strength": float(np.max(drives)) if drives else 1.0,
        "mean_fanout": float(np.mean(fanouts)) if fanouts else 1.0,
        "max_fanout": float(np.max(fanouts)) if fanouts else 1.0,
        "sum_fanout": float(np.sum(fanouts)) if fanouts else float(total_cells),
    }
    return row

def extract_all():
    records = []
    files = sorted(glob.glob(os.path.join(CORES_DIR, "*_nangate_mapped.v")))
    for f in files:
        r = parse_mapped_verilog(f)
        if r:
            records.append(r)
            print(f"{r['design_id']:<16}: {r['total_cells']:>5} cells | "
                  f"DFF={r['count_dff']:>3}, INV={r['count_inv']:>3}, NAND={r['count_nand']:>3}, "
                  f"AND={r['count_and']:>3}, XOR={r['count_xor']:>3}, AOI={r['count_aoi_oai']:>3}, "
                  f"MeanFanout={r['mean_fanout']:.2f}")
    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved verified gate-level features to {OUT_CSV}")

if __name__ == "__main__":
    extract_all()

