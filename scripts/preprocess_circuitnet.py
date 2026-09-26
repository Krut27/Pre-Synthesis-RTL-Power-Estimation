import os
import re
import json
import glob
import pandas as pd
import numpy as np
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
BASE_FINAL_DIR = os.path.join(DATA_DIR, "circuitnet_raw", "circuitNetv3", "dataset", "Final")
AUG_FINAL_DIR = os.path.join(DATA_DIR, "circuitnet_raw", "circuitNetv3", "dataset_augment", "Final")
OUTPUT_DIR = os.path.join(DATA_DIR, "processed")

def categorize_cell(cell_name):
    name = cell_name.upper()
    if name.startswith("DFF") or "LATCH" in name or name.startswith("SDFF"):
        return "dff"
    elif name.startswith("INV"):
        return "inv"
    elif name.startswith("BUF"):
        return "buf"
    elif name.startswith("NAND"):
        return "nand"
    elif name.startswith("AND"):
        return "and"
    elif name.startswith("NOR"):
        return "nor"
    elif name.startswith("OR"):
        return "or"
    elif name.startswith("XOR") or name.startswith("XNOR"):
        return "xor"
    elif name.startswith("MUX"):
        return "mux"
    elif name.startswith("AOI") or name.startswith("OAI"):
        return "aoi_oai"
    elif name.startswith("FA") or name.startswith("HA") or "ADD" in name:
        return "adder"
    else:
        return "other"

def parse_drive_strength(cell_name):
    m = re.search(r'X(\d+)', cell_name)
    if m:
        return int(m.group(1))
    return 1

def parse_design_folder(folder_path, is_augmented=False):
    power_file = os.path.join(folder_path, "power_summary.txt")
    feature_file = os.path.join(folder_path, "feature.json")
    
    if not (os.path.exists(power_file) and os.path.exists(feature_file)):
        return None
    
    # 1. Parse Total Power label
    try:
        with open(power_file, 'r') as f:
            content = f.read()
            m = re.search(r'Total Power:\s+([0-9.eE+-]+)', content)
            if not m:
                return None
            total_power = float(m.group(1))
    except Exception:
        return None
    
    # 2. Parse feature.json
    try:
        with open(feature_file, 'r') as f:
            cells_data = json.load(f)
    except Exception:
        return None
    
    num_cells = len(cells_data)
    if num_cells == 0:
        return None

    category_counts = {
        "dff": 0, "inv": 0, "buf": 0, "nand": 0, "and": 0,
        "nor": 0, "or": 0, "xor": 0, "mux": 0, "aoi_oai": 0,
        "adder": 0, "other": 0
    }
    
    drives = []
    fanouts = []
    
    for inst, data in cells_data.items():
        cell_name = data.get("cellName", "")
        cat = categorize_cell(cell_name)
        category_counts[cat] += 1
        
        drive = parse_drive_strength(cell_name)
        drives.append(drive)
        
        try:
            fanout = float(data.get("fanoutNum", 1))
            fanouts.append(fanout)
        except Exception:
            pass

    design_id = os.path.basename(folder_path)
    
    row = {
        "design_id": design_id,
        "is_augmented": int(is_augmented),
        "total_cells": num_cells,
        "total_power_mW": total_power,
        
        # Category proportions and absolute counts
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
        
        # Drive strength statistics
        "mean_drive_strength": float(np.mean(drives)) if drives else 1.0,
        "max_drive_strength": float(np.max(drives)) if drives else 1.0,
        
        # Fanout statistics
        "mean_fanout": float(np.mean(fanouts)) if fanouts else 1.0,
        "max_fanout": float(np.max(fanouts)) if fanouts else 1.0,
        "sum_fanout": float(np.sum(fanouts)) if fanouts else num_cells,
    }
    
    return row

def process_all_designs(max_samples=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    records = []
    
    # 1. Base designs
    base_folders = [os.path.join(BASE_FINAL_DIR, d) for d in os.listdir(BASE_FINAL_DIR) if os.path.isdir(os.path.join(BASE_FINAL_DIR, d))]
    print(f"Found {len(base_folders)} base designs in {BASE_FINAL_DIR}")
    
    for f in tqdm(base_folders, desc="Processing Base Designs"):
        r = parse_design_folder(f, is_augmented=False)
        if r:
            records.append(r)
            
    # 2. Augmented designs (if available)
    if os.path.exists(AUG_FINAL_DIR):
        aug_folders = [os.path.join(AUG_FINAL_DIR, d) for d in os.listdir(AUG_FINAL_DIR) if os.path.isdir(os.path.join(AUG_FINAL_DIR, d))]
        print(f"Found {len(aug_folders)} augmented designs in {AUG_FINAL_DIR}")
        # Optionally sample if too large, or take up to 2000 for fast balanced training
        sample_limit = min(3000, len(aug_folders))
        for f in tqdm(aug_folders[:sample_limit], desc="Processing Augmented Designs"):
            r = parse_design_folder(f, is_augmented=True)
            if r:
                records.append(r)
                
    df = pd.DataFrame(records)
    print(f"\nTotal valid processed designs: {len(df)}")
    
    # Summary of target power
    print("\n--- Ground Truth Total Power (mW) Summary ---")
    print(df["total_power_mW"].describe())
    
    # Correlation with total_cells
    corr = df["total_cells"].corr(df["total_power_mW"])
    print(f"\nPearson correlation between total_cells and total_power_mW: {corr:.4f}")
    
    # Save CSV
    out_csv = os.path.join(OUTPUT_DIR, "circuitnet_tabular_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved processed tabular features to: {out_csv}")
    
    # Train / Val / Test split (80 / 10 / 10)
    # Shuffle
    df_shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n = len(df_shuffled)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    
    train_df = df_shuffled.iloc[:n_train]
    val_df = df_shuffled.iloc[n_train:n_train+n_val]
    test_df = df_shuffled.iloc[n_train+n_val:]
    
    train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
    print(f"Saved splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

if __name__ == "__main__":
    process_all_designs()
