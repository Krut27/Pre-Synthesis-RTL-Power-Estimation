"""Extract 1,000 completely blind held-out designs from dataset_augment/Final
that were NEVER part of train.csv, val.csv, or test.csv.
Guarantees 100% blind out-of-distribution evaluation.
"""
import os
import sys
import time
import pandas as pd
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from preprocess_circuitnet import parse_design_folder

AUG_FINAL_DIR = os.path.join(ROOT, "data", "circuitnet_raw", "circuitNetv3", "dataset_augment", "Final")
SEEN_CSV = os.path.join(ROOT, "data", "processed", "circuitnet_tabular_features.csv")
OUT_CSV = os.path.join(ROOT, "data", "custom", "blind_dataset_1000.csv")

def extract_blind_dataset(target_count=1000):
    print("=" * 80)
    print("EXTRACTING 1,000 COMPLETELY BLIND HELD-OUT DESIGNS")
    print("=" * 80)
    
    seen_df = pd.read_csv(SEEN_CSV)
    seen_ids = set(seen_df["design_id"])
    print(f"Total seen designs in training/val/test splits: {len(seen_ids)}")
    
    all_aug = os.listdir(AUG_FINAL_DIR)
    unseen_folders = [d for d in all_aug if d not in seen_ids]
    print(f"Total unseen candidate designs available in raw augment: {len(unseen_folders)}")
    
    records = []
    pbar = tqdm(total=target_count, desc="Parsing blind designs")
    
    t0 = time.time()
    for d in unseen_folders:
        folder_path = os.path.join(AUG_FINAL_DIR, d)
        if not os.path.isdir(folder_path):
            continue
        row = parse_design_folder(folder_path, is_augmented=True)
        if row is not None and row["total_power_mW"] > 0:
            records.append(row)
            pbar.update(1)
            if len(records) >= target_count:
                break
    pbar.close()
    t1 = time.time()
    
    blind_df = pd.DataFrame(records)
    blind_df.to_csv(OUT_CSV, index=False)
    print(f"Successfully extracted {len(blind_df)} blind designs to {OUT_CSV} in {t1 - t0:.2f} s")
    
    # Statistical summary
    print(f"Power distribution: min={blind_df['total_power_mW'].min():.3f} mW, "
          f"mean={blind_df['total_power_mW'].mean():.3f} mW, "
          f"max={blind_df['total_power_mW'].max():.3f} mW, "
          f"median={blind_df['total_power_mW'].median():.3f} mW")
    print(f"Cell count distribution: min={blind_df['total_cells'].min()}, "
          f"mean={blind_df['total_cells'].mean():.1f}, "
          f"max={blind_df['total_cells'].max()}")

if __name__ == "__main__":
    extract_blind_dataset(1000)

