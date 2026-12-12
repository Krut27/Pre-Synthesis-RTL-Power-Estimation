"""Precompute dynamic switching activity vectors (alpha, P1) for all circuit graphs."""
import os
import sys
import time
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dynamic_propagation import compute_dynamic_activity

SRC_DIR = os.path.join(ROOT, "data", "processed", "graphs")
DST_DIR = os.path.join(ROOT, "data", "processed", "dynamic_graphs")

def annotate_split(split):
    src_split = os.path.join(SRC_DIR, split)
    dst_split = os.path.join(DST_DIR, split)
    os.makedirs(dst_split, exist_ok=True)
    
    files = [f for f in os.listdir(src_split) if f.endswith(".pt")]
    print(f"Annotating {len(files)} graphs for {split}...")
    t0 = time.time()
    
    for f in files:
        src_path = os.path.join(src_split, f)
        dst_path = os.path.join(dst_split, f)
        g = torch.load(src_path, weights_only=False)
        
        # Compute dynamic activity
        alpha, p1, dyn_proxy = compute_dynamic_activity(g)
        
        # Inject into node tensor
        if g.num_nodes > 0:
            g.x[:, 18] = alpha
            g.x[:, 19] = p1
            
            # Inject driving toggle into edge attributes
            row, _ = g.edge_index
            if g.edge_attr.shape[0] > 0 and len(row) > 0:
                g.edge_attr[:, 2] = alpha[row]
                
        g.dyn_power_proxy = dyn_proxy
        torch.save(g, dst_path)
        
    t1 = time.time()
    print(f"Completed {split} in {t1 - t0:.2f}s ({((t1 - t0)/len(files))*1e3:.2f} ms/graph)")

def main():
    for split in ["val", "test", "train"]:
        annotate_split(split)
    print("All dynamic graphs created successfully in data/processed/dynamic_graphs/!")

if __name__ == "__main__":
    main()

