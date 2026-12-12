"""T8.2: Verify alignment between is_mutant_proxy in PyG .pt graphs and is_augmented in test.csv."""
import os
import sys
import torch
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
test_csv_path = os.path.join(ROOT, "data", "processed", "test.csv")
graph_dir = os.path.join(ROOT, "data", "processed", "dynamic_graphs", "test")

print("Checking mutant alignment between test.csv and dynamic_graphs/test/*.pt ...")
test_df = pd.read_csv(test_csv_path)
csv_mutants = dict(zip(test_df["design_id"], test_df["is_augmented"]))

pt_files = [f for f in os.listdir(graph_dir) if f.endswith(".pt")]
print(f"Total test.csv rows: {len(test_df)}")
print(f"Total test .pt files: {len(pt_files)}")

mismatches = []
graph_clean = 0
graph_mutant = 0

for f in pt_files:
    did = f[:-3]
    pt_path = os.path.join(graph_dir, f)
    data = torch.load(pt_path, weights_only=False)
    
    # Check is_mutant_proxy
    is_mut_pt = getattr(data, "is_mutant_proxy", None)
    if is_mut_pt is not None:
        if isinstance(is_mut_pt, torch.Tensor):
            is_mut_pt = int(is_mut_pt.item())
        else:
            is_mut_pt = int(is_mut_pt)
    else:
        is_mut_pt = 1 if ".e" in did else 0

    if is_mut_pt == 1:
        graph_mutant += 1
    else:
        graph_clean += 1

    if did in csv_mutants:
        csv_val = int(csv_mutants[did])
        if csv_val != is_mut_pt:
            mismatches.append((did, csv_val, is_mut_pt))
    else:
        print(f"WARNING: {did} found in graphs but not in test.csv!")

print(f"Graph counts: Clean={graph_clean}, Mutant={graph_mutant}")
csv_clean = int((test_df['is_augmented'] == 0).sum())
csv_mut = int((test_df['is_augmented'] == 1).sum())
print(f"CSV counts:   Clean={csv_clean}, Mutant={csv_mut}")

if mismatches:
    print(f"FAIL: Found {len(mismatches)} mismatches between test.csv and graphs:")
    for m in mismatches[:10]:
        print(f"  design_id: {m[0]} | CSV is_augmented={m[1]} | Graph is_mutant_proxy={m[2]}")
else:
    print("SUCCESS: 100% perfect alignment! Zero mismatches.")

