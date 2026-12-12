"""T8.3: Verify split integrity and check base design distribution across splits."""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

train_path = os.path.join(ROOT, "data", "processed", "train.csv")
val_path = os.path.join(ROOT, "data", "processed", "val.csv")
test_path = os.path.join(ROOT, "data", "processed", "test.csv")

train_df = pd.read_csv(train_path)
val_df = pd.read_csv(val_path)
test_df = pd.read_csv(test_path)

train_ids = set(train_df["design_id"])
val_ids = set(val_df["design_id"])
test_ids = set(test_df["design_id"])

print(f"Total IDs: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")

# Check exact ID intersection
tv_overlap = train_ids.intersection(val_ids)
tt_overlap = train_ids.intersection(test_ids)
vt_overlap = val_ids.intersection(test_ids)

print(f"Train-Val exact ID overlap: {len(tv_overlap)}")
print(f"Train-Test exact ID overlap: {len(tt_overlap)}")
print(f"Val-Test exact ID overlap: {len(vt_overlap)}")

# Check base RTL families (strip .eN suffix if present)
def get_base_family(did):
    if ".e" in did:
        return did.split(".e")[0]
    return did

train_families = set(train_df["design_id"].apply(get_base_family))
val_families = set(val_df["design_id"].apply(get_base_family))
test_families = set(test_df["design_id"].apply(get_base_family))

print("\n--- BASE RTL FAMILY ANALYSIS ---")
print(f"Unique base families: Train={len(train_families)}, Val={len(val_families)}, Test={len(test_families)}")
print(f"Train-Val family overlap: {len(train_families.intersection(val_families))}")
print(f"Train-Test family overlap: {len(train_families.intersection(test_families))}")
print(f"Val-Test family overlap: {len(val_families.intersection(test_families))}")

# Check clean vs mutant count in each split
print("\n--- CLEAN vs MUTANT SPLIT BREAKDOWN ---")
for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    clean = (df["is_augmented"] == 0).sum()
    mutant = (df["is_augmented"] == 1).sum()
    print(f"{name:5s}: Clean = {clean:4d} ({clean/len(df)*100:5.1f}%) | Mutant = {mutant:4d} ({mutant/len(df)*100:5.1f}%) | Total = {len(df)}")

