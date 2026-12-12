"""Build a standalone reproducibility zip specifically for the Pre- vs Post-Synthesis Ablation Study."""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP_NAME = "Pre_vs_Post_Synthesis_Ablation_Study.zip"
ZIP_PATH = os.path.join(ROOT, ZIP_NAME)

if os.path.exists(ZIP_PATH):
    os.remove(ZIP_PATH)

include_files = [
    "reports/PRE_VS_POST_SYNTHESIS_ABLATION_STUDY.md",
    "reports/FINAL_COMPREHENSIVE_PROJECT_REPORT.md",
    "reports/PROJECT_CAVEMAN_AUDIT.md",
    "README.md",
    "QUICKSTART.md",
    "requirements.txt",
    "PROGRESS_TRACKER.md",
    "IEEE_CONFERENCE_PAPER.tex",
    "scripts/test_pure_presynth_features.py",
    "scripts/benchmark_outlier_methods_comparison.py",
    "data/custom/presynth_vs_postsynth_ablation_results.json"
]

total_files = 0
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zipf:
    # 1. Key specific files
    for f in include_files:
        full_p = os.path.join(ROOT, f)
        if os.path.exists(full_p):
            zipf.write(full_p, arcname=f)
            total_files += 1
            print(f"  + Added: {f}")

    # 2. Add src/
    src_dir = os.path.join(ROOT, "src")
    for root, dirs, files in os.walk(src_dir):
        if "__pycache__" in root: continue
        for file in files:
            if file.endswith(".py"):
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, ROOT)
                zipf.write(full_p, arcname=rel_p)
                total_files += 1

    # 3. Add data/processed/*.csv (tabular train, test, val)
    proc_dir = os.path.join(ROOT, "data", "processed")
    for file in os.listdir(proc_dir):
        if file.endswith(".csv"):
            full_p = os.path.join(proc_dir, file)
            rel_p = os.path.relpath(full_p, ROOT)
            zipf.write(full_p, arcname=rel_p)
            total_files += 1

    # 4. Add data/custom/ (*.csv and *.json)
    cust_dir = os.path.join(ROOT, "data", "custom")
    if os.path.isdir(cust_dir):
        for file in os.listdir(cust_dir):
            if file.endswith(".csv") or file.endswith(".json"):
                full_p = os.path.join(cust_dir, file)
                rel_p = os.path.relpath(full_p, ROOT)
                zipf.write(full_p, arcname=rel_p)
                total_files += 1

size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
print(f"\nSuccessfully built {ZIP_NAME}:")
print(f"  Total files packed: {total_files}")
print(f"  Package size:       {size_mb:.2f} MB")
print(f"  Path:               {ZIP_PATH}")
