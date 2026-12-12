"""Package documentation, source code, tabular datasets, and scripts for 100% reproducible team handoff."""
import os
import shutil
import zipfile
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRAIN_DIR = r"C:\Users\Kruti\.gemini\antigravity\brain\9e45393c-d770-4f01-8bb3-31cc26d50b15"
ZIP_NAME = "MLEE_Reproducibility_Package.zip"
ZIP_PATH = os.path.join(ROOT, ZIP_NAME)

# 1. Ensure reports/ folder exists and copy brain artifacts into workspace
reports_dir = os.path.join(ROOT, "reports")
os.makedirs(reports_dir, exist_ok=True)

brain_artifacts = [
    "FINAL_COMPREHENSIVE_PROJECT_REPORT.md",
    "COMPREHENSIVE_OUTLIER_IMPROVEMENTS_AND_EXPLORATION_REPORT.md",
    "PROJECT_CAVEMAN_AUDIT.md",
    "PRIOR_ART_BENCHMARK_COMPARISON.md",
    "PRIOR_ART_REPRODUCTION_METHODOLOGY_AND_FAIRNESS_AUDIT.md"
]

for art in brain_artifacts:
    src_f = os.path.join(BRAIN_DIR, art)
    if os.path.exists(src_f):
        shutil.copy2(src_f, os.path.join(reports_dir, art))
        print(f"Copied artifact to reports/: {art}")

# 2. Create QUICKSTART.md
quickstart_content = """# MLEE Pre-Synthesis Power Estimation: Team Reproducibility Guide

## 1. Environment Setup
```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

## 2. Fast Verification Commands

### A. Run Data Integrity & Schema Audit
```powershell
python scripts/audit_data_integrity.py
```

### B. Run Dynamic Switching Activity Unit Test
```powershell
python scripts/test_outlier_dynamic_activity.py
```

### C. Reproduce SOTA Meta-Learner (EXP-023: 13.82% Grand MAPE)
```powershell
python scripts/explore_adaptive_meta_learner.py
```

### D. Reproduce Outlier-Resilient Stacking (EXP-025: 13.90% Pathological MAPE)
```powershell
python scripts/explore_stacking_meta_learner.py
```

### E. Run Full 3,044-Circuit Benchmark Across All 7 Suites
```powershell
python scripts/benchmark_outlier_methods_comparison.py
```

### F. Verify Conformal Prediction Uncertainty Bounds (90% CI)
```powershell
python scripts/explore_conformal_uncertainty_bands.py
```

## 3. Documentation Index
- `reports/FINAL_COMPREHENSIVE_PROJECT_REPORT.md`: Master project report with all architectures, prior art comparisons, and benchmark tables.
- `reports/PROJECT_CAVEMAN_AUDIT.md`: Complete audit findings, bug resolutions, and verification logs.
- `PROGRESS_TRACKER.md`: Global model leaderboard and sprint milestone status.
- `TECHNICAL_SPECIFICATIONS.md`: Mathematical formulation, Nangate45 cell library specs, and loss functions.
- `IEEE_CONFERENCE_PAPER.tex`: Full IEEE conference paper source.
"""

with open(os.path.join(ROOT, "QUICKSTART.md"), "w", encoding="utf-8") as f:
    f.write(quickstart_content)
print("Created QUICKSTART.md")

# 3. Build Zip File
if os.path.exists(ZIP_PATH):
    os.remove(ZIP_PATH)

include_root_files = [
    "README.md",
    "QUICKSTART.md",
    "PROGRESS_TRACKER.md",
    "SPRINT_2_REPORT.md",
    "SPRINT_2_PLAN.md",
    "COMPLETE_SPRINT_1_AND_2_TECHNICAL_REPORT.md",
    "ALL_MODELS_COMPARATIVE_STUDY.md",
    "TEAM_SETUP_GUIDE.md",
    "TECHNICAL_SPECIFICATIONS.md",
    "DATASET_GUIDE.md",
    "HANDOFF.md",
    "IEEE_CONFERENCE_PAPER.md",
    "IEEE_CONFERENCE_PAPER.tex",
    "experiments.csv",
    "requirements.txt",
    ".gitignore"
]

total_files_added = 0
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zipf:
    # A. Root files
    for fname in include_root_files:
        fpath = os.path.join(ROOT, fname)
        if os.path.exists(fpath):
            zipf.write(fpath, arcname=fname)
            total_files_added += 1

    # B. reports/
    for root, dirs, files in os.walk(reports_dir):
        for f in files:
            full_p = os.path.join(root, f)
            rel_p = os.path.relpath(full_p, ROOT)
            zipf.write(full_p, arcname=rel_p)
            total_files_added += 1

    # C. src/
    src_dir = os.path.join(ROOT, "src")
    for root, dirs, files in os.walk(src_dir):
        if "__pycache__" in root:
            continue
        for f in files:
            if f.endswith(".py"):
                full_p = os.path.join(root, f)
                rel_p = os.path.relpath(full_p, ROOT)
                zipf.write(full_p, arcname=rel_p)
                total_files_added += 1

    # D. scripts/
    scripts_dir = os.path.join(ROOT, "scripts")
    for root, dirs, files in os.walk(scripts_dir):
        if "__pycache__" in root:
            continue
        for f in files:
            if f.endswith(".py") or f.endswith(".sh") or f.endswith(".tcl"):
                full_p = os.path.join(root, f)
                rel_p = os.path.relpath(full_p, ROOT)
                zipf.write(full_p, arcname=rel_p)
                total_files_added += 1

    # E. data/processed/*.csv
    proc_dir = os.path.join(ROOT, "data", "processed")
    for f in os.listdir(proc_dir):
        if f.endswith(".csv"):
            full_p = os.path.join(proc_dir, f)
            rel_p = os.path.relpath(full_p, ROOT)
            zipf.write(full_p, arcname=rel_p)
            total_files_added += 1

    # F. data/custom/ (*.csv and *.json)
    cust_dir = os.path.join(ROOT, "data", "custom")
    if os.path.isdir(cust_dir):
        for f in os.listdir(cust_dir):
            if f.endswith(".csv") or f.endswith(".json"):
                full_p = os.path.join(cust_dir, f)
                rel_p = os.path.relpath(full_p, ROOT)
                zipf.write(full_p, arcname=rel_p)
                total_files_added += 1

zip_size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
print(f"\nSuccessfully built {ZIP_NAME}:")
print(f"  Total files packed: {total_files_added}")
print(f"  Package size:       {zip_size_mb:.2f} MB")
print(f"  Destination:        {ZIP_PATH}")
