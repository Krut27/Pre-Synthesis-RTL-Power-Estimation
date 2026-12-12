import os
import shutil
import zipfile

pkg_dir = "sprint2_package"
os.makedirs(f"{pkg_dir}/figures", exist_ok=True)
os.makedirs(f"{pkg_dir}/src", exist_ok=True)
os.makedirs(f"{pkg_dir}/scripts", exist_ok=True)
os.makedirs(f"{pkg_dir}/data", exist_ok=True)

# 1. Main Sprint 2 Report & Dataset Master Guide
shutil.copy2("SPRINT_2_REPORT.md", f"{pkg_dir}/SPRINT_2_REPORT.md")
if os.path.exists("DATASET_GUIDE.md"):
    shutil.copy2("DATASET_GUIDE.md", f"{pkg_dir}/DATASET_GUIDE.md")

# 2. Figures
figures = [
    "figure1_sprint2_model_benchmark.png",
    "figure2_gbdt_vs_gnn_scatter.png",
    "figure3_floorplan_mutant_gap.png",
    "figure4_module3_leaf_floor_clamping.png"
]
for fig in figures:
    src_fig = f"figures/sprint2/{fig}"
    if os.path.exists(src_fig):
        shutil.copy2(src_fig, f"{pkg_dir}/figures/{fig}")

# 3. Source Code (Increment 1 & Increment 2)
src_files = [
    "train_baseline.py",
    "model_baselines.py",
    "train_gnn.py",
    "model_gatv2.py",
    "graph_dataset.py"
]
for sf in src_files:
    src_path = f"src/{sf}"
    if os.path.exists(src_path):
        shutil.copy2(src_path, f"{pkg_dir}/src/{sf}")

# 4. Scripts
script_files = [
    "yosys_to_pyg.py",
    "generate_sprint2_figures.py"
]
for sc in script_files:
    sc_path = f"scripts/{sc}"
    if os.path.exists(sc_path):
        shutil.copy2(sc_path, f"{pkg_dir}/scripts/{sc}")

# 5. Data (Tabular baseline results and CircuitNet splits)
data_files = [
    ("data/processed/increment1_baseline_results.csv", f"{pkg_dir}/data/increment1_baseline_results.csv"),
    ("data/processed/test.csv", f"{pkg_dir}/data/test.csv"),
    ("data/processed/val.csv", f"{pkg_dir}/data/val.csv")
]
for src_d, dst_d in data_files:
    if os.path.exists(src_d):
        shutil.copy2(src_d, dst_d)

# 6. Teammate Guide README
readme_content = """# Sprint 2 Teammate Guide: From Tabular Baselines to Static GNNs

Welcome! This folder contains everything you need to understand, present, and build upon for **Sprint 2** of our EEE G513 Machine Learning for EE project (*Pre-Synthesis RTL Power Estimation in 45nm Nangate45 CMOS*).

---

## 1. Where to Start
1. **Read `SPRINT_2_REPORT.md` first:** This is our master milestone report. It explains:
   - Why Sprint 1 was pure architecture & roadmap blueprint (zero code / no training).
   - How Sprint 2 executed the roadmap with Increment 1 (Tabular baselines) and Increment 2 (Static GNNs).
   - The results, why GNNs underperformed (34%-36% MAPE), and why we need Sprint 3's ensemble model.
2. **Review the Figures in `figures/`:**
   - `figure1_sprint2_model_benchmark.png`: Bar chart of all tested models vs. the 15% target line.
   - `figure2_gbdt_vs_gnn_scatter.png`: Scatter plot comparing GBDT's tight fit vs. GNN's wider dispersion.
   - `figure3_floorplan_mutant_gap.png`: Visual explanation of why GNNs hit a ceiling on layout mutants.
   - `figure4_module3_leaf_floor_clamping.png`: Why tabular trees fail on tiny sub-milliwatt circuits.

---

## 2. Directory Structure

```
sprint2_package/
├── SPRINT_2_REPORT.md          # Complete Sprint 2 report with tables, pointers, and analysis
├── README.md                   # This quick-start guide for teammates
├── figures/                    # High-res (300 DPI) publication-ready plots for slides
│   ├── figure1_sprint2_model_benchmark.png
│   ├── figure2_gbdt_vs_gnn_scatter.png
│   ├── figure3_floorplan_mutant_gap.png
│   └── figure4_module3_leaf_floor_clamping.png
├── src/                        # Clean source code for Sprint 2 models
│   ├── train_baseline.py       # Increment 1: Trains Ridge, Random Forest, GBDT, and MLP
│   ├── model_baselines.py      # Model class definitions (Tabular & GraphSAGE)
│   ├── train_gnn.py            # Increment 2: Static GNN training on netlist DFGs
│   ├── model_gatv2.py          # 4-head Brody Graph Attention Network architecture
│   └── graph_dataset.py        # PyTorch Geometric loader for netlist graphs
├── scripts/                    # Utility scripts
│   ├── yosys_to_pyg.py         # Converts unmapped Yosys netlists to PyG Data Flow Graphs
│   └── generate_sprint2_figures.py # Re-generates all 4 figures from scratch
└── data/                       # Experimental data splits
    ├── increment1_baseline_results.csv # Exact numbers for Ridge, RF, and XGBoost
    ├── test.csv                # CircuitNet 3.0 test partition (501 designs)
    └── val.csv                 # CircuitNet 3.0 validation partition (500 designs)
```

---

## 3. How to Run the Code

### Tabular Baselines (Increment 1)
```bash
python src/train_baseline.py
```
This trains Ridge, Random Forest, and GBDT on `data/test.csv` and outputs test MAPE and correlations.

### Static Graph Neural Network (Increment 2)
```bash
python src/train_gnn.py --model graphsage --epochs 50
```

### Re-generate Figures for Slides
```bash
python scripts/generate_sprint2_figures.py
```

---

## 4. Key Talking Points for Presentations
* **Sprint 1 was purely architectural:** We built the roadmap, defined the 80/20 leverage paradox, and formulated the physics theory. No code or models were run in Sprint 1.
* **Sprint 2 is the experimental execution:**
  - *Increment 1 (Tabular GBDT):* Fast (0.01 ms), achieved 14.08% MAPE on standard circuits, but has "bag-of-gates" blindness (cannot see circuit wiring or depth) and fails on tiny circuits.
  - *Increment 2 (Static GNN):* Sees circuit wiring, but achieved only 34.46% MAPE because it has no (x, y) coordinates and is blind to physical floorplan aspect ratios (which vary power by 2.76x).
* **The Pitch for Sprint 3:** Neither model works alone. Sprint 3 will combine them into an ensemble / dual-stream architecture with Rent's wirelength rule and power-density normalization.
"""

with open(f"{pkg_dir}/README.md", "w", encoding="utf-8") as f:
    f.write(readme_content)

# 7. Create ZIP Archive
zip_name = "Sprint_2_Teammate_Package.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(pkg_dir):
        for file in files:
            full_path = os.path.join(root, file)
            arcname = os.path.relpath(full_path, pkg_dir)
            zf.write(full_path, arcname)

size_mb = os.path.getsize(zip_name) / (1024 * 1024)
print(f"Created {zip_name} successfully ({size_mb:.2f} MB)!")

