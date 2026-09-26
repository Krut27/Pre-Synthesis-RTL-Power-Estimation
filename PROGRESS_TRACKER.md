# 📊 Project Progress & Milestone Tracker
## Pre-Synthesis RTL Power Estimation via Graph Neural Networks & Switching Traces
**Course:** Machine Learning for Electronics (MLEE) | **Status:** 🟢 Active — Increment 1 Completed

---

## 🚀 High-Level Milestone Overview

| Milestone | Target Deliverable | Status | Target Date | Completion Date |
| :--- | :--- | :---: | :---: | :---: |
| **Phase 0: Planning & Literature Survey** | Research-grounded architecture & plan | ✅ DONE | Wk 1 | 2026-09-26 |
| **Increment 1: Baseline Tabular Surrogate** | CircuitNet 3.0 ingestion + XGBoost baseline | ✅ DONE | Wk 2 | 2026-09-26 |
| **Phase 2: EDA & Simulation Toolchain** | Yosys + Verilator + OpenSTA setup on Nangate45 | 🟡 IN PROGRESS | Wk 2 | — |
| **Increment 2: Topology-Aware Graph Surrogate** | Yosys DFG parser + PyG GATv2 static model | ⚪ UPCOMING | Wk 3 | — |
| **Phase 4: Custom Workload Activity Extraction** | Verilator testbenches & VCD/SAIF toggle parser | ⚪ UPCOMING | Wk 4 | — |
| **Increment 3: Full Dynamic Framework (AAGPP)** | Multi-task GATv2 + dynamic traces + rank loss | ⚪ UPCOMING | Wk 5 | — |
| **Phase 6: Evaluation & Final Paper/Slides** | LODO validation, Pareto curves, course report | ⚪ UPCOMING | Wk 6 | — |

---

## 🏆 Model Leaderboard (Test Set Evaluation)

Evaluated on **501 unseen test designs** from CircuitNet 3.0 (45nm planar CMOS):

| Rank | Model Name | Stage | Input Representation | MAPE (%) | MAE (mW) | RMSE (mW) | Spearman Rank $\rho$ | Pearson $r$ | Inference Latency |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **XGBoost Regressor** | **Inc 1** | Tabular Macro Features (20 cols) | **14.08%** | **1.74 mW** | **6.83 mW** | **0.9808** | **0.9571** | $0.01\,\text{ms}$ |
| 🥈 | **Random Forest** | **Inc 1** | Tabular Macro Features (20 cols) | **13.88%** | **1.85 mW** | **7.33 mW** | **0.9794** | **0.9498** | $0.03\,\text{ms}$ |
| 🥉 | **Ridge Regression** | **Inc 1** | Tabular Macro Features (L2 reg) | 48.10% | 3.95 mW | 10.17 mW | 0.9261 | 0.9003 | $< 0.01\,\text{ms}$ |
| 4 | **Analytical Heuristic** | **Inc 1** | Linear Capacitance Scaling ($k \cdot N$) | 37.30% | 4.58 mW | 11.81 mW | 0.8914 | 0.8655 | $< 0.001\,\text{ms}$ |
| ⏳ | *Static GATv2* | *Inc 2* | *Yosys Unmapped DFG (Vectorless)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *~5 ms* |
| ⏳ | *AAGPP (Proposed)* | *Inc 3* | *DFG + Verilator Switching Vectors* | *Target $\le 15\%$* | *TBD* | *TBD* | *Target $\ge 0.90$* | *TBD* | *~10 ms* |

*Detailed run logs available in [`experiments.csv`](file:///c:/Users/Kruti/Desktop/MLEE%20PROJ/experiments.csv).*

---

## 📦 Datasets & Dataflow Inventory

| Dataset | Source / Link | Local Path | Instances | Status |
| :--- | :--- | :--- | :---: | :---: |
| **CircuitNet 3.0** | [Hugging Face: SKLP-EDA-LAB/CircuitNet3.0](https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0) | `data/circuitnet_raw/` | 10,305 total (5,004 processed) | ✅ Downloaded & Preprocessed |
| **Train Split** | 80% stratified random partition | `data/processed/train.csv` | 4,003 | ✅ Ready for training |
| **Val Split** | 10% stratified random partition | `data/processed/val.csv` | 500 | ✅ Ready for validation |
| **Test Split** | 10% held-out test partition | `data/processed/test.csv` | 501 | ✅ Ready for benchmark |
| **DeepCircuitX** | [arXiv:2502.18297](https://arxiv.org/abs/2502.18297) / LCM-Team | `data/deepcircuitx_raw/` | — | ⚪ Queued for structural pretraining |
| **Custom Workloads** | OpenCores + lowRISC/Ibex + PicoRV32 | `data/custom/` | Target: ~165 | ⚪ Setting up Verilator testbenches |

---

## 👥 Team Work Breakdown & Status

### 👤 Person 1: Dataset & Graph Ingestion Lead
- [x] Script download and decompression pipeline for CircuitNet 3.0 (`scripts/download_circuitnet.py`).
- [x] Implement tabular feature extractor and power label parser (`scripts/preprocess_circuitnet.py`).
- [x] Generate clean 80/10/10 train/val/test splits.
- [ ] Build Yosys JSON $\to$ PyTorch Geometric graph parser (`scripts/yosys_to_pyg.py`).
- [ ] Annotate PyG graph nodes with Verilator switching rate vectors ($\alpha_i, P_{1,i}$).

### 👤 Person 2: EDA Toolchain & Simulation Lead
- [ ] Install and verify local Yosys logic synthesis/elaboration tool.
- [ ] Install and verify Verilator C++ simulation compiler.
- [ ] Install and configure OpenROAD / OpenSTA with Nangate45 cell library.
- [ ] Build automated synthesis and power analysis script (`synth_and_report_power.tcl`).
- [ ] Curate 10 target benchmark RTL modules (RISC-V ALU, Wallace Multipliers, AES-128, etc.).
- [ ] Write Verilator testbench stimulus harness and streaming VCD/SAIF activity extractor.

### 👤 Person 3: ML Architect & Evaluation Lead
- [x] Implement Analytical Physics capacitance heuristic baseline.
- [x] Implement and tune Ridge, Random Forest, and XGBoost regressors on tabular features.
- [x] Build automated experiment logging system (`src/train_baseline.py` $\to$ `experiments.csv`).
- [ ] Implement GCN and initial static GATv2 architectures in PyTorch Geometric (Increment 2).
- [ ] Implement multi-task regression head ($P_{\text{switch}}, P_{\text{internal}}, P_{\text{leak}}$) and pairwise ranking loss (Increment 3).
- [ ] Generate final Pareto trade-off curves (Speedup vs. MAPE) and LODO cross-validation plots.

---

## ⚠️ Risk & Blocker Register

| # | Risk Description | Severity | Mitigation Strategy | Status |
| :-: | :--- | :---: | :--- | :---: |
| **R1** | CircuitNet power values assume vectorless activity | Medium | Use CircuitNet for Increment 1 & 2; use custom Verilator flow for Increment 3 dynamic ablation. | 🟢 Resolved in Plan |
| **R2** | VCD activity traces can become very large | High | Use SAIF format or streaming window parser (`pyvcd`) to compute toggles on the fly. | 🟢 Mitigated |
| **R3** | OpenROAD / OpenSTA setup complexity on Windows | Medium | Run via native Windows binaries, MSYS2/WSL2, or lightweight Docker container. | 🟡 In Review |
| **R4** | GNN overfitting on small custom dataset | High | Supplement with CircuitNet graph pretraining + strong dropout/L2 regularization. | 🟢 Mitigated |

---

## 📅 Chronological Activity Log

* **2026-09-26 14:14:** Successfully trained Increment 1 Baselines. XGBoost achieves **14.08% MAPE** and **$\rho = 0.9808$** rank correlation across 501 test designs.
* **2026-09-26 14:10:** Finished feature extraction on 5,004 CircuitNet 3.0 designs. Generated `train.csv`, `val.csv`, and `test.csv`.
* **2026-09-26 14:08:** Finished download & extraction of `circuitNetv3.zip` (10,305 total designs).
* **2026-09-26 13:52:** Formulated 3-stage incremental upgrade progression in project plan.
* **2026-09-26 13:45:** Completed comprehensive literature survey (PRIMAL, GRANNITE, VIRTUAL, DR-GNN, StructRTL) and saved deep plan to [`project_plan.md`](file:///c:/Users/Kruti/Desktop/MLEE%20PROJ/project_plan.md).
