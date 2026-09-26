# ⚡ Pre-Synthesis RTL Power Estimation via Graph Neural Networks & Switching Traces

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/Status-Increment%201%20Completed-brightgreen.svg)](PROGRESS_TRACKER.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-CircuitNet%203.0-orange.svg)](https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0)

> **Course Project:** Machine Learning for Electronics (MLEE)  
> **Core Question:** *Can a model predict a digital design's power consumption directly from unmapped RTL structure and simulated switching activity, accurately enough to reject suboptimal microarchitectures early, without paying the cost of full gate-level synthesis and power analysis?*

---

## 📌 Project Overview

Traditional electronic design automation (EDA) power estimation requires running logic synthesis, place-and-route (P&R), and gate-level power simulation. On a modern System-on-Chip (SoC) or processor core, this process takes **1 to 5+ hours per design variant**, creating a severe bottleneck for early-stage Power-Performance-Area (PPA) exploration.

This project builds an **early PPA power estimation surrogate** that trades a modest accuracy tolerance for an order-of-magnitude reduction in analysis turnaround time:
* **Target Speedup:** $\ge 30\times\text{–}45\times$ faster than full gate-level synthesis + OpenSTA power reporting.
* **Target Accuracy:** $\text{MAPE} \le 15\%$ on dynamic workloads, with **Spearman Rank Correlation $\rho \ge 0.90$** to guarantee faithful design-variant ranking.
* **Open-Source Toolchain:** 100% free toolflow utilizing **Yosys** (RTL graph extraction), **Verilator** (fast C++ simulation), and **OpenROAD / OpenSTA** with the **Nangate45** open cell library.

---

## 📚 External Datasets & References

This project leverages both large-scale public EDA benchmarks for rapid bootstrapping and custom simulation workloads for dynamic activity evaluation:

| Resource | Description | Links & Citations |
| :--- | :--- | :--- |
| **CircuitNet 3.0** | Large-scale multi-modal EDA dataset with 15,863 design instances in 45nm planar CMOS, complete synthesized netlists, cell metadata, and sign-off power labels. | • [Hugging Face Dataset](https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0)<br>• [Official GitHub Repository](https://github.com/sklp-eda-lab/iclr-circuitnet_3.0)<br>• *ICLR 2026 Benchmark* |
| **DeepCircuitX** | Repository- and module-level dataset for RTL code understanding, generation, and PPA analysis spanning multiple granularities. | • [arXiv:2502.18297](https://arxiv.org/abs/2502.18297)<br>• [LCM-Team GitBook Docs](https://zeju.gitbook.io/lcm-team/deepcircuitx/introduction-of-our-dataset) |
| **VIRTUAL** (2025) | Combines Transformers over input waveforms with GNNs over RTL structure to predict dynamic power, achieving ~14× speedup at ~23% MAPE. | Reference architecture for multi-modality learning |
| **DR-GNN / DynamicRTL** (AAAI 2026) | Operator-level Control Data Flow Graph (CDFG) representation learning over dynamic multi-cycle simulation traces. | • [GitHub: magicyang1573/DynamicRTL](https://github.com/magicyang1573/DynamicRTL)<br>• *AAAI 2026 Presentation* |
| **PRIMAL** (DAC 2019) | Foundation work demonstrating ML inference of power from RTL-derived switching activity features. | • *ACM/IEEE DAC 2019* |

---

## 🏗️ 3-Stage Incremental Architecture

To ensure continuous verification and robust scientific ablation, the project progresses through three distinct increments:

```mermaid
graph TD
    subgraph Inc1 ["Increment 1: Structural Tabular Baseline (Completed)"]
        D1[CircuitNet 3.0 Metadata] --> F1[Tabular Macro Metrics<br/>FFs, MUXs, Logic Depth]
        F1 --> M1[XGBoost & Random Forest]
        M1 --> R1[MAPE: ~14% | Spearman ρ: 0.98<br/>Speedup: >1000×]
    end

    subgraph Inc2 ["Increment 2: Topology-Aware Graph Surrogate (In Progress)"]
        RTL2[Verilog RTL Source] --> Yosys[Yosys write_json]
        Yosys --> DFG[Word-Level Operator Graph]
        DFG --> GNN2[Inductive GATv2 / GraphSAGE]
        GNN2 --> R2[Captures Logic Cones & Path Depth<br/>Speedup: ~200–500×]
    end

    subgraph Inc3 ["Increment 3: Full Dynamic Framework - AAGPP (Proposed)"]
        RTL3[Verilog RTL Source] --> Verilator[Verilator Fast C++ Sim]
        Stimulus[Diverse Input Workloads] --> Verilator
        Verilator --> VCD[VCD/SAIF Switching Traces]
        VCD & DFG --> DynamicGraph[Activity-Annotated DFG<br/>Node α_i, P1_i + Edge Activity]
        DynamicGraph --> AAGPP[Activity-Annotated GATv2 + Rank Loss]
        AAGPP --> R3[Workload-Aware Power Head<br/>MAPE ≤15% | ρ ≥0.90 | Speedup: ~30–45×]
    end

    Inc1 -.-> Inc2
    Inc2 -.-> Inc3
```

---

## 🏆 Current Benchmark Leaderboard (Increment 1)

Evaluated on **501 held-out test designs** from CircuitNet 3.0:

| Model | Stage | Input Features | MAPE (%) | MAE (mW) | RMSE (mW) | Spearman Rank $\rho$ | Pearson $r$ | Latency |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Analytical Heuristic** | Inc 1 | Single calibrated capacitance constant | 37.30% | 4.58 mW | 11.81 mW | 0.8914 | 0.8655 | $<0.001\,\text{ms}$ |
| **Ridge Regression** | Inc 1 | Macro tabular features with L2 penalty | 48.10% | 3.95 mW | 10.17 mW | 0.9261 | 0.9003 | $<0.01\,\text{ms}$ |
| **Random Forest** | Inc 1 | 100 trees, max depth 12 | 13.88% | 1.85 mW | 7.33 mW | 0.9794 | 0.9498 | $0.03\,\text{ms}$ |
| **XGBoost Regressor** | **Inc 1** | **200 trees, learning rate 0.05, max depth 6** | **14.08%** | **1.74 mW** | **6.83 mW** | **0.9808** | **0.9571** | **$0.01\,\text{ms}$** |

*For complete experiment tracking, see [experiments.csv](experiments.csv) and [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md).*

---

## 🚀 Quickstart & Reproducibility

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/Krut27/Pre-Synthesis-RTL-Power-Estimation.git
cd Pre-Synthesis-RTL-Power-Estimation
pip install -r requirements.txt
```

### 2. Download Dataset
Download the pre-packaged CircuitNet 3.0 dataset archive (1.03 GB) from Hugging Face:
```bash
python scripts/download_circuitnet.py
```

### 3. Preprocess Features & Power Labels
Parse the design metadata, extract the tabular feature matrices, and generate the 80/10/10 train/val/test splits:
```bash
python scripts/preprocess_circuitnet.py
```
Outputs:
* `data/processed/circuitnet_tabular_features.csv` (5,004 processed designs)
* `data/processed/train.csv` (4,003 samples)
* `data/processed/val.csv` (500 samples)
* `data/processed/test.csv` (501 samples)

### 4. Run Baseline Experiments (Increment 1)
Train the Analytical, Ridge, Random Forest, and XGBoost models:
```bash
python src/train_baseline.py
```

---

## 📂 Repository Structure

```
├── README.md                  # Project overview, datasets, and quickstart
├── PROGRESS_TRACKER.md        # Real-time task, milestone, and blocker tracking
├── experiments.csv            # Structured CSV logging all experimental runs
├── project_plan.md            # In-depth architectural specification and research plan
├── requirements.txt           # Python dependency requirements
│
├── data/
│   ├── circuitnet_raw/        # Downloaded CircuitNet 3.0 archives & raw designs
│   └── processed/             # Clean tabular datasets (train.csv, val.csv, test.csv)
│
├── scripts/
│   ├── download_circuitnet.py # Resumable streaming downloader for CircuitNet 3.0
│   └── preprocess_circuitnet.py# Tabular feature extraction and power label parser
│
└── src/
    └── train_baseline.py      # Increment 1 baseline training & evaluation suite
```

---

## 👥 Team Work Breakdown

* **Person 1 (Dataset & Graph Ingestion):** Public dataset acquisition (CircuitNet 3.0), feature extraction pipelines, Yosys JSON $\to$ PyG graph parser.
* **Person 2 (EDA & Simulation Lead):** OpenROAD/OpenSTA Nangate45 ground truth pipeline, Verilator C++ testbenches, streaming VCD/SAIF switching activity extraction.
* **Person 3 (ML Lead & Evaluation):** Baseline model development (XGBoost, Analytical), PyTorch Geometric GNN architecture (GATv2), ranking loss, and Pareto trade-off analysis.

---

## 📄 License
This repository is licensed under the Apache 2.0 License.
