# Deep Project Plan: Pre-Synthesis RTL Power Estimation
## ML for Electronics — Detailed Research-Informed Plan

---

## Part 1: Problem Understanding

### The Core Bottleneck

A standard digital ASIC design flow looks like this:

```
RTL Code  →  Logic Synthesis (Yosys/Genus)  →  Place & Route (OpenROAD)  →  Gate-Level STA + Power (OpenSTA/PrimeTime)
  ~mins              ~10–60 min                      ~hours                         ~30–120 min
```

The **total cost per design point** for ground-truth power analysis is 1–5 hours on a workstation. This makes early design-space exploration (e.g., "should we pipeline this multiplier? use a 16-bit vs 32-bit datapath? apply clock gating?") prohibitively expensive.

**Our goal:** Take a Verilog source file and a Verilator switching trace, and predict the post-synthesis power in **seconds**, accurate enough to:
1. Reject clearly bad designs ($3\times$ or more over budget) immediately.
2. Correctly rank low-power vs high-power variants (even if absolute error is 15–20%).

---

## Part 2: Literature Survey & State of the Art

### 2.1 Chronological Landscape

| Year | Paper / System | Method | Inputs | Speed vs GT | Error |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 2019 | **PRIMAL** (DAC) | Ridge Regression, Gradient Boosting, MLP, CNN | RTL signal switching activity (from RTL sim) | 15–50× | <1% avg, <5% cycle |
| 2021 | **GRANNITE** (NVIDIA) | GNN propagating toggle rates through netlist | Gate-level netlist + register/PI switching from sim | 18.7× | 25.9% lower than probabilistic |
| 2024 | **StructRTL** | Self-supervised GNN on CDFG, cross-stage distillation | CDFG from RTL code | Not published | SOTA on PPA |
| 2024 | **MasterRTL** | Simple Operator Graph (SOG), bit-level | RTL → SOG (bit-level ops) | — | SOTA PPA correlation |
| 2025 | **VIRTUAL** | Transformer (waveforms) + GNN (RTL structure) | Port waveforms + RTL CDFG | **14.27×** | MAPE ~23%, PCC 0.842 |
| 2025 | **DR-GNN / DynamicRTL** (AAAI 2026) | Operator-level CDFG + multi-cycle simulation traces | CDFG + multi-cycle execution traces | — | SOTA toggle rate + power |
| 2026 | **CircuitNet 3.0** | Dataset benchmark with multi-stage PPA | RTL + netlist + layout, 45nm, 15k instances | — | — |

### 2.2 Key Insights from Literature

**Insight 1: Graph beats sequence.**  
Treating RTL as tokenized code (LLM/BERT-style) is consistently inferior to graph-based models. CDFGs preserve topological dataflow semantics that matter for power—text tokens cannot. (StructRTL, DR-GNN both confirm this.)

**Insight 2: Dynamic activity is the #1 signal.**  
Dynamic power $P_{\text{dyn}} = \frac{1}{2} \alpha C V^2 f$ depends on $\alpha$ (toggle rate). The biggest open gap in vectorless methods is they assume a uniform $\alpha = 0.1$. GRANNITE showed that propagating *real* switching activity through logic dramatically improves accuracy. Our contribution is doing this at RTL-level without synthesis.

**Insight 3: Multi-task regression helps.**  
Predicting switching power, internal power, and leakage jointly (multi-task learning) reduces individual head error via shared representations—common in recent PPA prediction papers.

**Insight 4: Cross-design generalization is the hard problem.**  
Models trained on adder-variants that fail on RISC-V cores are useless. Leave-one-design-out (LODO) cross-validation is the right evaluation protocol. DR-GNN uses this explicitly.

**Insight 5: Ranking fidelity > Absolute MAPE for design exploration.**  
For the application of "reject bad designs early," Spearman's $\rho$ and Kendall's $\tau$ on design variants are more informative than raw MAPE. A model with 25% MAPE but $\rho = 0.92$ is useful; one with 10% MAPE but $\rho = 0.60$ is dangerous.

### 2.3 Positioning Our Work

| Aspect | PRIMAL (2019) | VIRTUAL (2025) | DR-GNN (2025) | **Ours** |
| :--- | :---: | :---: | :---: | :---: |
| Graph representation | ✗ (flat features) | ✓ (RTL CDFG) | ✓ (Op-level CDFG) | ✓ (Op-level, Yosys JSON) |
| Dynamic activity from simulation | ✓ (RTL-level) | ✓ (port waveforms) | ✓ (multi-cycle traces) | ✓ (Verilator VCD/SAIF) |
| Open-source toolchain end-to-end | ✗ (PrimeTime GT) | ✗ (commercial GT) | ✗ (commercial GT) | ✓ **(OpenROAD/OpenSTA)** |
| Public dataset leverage | ✗ | ✗ | ✗ | ✓ (CircuitNet 3.0 + DeepCircuitX) |
| Vectorless vs vector ablation | ✗ | ✗ | ✗ | ✓ **(key contribution)** |

**Our unique angle:** Full open-source stack with direct ablation proving the value of vector-based activity over vectorless assumptions—reproducible by any lab with a free compute cluster.

---

## Part 3: Dataset Strategy

### 3.1 Dual-Source Dataset Architecture

```
Stage A: Public Pre-labeled Data (Fast Prototyping, No EDA Setup)
├── CircuitNet 3.0   →  8659 designs, 45nm, total power labels, RTL+netlist
└── DeepCircuitX     →  Repo/module/block level RTL + PPA metrics

Stage B: Custom Simulation-Annotated Data (Our Core Contribution)
├── RTL Sources: PicoRV32, Ibex, OpenCores blocks (AES, SHA, UART, SPI, ALUs, Multipliers)
├── Simulation: Verilator → VCD/SAIF → per-signal toggle rate α_i, P1_i
├── Graph: Yosys write_json → PyG HeteroData (nodes=operators, edges=nets)
└── Ground Truth: OpenROAD (Yosys synth → Nangate45) → OpenSTA power report
```

**Why Nangate45?** CircuitNet 3.0 uses 45nm CMOS — same node. Our custom ground truth on Nangate45 will be directly comparable to CircuitNet's labels, enabling combined training.

### 3.2 Custom Design Portfolio

| Block | Source | Key Features | #Workloads |
| :--- | :--- | :--- | :---: |
| 32-bit RISC-V ALU | PicoRV32 submodule | Balanced arithmetic + logic | 20 |
| 5-stage RISC-V Pipeline | PicoRV32 | Control flow, branch prediction | 30 |
| Ibex RISC-V Core | lowRISC/ibex | Complex FSMs, forwarding, hazard logic | 25 |
| 32/64-bit Wallace Multiplier | OpenCores | High switching, dense combinational | 15 |
| AES-128 Encryption Core | OpenCores | High entropy, S-Box power | 15 |
| SHA-256 Hash Core | OpenCores | Periodic high-load pattern | 15 |
| UART Controller | OpenCores | Low-power, control-dominated | 10 |
| SPI Master | OpenCores | Low-freq, idle-heavy | 10 |
| 32-bit Barrel Shifter | Custom | Monotone, datapath-heavy | 10 |
| FIR Filter (8-tap) | OpenCores | DSP-style, regular structure | 15 |

**Total custom instances:** ~165 labeled (design × workload) pairs
**Combined with CircuitNet 3.0 subset:** 500–2000+ instances for training

### 3.3 Feature Engineering — Complete Specification

#### Structural Features (from Yosys `write_json`)

| Feature | Description | Extraction |
| :--- | :--- | :--- |
| `op_type` | One-hot: ADD, SUB, MUL, DIV, MUX, AND, OR, XOR, NOT, DFF, DFFE, ADFF, BUF, MEM | Yosys cell type |
| `bitwidth` | Output port width (normalized by max in design) | Port width field |
| `fanin_count` | Number of input edges | Indegree |
| `fanout_count` | Number of output edges (normalized by log) | Outdegree |
| `is_sequential` | 1 if DFF/DFFE/ADFF, 0 otherwise | Cell type check |
| `has_clock_enable` | 1 if DFFE or ADFFE (gatable) | Cell type |
| `logic_depth` | Topological depth from inputs (normalized) | BFS from primary inputs |
| `logic_depth_to_reg` | Distance to next register in the cone | BFS |
| `combinational_cone_size` | Number of combinational gates in the upstream cone | BFS traversal |

#### Dynamic Activity Features (from Verilator VCD/SAIF)

| Feature | Description | Extraction |
| :--- | :--- | :--- |
| `alpha_i` | Toggle rate: #transitions / (2 × #cycles) for signal $i$ | Parse VCD toggles |
| `P1_i` | Fraction of cycles signal is high | VCD state count |
| `mean_alpha_cone` | Mean toggle rate of all input signals in combinational cone | Graph aggregation |
| `max_alpha_cone` | Max toggle rate in cone | Graph aggregation |
| `alpha_clock_domain` | Mean toggle rate of all signals in same clock domain | Clustering |

#### Edge Features

| Feature | Description |
| :--- | :--- |
| `net_width` | Bitwidth of the connecting wire |
| `is_registered_path` | 1 if edge crosses a register boundary |
| `alpha_of_net` | Actual toggle rate of the net from simulation |

---

## Part 4: Model Architecture Decisions & Incremental Upgrades

### 4.0 Three Incremental Upgrades Building Up to the Main Framework

To guarantee continuous delivery, minimize integration risk, and establish clear experimental milestones, the system is designed in **three distinct, self-contained increments**. Each increment introduces a fundamental capability, validates a scientific hypothesis, and benchmarks against the previous iteration.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Increment 1: Structural Tabular Baseline (Zero-Simulation, Vectorless)                 │
│ • Input: Raw RTL AST & summary statistics from CircuitNet 3.0 / DeepCircuitX           │
│ • Model: Physics-based Analytical Heuristic + XGBoost / LightGBM                       │
│ • Speedup: ~1000× | Target MAPE: 28–35% | Rank Correlation ρ: ~0.75                    │
│ • Goal: Immediate Day-1 pipeline validation; sets the speed/accuracy floor.            │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼  (+ Graph Topology & Operator Semantics)
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Increment 2: Topology-Aware Graph Surrogate (Static RTL-DFG / Structural GNN)         │
│ • Input: Yosys Operator-Level Dataflow Graph (DFG) with vectorless defaults (α=0.1)    │
│ • Model: Inductive GCN / GraphSAGE baseline → Initial GATv2 + Global Attention Pooling │
│ • Speedup: ~200–500× | Target MAPE: 20–25% | Rank Correlation ρ: ~0.84                 │
│ • Goal: Proves graph structure beats flat tabular features; captures logic cones.      │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │
                                            ▼  (+ Verilator Switching Traces + Ranking Loss)
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ Increment 3: Full Dynamic Framework — Activity-Annotated GATv2 (AAGPP)                │
│ • Input: Yosys DFG + Cycle-Accurate Verilator Switching Vectors (α_i, P1_i, net toggles)│
│ • Model: Multi-head GATv2 with Edge Features + 3-Task Regression + Pairwise Rank Loss  │
│ • Speedup: ~30–45× | Target MAPE: ≤15% | Rank Correlation ρ: ≥0.90                     │
│ • Goal: State-of-the-art workload-aware accuracy; enables early design rejection.      │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Detailed Increment Breakdown

| Dimension | Increment 1: Tabular Macro-Model | Increment 2: Static Graph Surrogate | Increment 3: Full Dynamic AAGPP |
| :--- | :--- | :--- | :--- |
| **Primary Focus** | Baseline sanity check & speed floor | Topological structure & depth | Workload-aware dynamic estimation |
| **Input Representation** | Flat tabular histograms (FFs, MUXs, ALUs, max depth) | Word-level DFG from Yosys (`write_json`), adjacency list | Annotated DFG + node/edge toggle rate vectors ($\alpha_i, P_{1,i}$) |
| **Dynamic Simulation?** | ❌ None (assumes uniform $\alpha=0.1$) | ❌ None (vectorless / static propagation) | ✅ Fast Verilator C++ simulation (VCD/SAIF) |
| **Model Family** | Analytical $\frac{1}{2}\alpha CV^2f$ + XGBoost | GCN / GraphSAGE → GATv2 (Single Head) | GATv2 + Edge Attr + 3-Task Head + Pairwise Margin Loss |
| **Primary Dataset** | CircuitNet 3.0 / DeepCircuitX tabular | CircuitNet netlists + initial custom graphs | Custom OpenCores/RISC-V with diverse stimulus suites |
| **Inference Latency** | $< 1\,\text{ms}$ | $2\text{–}10\,\text{ms}$ | $5\text{–}15\,\text{ms}$ (plus Verilator sim: $\sim 0.5\text{–}2\,\text{s}$) |
| **Synthesis Speedup** | $\ge 1000\times$ | $200\text{–}500\times$ | $30\text{–}45\times$ (dominated by Verilator) |
| **Expected MAPE** | $28\text{–}35\%$ | $20\text{–}25\%$ | **$\le 15\%$** |
| **Spearman $\rho$** | $\sim 0.75\text{–}0.78$ | $\sim 0.82\text{–}0.85$ | **$\ge 0.90$** |
| **Core Limitation** | Cannot distinguish different workloads on same RTL | Blind to input data activity & toggling intensity | Requires fast RTL testbench compilation |
| **Research Value** | Lower-bound baseline for paper | Demonstrates topology inductive bias over bag-of-gates | Main paper contribution; proves dynamic activity value |

---

### 4.1 Model Candidates — Analysis & Decision

#### Baseline 1: Analytical Capacitance Estimate
$$P_{\text{est}} = \sum_{i} \frac{1}{2} \cdot \alpha_i \cdot W_i \cdot C_{\text{typ}} \cdot V_{DD}^2 \cdot f$$

- $\alpha_i$ from Verilator, $W_i$ = bitwidth, $C_{\text{typ}}$ = calibrated wire capacitance per bit.
- **Purpose:** Lower bound. Shows cost of no ML at all.
- **Expected MAPE:** 40–60% (no cell-internal power, no parasitic variation, wire capacitance is rough).

#### Baseline 2: XGBoost / LightGBM on Aggregate Features
- Features: Total FF count, total MUX count, total ADD/MUL count, mean $\alpha$ across all signals, max $\alpha$, max logic depth, register-to-combinational gate ratio.
- **Purpose:** Strong tabular baseline. Fast to implement and often surprisingly competitive.
- **Expected MAPE:** 20–35%.

#### Proposed Model A: GCN (Standard Graph Convolutional Network)
- Simple. Good for well-connected homogeneous graphs.
- **Problem:** Treats all neighbors equally. A 64-bit multiplier's critical switching path should get more weight than a buffer. GCN's isotropic aggregation cannot distinguish.
- **Decision:** Use only as a comparison baseline, not as the main model.

#### Proposed Model B: GraphSAGE
- Inductive learning (generalizes to unseen designs by sampling neighborhood features).
- **Advantage:** Scales to large netlists; good when designs have thousands of nodes.
- **Limitation:** Neighbor sampling can miss critical long-range paths in deep pipelines.
- **Decision:** Train as an ablation comparison.

#### ✅ Proposed Model C: **GATv2 (Graph Attention Network v2)**  — **Primary Model**

GATv2 (Brody et al., 2022) fixes the "static attention" flaw in original GAT by computing attention coefficients that depend on both query and key during aggregation:

$$e_{ij} = \mathbf{a}^T \text{LeakyReLU}(\mathbf{W}_1 h_i + \mathbf{W}_2 h_j)$$

vs original GAT which computed coefficients as:

$$e_{ij} = \mathbf{a}^T \text{LeakyReLU}(\mathbf{W}[h_i \| h_j])$$  ← this is rank-1 (static)

**Why GATv2 is the right choice for RTL power:**
1. **Non-uniform neighbor importance:** A multiplier's output toggles whenever either operand changes. GATv2 can learn to weight high-$\alpha$ input edges more heavily—GCN cannot.
2. **Structural discrimination:** The attention mechanism learns to identify "hot" combinational paths (high toggle + deep cone) vs. idle paths—directly mirroring what makes dynamic power vary.
3. **Moderate size:** RTL operator graphs at word-level are 50–500 nodes (not millions), so full attention is computationally feasible.
4. **Proven in EDA:** Variants of GAT outperform GCN/GraphSAGE in timing prediction (ISPD 2024) and cell-level power estimation (PowPrediCT, 2024).

**Practical note:** DR-GNN (AAAI 2026) uses a similar message-passing backbone on operator-level CDFG and achieves SOTA power estimation.

### 4.2 Final Architecture: Activity-Annotated GATv2 Power Predictor (AAGPP)

```
Input: Yosys Operator Graph G = (V, E)
       Node features:  x_v ∈ R^d  (structural + activity, d ≈ 20)
       Edge features:  e_{uv} ∈ R^k (net width, registered path, α of net, k ≈ 3)

Architecture:
  Layer 0: Linear Embedding  x_v → h_v^(0) ∈ R^64  [with BatchNorm + ReLU]

  Layer 1: GATv2Conv(64→64, heads=4, concat=True)  → h_v^(1) ∈ R^256
            [edge_dim=3, dropout=0.2, residual if dim matches]

  Layer 2: GATv2Conv(256→64, heads=4, concat=True) → h_v^(2) ∈ R^256
            [edge_dim=3, dropout=0.2]

  Layer 3: GATv2Conv(256→64, heads=1, concat=False) → h_v^(3) ∈ R^64
            [edge_dim=3, dropout=0.1]

  Readout: Global Attention Pooling → g ∈ R^64
            (learned gate: s_v = σ(W_gate h_v^(3)) used as soft selection weights)

  MLP Regression Head (3-task):
    FC(64→128) → ReLU → Dropout(0.2)
    FC(128→64) → ReLU
    FC(64→3)   → [P_switching, P_internal, P_leakage]

Loss:
  L = w1 * MAPE(P_switch) + w2 * MAPE(P_internal) + w3 * MAPE(P_leakage)
     + λ * RankingLoss (pairwise: encourage correct ordering of design variants)

  RankingLoss: For pairs (i,j) where P_i^GT > P_j^GT:
    max(0, margin - (P_i^pred - P_j^pred)) [margin-ranking loss]
```

**Parameter count:** ~450K parameters. Trains in minutes on a laptop GPU.

### 4.3 Optional Enhancement: Hierarchical Module-Level Pooling

For large designs (like full RISC-V core), process sub-modules separately, then aggregate:
```
[ALU subgraph → GATv2 → pooling → z_ALU]
[RegFile subgraph → GATv2 → pooling → z_RegFile]  →  MLP → P_total
[Control subgraph → GATv2 → pooling → z_Control]
```
This prevents the graph from becoming too large and improves interpretability.

---

## Part 5: Evaluation Methodology

### 5.1 Metrics

| Metric | Formula | What it Tests |
| :--- | :--- | :--- |
| **MAPE** | $\frac{1}{N}\sum \frac{\|P^{\text{pred}}-P^{\text{GT}}\|}{P^{\text{GT}}} \times 100$ | Absolute prediction accuracy |
| **MAE** | $\frac{1}{N}\sum \|P^{\text{pred}}-P^{\text{GT}}\|$ (in $\mu$W) | Scale-aware error |
| **Pearson $r$** | $\text{corr}(P^{\text{pred}}, P^{\text{GT}})$ | Linear correlation |
| **Spearman $\rho$** | rank correlation | Rank-ordering fidelity |
| **Kendall $\tau$** | concordant pair fraction | Robust ranking metric |
| **Speedup** | $t_{\text{EDA}} / t_{\text{RTL+GNN}}$ | Core efficiency claim |

### 5.2 Cross-Validation Protocol

**Leave-One-Design-Out (LODO):**  
For each design family (e.g., AES), train on all other designs, test on this design. This is the correct evaluation for generalization—don't mix training/test from the same design's workloads.

**Ablation Study Structure:**

| Experiment | Structural | Vectorless $\alpha=0.1$ | Verilator $\alpha_i$ | Expected insight |
| :--- | :---: | :---: | :---: | :--- |
| Analytical Baseline | — | ✓ | ✗ | Theoretical lower bound |
| XGBoost (vectorless) | Aggregate | ✗ | ✗ | Tabular no-activity |
| XGBoost (vectored) | Aggregate | ✗ | ✓ | Activity effect on tabular |
| GCN (vectorless) | Full graph | ✗ | ✗ | Graph structure alone |
| GATv2 (vectorless) | Full graph | ✗ | ✗ | Attention + structure |
| **GATv2 (vectored)** | Full graph | ✗ | ✓ | **Our proposed model** |
| GATv2 (vectored) + ranking loss | Full graph | ✗ | ✓ | Ranking optimization |

**Primary research question answered by ablation:**  
*How much does real Verilator switching activity ($\alpha_i$) improve prediction over using a uniform default assumption ($\alpha=0.1$)?* 

### 5.3 Speedup Calculation

```python
# Measured wall-clock times (to be reported in paper)
t_EDA = t_yosys_synth + t_openroad_floorplan + t_opensta_power  # Minutes to hours
t_RTL = t_yosys_elaborate + t_verilator_sim + t_gnn_inference   # Seconds to minutes

speedup = t_EDA / t_RTL
```

Decompose both sides: show exactly where time is saved and where it's spent.

---

## Part 6: Implementation Plan — Module-by-Module

### Module 1: EDA Ground Truth Pipeline
**Owner: Person 2**

```bash
# Yosys synthesis script (synth_nangate45.ys)
read_verilog $RTL_SRC
hierarchy -check -top $TOP_MODULE
synth -top $TOP_MODULE
dfflibmap -liberty nangate45.lib
abc -liberty nangate45.lib
write_verilog -noattr synth_netlist.v

# OpenSTA power analysis (run_power.tcl)
read_liberty nangate45.lib
read_verilog synth_netlist.v
link_design $TOP_MODULE
read_sdc constraints.sdc
read_vcd activity.vcd -scope $TOP_MODULE
report_power > power_report.rpt
```

Output schema:
```json
{
  "design": "picorv32_alu",
  "workload": "random_ops_seed42",
  "p_switching_uW": 123.4,
  "p_internal_uW": 67.8,
  "p_leakage_uW": 5.2,
  "p_total_uW": 196.4,
  "t_synth_sec": 34.7,
  "t_sta_sec": 12.1
}
```

### Module 2: RTL Graph Extraction
**Owner: Person 1**

```python
# yosys_to_pyg.py  — core parser
import json
import torch
from torch_geometric.data import Data

CELL_TYPE_MAP = {
    "$add": 0, "$sub": 1, "$mul": 2, "$div": 3,
    "$mux": 4, "$and": 5, "$or": 6, "$xor": 7,
    "$not": 8, "$dff": 9, "$dffe": 10, "$adff": 11,
    "$buf": 12, "$mem": 13, "$reduce_or": 14, "$reduce_and": 15,
    "$shift": 16, "$shiftx": 17, "$pos": 18, "$neg": 19,
}

def parse_yosys_json(json_path, vcd_activity=None):
    with open(json_path) as f:
        netlist = json.load(f)

    nodes, edges, edge_attr = [], [], []
    net_to_node = {}  # net name → node index

    for mod_name, module in netlist["modules"].items():
        for cell_name, cell in module["cells"].items():
            node_id = len(nodes)
            cell_type_id = CELL_TYPE_MAP.get(cell["type"], len(CELL_TYPE_MAP))  # unknown=max
            out_width = sum(len(v) for v in cell.get("connections", {}).get("Y", []))
            
            # Base structural features
            features = [
                cell_type_id / len(CELL_TYPE_MAP),    # normalized type
                out_width / 64.0,                       # normalized bitwidth
                int("CLK" in cell.get("connections", {})),  # is sequential
                int(cell["type"] in ["$dffe", "$adffe"]),   # has clock enable
            ]

            # Activity features from VCD (if available)
            if vcd_activity and cell_name in vcd_activity:
                features += [vcd_activity[cell_name]["alpha"],
                             vcd_activity[cell_name]["P1"]]
            else:
                features += [0.1, 0.5]   # vectorless default

            nodes.append(features)

            # Parse output nets to build edges
            for port, nets in cell["connections"].items():
                for net in nets:
                    net_to_node[net] = node_id

    # Build edges
    for mod_name, module in netlist["modules"].items():
        for cell_name, cell in module["cells"].items():
            tgt_id = ...  # target node
            for port, nets in cell["connections"].items():
                if port in ["A", "B", "S", "D"]:  # input ports
                    for net in nets:
                        if net in net_to_node:
                            src_id = net_to_node[net]
                            edges.append([src_id, tgt_id])

    x = torch.tensor(nodes, dtype=torch.float)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)
```

### Module 3: Verilator Simulation & Activity Extraction
**Owner: Person 2**

```python
# run_verilator.py
import subprocess, re
from pathlib import Path

def run_simulation(rtl_dir, top_module, workload_name, cycles=10000):
    """Compile and simulate RTL, dump VCD, extract toggle rates."""
    subprocess.run([
        "verilator", "--cc", "--trace", "--exe", "--build",
        "-Mdir", "obj_dir",
        f"--top-module", top_module,
        str(rtl_dir / f"{top_module}.v"),
        "sim_main.cpp"
    ], check=True)
    subprocess.run(["./obj_dir/V" + top_module, f"--vcd={workload_name}.vcd",
                    f"--cycles={cycles}"], check=True)

def extract_activity_from_vcd(vcd_path):
    """Parse VCD and compute per-signal toggle rate α and P1."""
    from pyvcd import VCDParser  # pip install pyvcd
    activity = {}
    # ... parse and compute α_i = transitions / (2 * num_cycles)
    return activity  # dict: {signal_name: {"alpha": 0.23, "P1": 0.45}}
```

### Module 4: GATv2 Model Implementation
**Owner: Person 3**

```python
# model.py
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, GlobalAttention

class RTLPowerGNN(nn.Module):
    def __init__(self, node_feat_dim=6, edge_feat_dim=3, hidden=64, heads=4, dropout=0.2):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(node_feat_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU()
        )
        self.conv1 = GATv2Conv(hidden, hidden, heads=heads, edge_dim=edge_feat_dim,
                               dropout=dropout, concat=True)
        self.conv2 = GATv2Conv(hidden*heads, hidden, heads=heads, edge_dim=edge_feat_dim,
                               dropout=dropout, concat=True)
        self.conv3 = GATv2Conv(hidden*heads, hidden, heads=1, edge_dim=edge_feat_dim,
                               dropout=dropout/2, concat=False)
        # Global attention pooling — learns which nodes to summarize
        self.pool = GlobalAttention(
            gate_nn=nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3)  # [P_switching, P_internal, P_leakage]
        )
        self.act = nn.ELU()

    def forward(self, data):
        x, edge_index, edge_attr, batch = \
            data.x, data.edge_index, data.edge_attr, data.batch
        h = self.embed(x)
        h = self.act(self.conv1(h, edge_index, edge_attr))
        h = h + self.act(self.conv2(h, edge_index, edge_attr))[:, :h.size(1)]  # residual
        h = self.act(self.conv3(h, edge_index, edge_attr))
        g = self.pool(h, batch)           # graph-level embedding
        return self.head(g)               # shape: [batch_size, 3]


def mape_loss(pred, target, eps=1e-6):
    return torch.mean(torch.abs((pred - target) / (target + eps)))

def ranking_loss(pred, target, margin=0.1):
    """Pairwise ranking: push model to rank higher-power designs higher."""
    p_total = pred.sum(dim=1)
    t_total = target.sum(dim=1)
    n = p_total.size(0)
    loss = 0.0
    count = 0
    for i in range(n):
        for j in range(i+1, n):
            if t_total[i] > t_total[j] + 1e-4:  # GT says i > j
                loss += torch.clamp(margin - (p_total[i] - p_total[j]), min=0)
                count += 1
    return loss / max(count, 1)

# Training loop
def train(model, loader, optimizer, w_mape=1.0, w_rank=0.5):
    model.train()
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        pred = model(batch)
        target = batch.y  # shape [B, 3]
        loss = w_mape * mape_loss(pred, target) + w_rank * ranking_loss(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)
```

### Module 5: Evaluation & Analysis
**Owner: Person 3**

```python
# evaluate.py
import numpy as np
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import mean_absolute_percentage_error

def evaluate(model, loader):
    preds, gts = [], []
    for batch in loader:
        with torch.no_grad():
            pred = model(batch).numpy()
        preds.append(pred)
        gts.append(batch.y.numpy())
    
    P_pred = np.vstack(preds).sum(axis=1)   # total power
    P_gt   = np.vstack(gts).sum(axis=1)

    mape = mean_absolute_percentage_error(P_gt, P_pred) * 100
    rho, _  = spearmanr(P_gt, P_pred)
    tau, _  = kendalltau(P_gt, P_pred)
    pearson = np.corrcoef(P_gt, P_pred)[0, 1]
    
    return {"MAPE%": mape, "Spearman_ρ": rho, "Kendall_τ": tau, "Pearson_r": pearson}
```

---

## Part 7: Detailed 6-Week Schedule & Team Assignments

### 3-Person Team

| Week | Milestone & Increment Focus | Person 1 (Benchmark & Graph) | Person 2 (EDA & Simulation) | Person 3 (ML & Evaluation) |
| :---: | :--- | :--- | :--- | :--- |
| **Wk 1** | **Kickoff & Toolchain Validation** | Download CircuitNet 3.0 & DeepCircuitX samples; explore their schema; identify RTL designs with power labels | Install OpenROAD/OpenSTA + Nangate45 PDK; install Verilator; validate hello-world: 32-bit ALU → synth → power report | Set up PyTorch + PyG; write data loading for CircuitNet tabular features; implement analytical capacitance baseline |
| **Wk 2** | 🚀 **DELIVERABLE: Increment 1**<br>*(Tabular Baseline Running)* | Build `yosys_to_pyg.py` parser: Yosys write_json → PyG `Data` objects; test on 3 designs | Write Verilator testbench template; run simulation on 5 designs with random stimuli; dump VCD files | Train XGBoost & LightGBM on CircuitNet features; benchmark **Increment 1** (sets baseline accuracy/speed floor) |
| **Wk 3** | 🚀 **DELIVERABLE: Increment 2**<br>*(Static Graph Surrogate Running)* | Curate and add 5 more OpenCores designs to portfolio; test graph extraction on full custom suite | Write VCD parser (pyvcd-based) to compute α_i, P1_i; automate batch OpenSTA ground-truth labeling for 10 custom designs | Implement static GCN & initial GATv2 on graph topologies; benchmark **Increment 2** (proves graph topology > flat tables) |
| **Wk 4** | **Dynamic Activity Integration** | Finalize full graph dataset: annotate node/edge tensors with Verilator switching vectors; export `dataset.pt` | Expand workload coverage: corner-case stimuli, software traces for RISC-V; log wall-clock times for speedup calculation | Implement full GATv2 with dynamic edge attention, 3-task regression heads, and pairwise ranking loss |
| **Wk 5** | 🚀 **DELIVERABLE: Increment 3**<br>*(Full Dynamic AAGPP Running)* | Help with evaluation plots; run statistical checks; assist with LODO cross-validation splits | Final timing measurements; confirm speedup numbers; assist with report EDA tool section | Benchmark **Increment 3** under LODO; compute final MAPE, ρ, τ; plot 3-Increment Pareto comparison curve |
| **Wk 6** | **Final Synthesis & Report Delivery** | Write dataset & feature engineering sections of report; prepare data pipeline figure | Write EDA tool section, ground truth methodology; compute final speedup table | Write model architecture, training, and results sections; generate all final figures; proofread |

### 2-Person Team (Merged Roles)

| Week | Person 1 (Data + EDA) | Person 2 (ML + Eval) |
| :---: | :--- | :--- |
| Wk 1 | Setup CircuitNet, OpenROAD/OpenSTA toolchain, Verilator | Setup PyTorch, implement XGBoost baseline on CircuitNet |
| Wk 2 | Build Yosys→PyG parser; first 5 designs simulated | Train GCN baseline; compare vs XGBoost |
| Wk 3 | 10+ designs with VCD annotations; OpenSTA ground truth | Implement GATv2; train with activity features |
| Wk 4 | Expand to 15 designs; log all runtimes | Run ablation: vectorless vs vectored; ranking loss experiments |
| Wk 5 | Final dataset freeze; speedup measurements | LODO eval; all metrics; Pareto plot |
| Wk 6 | Write Sections 3 (data) and 4 (toolchain) of report | Write Sections 5 (model) and 6 (results); finalize paper |

---

## Part 8: Risk Register & Mitigations

| Risk | Probability | Severity | Mitigation |
| :--- | :---: | :---: | :--- |
| CircuitNet power labels are vectorless (mismatch with our Verilator ground truth) | High | Medium | Use CircuitNet only for structural pre-training; custom dataset for final quantitative comparison. Acknowledge in paper as a key design difference. |
| VCD file sizes are too large (>10GB for full RISC-V simulation) | Medium | High | Use SAIF format instead (10× smaller); or run short simulation windows (1000 cycles) and average toggle rates. |
| OpenROAD synthesis fails on some OpenCores RTL (SystemVerilog, unsupported constructs) | Medium | Medium | Pre-screen designs with `yosys -check` before adding to portfolio; have fallback designs ready. |
| GATv2 overfits on 165-sample custom dataset | High | High | (1) Supplement with CircuitNet. (2) Strong regularization (L2 + dropout 0.3). (3) LODO forces generalization. (4) Hierarchical sub-module training augments effectively. |
| Speedup claim doesn't hold (OpenSTA is already fast) | Low | Medium | Measure full flow including Yosys synthesis + any P&R pass. Report synthesis-dominated cases separately. |
| DeepCircuitX PPA labels inconsistent with Nangate45 | Medium | Low | Use DeepCircuitX only for structural feature pretraining/auxiliary tasks, not as power label source. |

---

## Part 9: Expected Results & Paper Structure

### 9.1 Expected Quantitative Results

| Model | MAPE% | Spearman ρ | Speedup |
| :--- | :---: | :---: | :---: |
| Analytical Estimate | ~45% | 0.70 | 40–60× |
| XGBoost (vectorless) | ~28% | 0.78 | 40–60× |
| XGBoost (vectored) | ~22% | 0.82 | 35–50× |
| GCN (vectorless) | ~25% | 0.80 | 40–55× |
| GATv2 (vectorless) | ~20% | 0.84 | 40–55× |
| **GATv2 (vectored) — Ours** | **~15%** | **~0.88** | **30–45×** |
| GATv2 + Ranking Loss | ~16% | **~0.91** | 30–45× |

*(These are targets; actual results may vary based on dataset quality and design diversity.)*

### 9.2 Report / Paper Outline

```
1. Introduction (motivation, contributions)
2. Related Work (PRIMAL, GRANNITE, VIRTUAL, DR-GNN, StructRTL)
3. Dataset & Ground Truth Methodology
   3.1 CircuitNet 3.0 & DeepCircuitX
   3.2 Custom OpenCores/RISC-V pipeline
   3.3 Feature engineering
4. RTL Power Estimation Framework
   4.1 Problem formulation
   4.2 Graph construction from Yosys
   4.3 Activity annotation from Verilator
   4.4 GATv2 model architecture
   4.5 Multi-task + ranking loss
5. Experiments & Results
   5.1 Baselines
   5.2 Ablation: vectorless vs vectored
   5.3 LODO cross-design evaluation
   5.4 Speedup Pareto curve
   5.5 Ranking fidelity (design exploration use case)
6. Conclusion & Future Work
```

### 9.3 Key Figures to Generate

1. **Pipeline overview diagram** (RTL → Yosys + Verilator → GATv2 → Power prediction)
2. **Ablation bar chart:** MAPE% for each model variant
3. **Pareto scatter plot:** Speedup (×) on X-axis vs MAPE% on Y-axis for all models
4. **Ranking scatter plot:** GT power vs Predicted power with Spearman ρ annotated
5. **Activity correlation:** Per-design: does having real $\alpha_i$ vs default $\alpha=0.1$ improve MAPE? Show delta.
6. **Attention visualization:** For one design, overlay GATv2 attention weights on the RTL operator graph — highlight which operators the model attends to (interpretability).

---

## Part 10: Repository Structure

```
rtl-power-estimator/
├── README.md
├── requirements.txt             # torch, torch-geometric, pyvcd, yosys-python (if available)
├── environment.yml
│
├── data/
│   ├── circuitnet_raw/          # Downloaded CircuitNet 3.0 subset
│   ├── deepcircuitx_raw/        # Downloaded DeepCircuitX subset
│   ├── custom/
│   │   ├── rtl/                 # Verilog source files
│   │   ├── vcd/                 # Verilator simulation traces
│   │   ├── netlist/             # Yosys synthesized netlists
│   │   └── labels.csv           # Ground truth power from OpenSTA
│   └── processed/
│       └── graphs/              # Serialized PyG Data objects (*.pt)
│
├── scripts/
│   ├── 01_synthesize.sh         # Yosys + OpenSTA ground truth pipeline
│   ├── 02_simulate.sh           # Verilator simulation runner
│   ├── 03_extract_activity.py   # VCD/SAIF → toggle rates
│   ├── 04_build_graphs.py       # Yosys JSON → PyG dataset
│   └── 05_measure_runtime.py    # Wall-clock timing profiler
│
├── src/
│   ├── dataset.py               # PyG InMemoryDataset class
│   ├── model.py                 # GATv2 architecture
│   ├── baselines.py             # Analytical + XGBoost baselines
│   ├── train.py                 # Training loop + scheduler
│   ├── evaluate.py              # MAPE, ρ, τ, speedup computation
│   └── visualize.py             # Pareto plots, attention maps, scatter
│
├── configs/
│   ├── model_gatv2.yaml         # Hyperparameters
│   └── experiment_ablation.yaml # Ablation experiment configs
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_training.ipynb
│   ├── 03_gnn_training.ipynb
│   └── 04_results_analysis.ipynb
│
└── yosys_scripts/
    ├── synth_nangate45.ys
    └── run_power.tcl
```
