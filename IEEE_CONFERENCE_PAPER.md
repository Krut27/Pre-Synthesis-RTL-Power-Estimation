# Pre-Synthesis RTL Power Estimation via Graph Neural Networks and Dynamic Switching Traces in 45nm CMOS

**Authors:** Harsh Shah, Krutiksinh Rana, Badal Sardana  
**Affiliation:** Department of Electrical and Electronics Engineering, Birla Institute of Technology and Science (BITS), Pilani  
**Course:** Machine Learning for Electronics (EEE G513)  
**Target Venue:** IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD) / ACM/IEEE Design Automation Conference (DAC)  
**Repository:** [github.com/Krut27/Pre-Synthesis-RTL-Power-Estimation](https://github.com/Krut27/Pre-Synthesis-RTL-Power-Estimation)

---

### Abstract
Power dissipation has emerged as the decisive design constraint in sub-micron VLSI realization, dictating battery autonomy in edge intelligence and thermal design power (TDP) in enterprise data centers. Over 80% of power-reduction leverage is concentrated at the Register-Transfer Level (RTL). However, conventional Electronic Design Automation (EDA) flows postpone accurate power feedback until post-synthesis, floorplanning, placement and routing (P&R), and sign-off Static Timing/Power Analysis (STA), requiring 1 to 5+ hours per design trial. To eliminate this bottleneck, we present a fast machine learning surrogate framework for pre-synthesis power prediction operating directly on unmapped Verilog RTL and simulation activity traces. In this paper, we evaluate the baseline modeling regime across 5,004 verified 45nm digital designs from CircuitNet 3.0 using 20 physically justified macro-features, demonstrating that an engineered XGBoost regressor achieves 14.08% MAPE and a Spearman rank correlation ($\rho$) of 0.9808 across 501 held-out test designs in under 0.01 ms inference time. Crucially, through rigorous empirical stress testing, we uncover and mathematically formalize the fundamental physical ceilings of tabular learning: (1) scale extrapolation saturation (producing a 92.5% relative error when scaling from 14k to 144k cells), and (2) "bag-of-gates" topology blindness (yielding identical predictions for 32-bit Ripple-Carry and Brent-Kung tree adders despite 30%–50% physical dynamic power divergence). To break these physical limits, we introduce the architecture for our active Static Graph Neural Network (GNN) surrogate. By transforming unmapped Yosys Dataflow Graphs (DFG) into PyTorch Geometric objects processed by edge-attributed Brody Dynamic Graph Attention (GATv2) layers with Global Attention Pooling, the proposed surrogate models physical spatial hotspots and topological carry-chain depth prior to gate-level mapping.

**Keywords:** Pre-synthesis power estimation, Register-Transfer Level (RTL), Graph Neural Networks (GNN), Brody GATv2, Electronic Design Automation (EDA), Nangate45, XGBoost, CircuitNet 3.0.

---

## I. Introduction

In modern digital Application-Specific Integrated Circuit (ASIC) and System-on-Chip (SoC) design, power dissipation is the primary governing constraint alongside timing frequency and silicon footprint (Power-Performance-Area, PPA). Microarchitectural decisions made during early Register-Transfer Level (RTL) specification—such as datapath pipelining, execution unit unrolling, memory banking, operand isolation, and clock-gating topologies—dictate over 80% of the ultimate dynamic and static power dissipation.

Despite this profound leverage, current commercial and open-source EDA design methodologies suffer from an **abstraction-feedback paradox**: accurate physical power feedback is entirely deferred to the final stages of the backend design cycle:

```
Conventional Backend EDA Flow (1 to 5+ Hours per Trial):
[RTL Specification] ──► [Logic Synthesis] ──► [Floorplanning & P&R] ──► [Sign-off STA / Power]
      Input: Verilog         Yosys / Synopsys DC     OpenROAD / Cadence Innovus     OpenSTA / PrimeTime
      Runtime:               (15 - 45 min)           (1 - 4+ hours)                 (15 - 30 min)
      
Proposed Pre-Synthesis ML Surrogate Flow (< 10 ms per Trial):
[RTL + Simulation Activity] ──► [Yosys DFG + PyG GATv2 Surrogate] ──► [P_switch, P_int, P_leak]
      Turnaround: Seconds            Inference: < 10 ms                      Speedup: > 1,000x
```

Because accurate parasitics and standard cell gate mappings are only known after placement and routing, designers must wait hours for a single power readout. This introduces severe engineering friction:
- **Design Space Exploration (DSE) is Severely Throttled:** Architects can only evaluate a handful of structural variations, frequently missing globally power-optimal configurations.
- **High Cost of Architectural Mistakes:** A microarchitectural decision that introduces a severe thermal hotspot or excessive clock-tree dissipation is detected only after hours of physical compilation, requiring painful redesign cycles.

### Research Contributions
1. **Comprehensive Tabular Baseline Benchmark:** We curate and evaluate an engineered 20-dimensional physical macro-feature representation across 5,004 verified 45nm designs from the CircuitNet 3.0 benchmark suite. We establish an empirical benchmark leaderboard across Analytical Physics Heuristics, Ridge Regression ($L_2$), Random Forests, and Gradient-Boosted Trees (XGBoost), demonstrating that XGBoost achieves a **14.08% MAPE** and a Spearman rank correlation ($\rho$) of **0.9808** across 501 strictly held-out test designs with an inference latency below 0.01 ms.
2. **Mathematical and Empirical Disproof of Tabular Viability:** We provide systematic empirical counter-examples demonstrating why tabular models hit an insurmountable physical barrier:
   - *Scale Saturation:* Decision-tree leaf boundaries flatline on large industrial designs (144k cells) at a 92.5% relative error.
   - *“Bag-of-Gates” Topology Blindness:* Structural depth variations (e.g., 32-bit Ripple-Carry vs. Brent-Kung prefix tree adders) exhibit 30%–50% physical power divergence despite identical cell counts, producing identical tabular predictions.
   - *Dynamic Workload Blindness:* Flat features cannot observe runtime switching activity traces ($\alpha$).
3. **Static Graph Neural Network (GNN) Surrogate Formulation:** To overcome tabular topology blindness, we introduce our active Sprint 2 architecture: an unmapped Yosys Dataflow Graph (DFG) to PyTorch Geometric parser coupled with a multi-head Brody Dynamic Graph Attention (GATv2) surrogate with Global Attention Pooling (GAP) and multi-task power prediction.
4. **Reproducible Open-Source EDA Flow:** Ground truth power labels are established using an open-source toolchain (Yosys, OpenROAD, OpenSTA, and the Nangate45 45nm standard-cell library), ensuring complete academic reproducibility without proprietary NDA constraints.

---

## II. Related Work & Literature Positioning

| Framework | Year | Input Abstraction | Structural Rep. | Dynamic Activity | EDA Toolchain | Reported Metric |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **PRIMAL** | 2019 | Gate/RTL | Tabular / Flat | Cycle switching | Commercial (PrimeTime) | MAPE $\approx 10.2\%$ |
| **GRANNITE** | 2021 | Post-Synthesis Netlist | GNN | Toggle propagation | Commercial (Synopsys) | Gate $\alpha$ estimation |
| **MasterRTL** | 2024 | RTL AST / DFG | Self-Supervised GNN | Vectorless ($\alpha=0.1$) | OpenROAD / Yosys | Normalized Error $\approx 12\%$ |
| **VIRTUAL** | 2025 | Waveform + RTL | Transformer + GNN | Continuous VCD | Commercial tools | Area/Power $\approx 8.5\%$ |
| **DR-GNN** | 2025 | Word-Level DFG | Dynamic GNN | Multi-cycle traces | Commercial tools | MAPE $\approx 6.4\%$ |
| **Ours (Sprint 1–2)** | **2026** | **Unmapped RTL + DFG** | **Brody GATv2 + GAP** | **Vectorless / Verilator** | **100% Open (OpenSTA)** | **XGB: 14.08%, $\rho = 0.9808$** |

- *Classical Macro-Modeling (PRIMAL):* Discards connectivity topology, failing to model interconnect parasitics, spatial hotspots, or clock-tree network overheads.
- *Gate-Level Graph Neural Networks (GRANNITE):* Requires a fully synthesized gate-level netlist, forfeiting the pre-synthesis turn-around advantage because the multi-hour logic synthesis stage must still be executed.
- *RTL Operator Graphs (MasterRTL):* Operates primarily under vectorless default switching assumptions ($\alpha = 0.1$), failing to differentiate dynamic power fluctuations caused by shifting application workloads.
- *Commercial Tool Dependence:* State-of-the-art frameworks like VIRTUAL and DR-GNN rely strictly on proprietary commercial sign-off engines (Synopsys PrimeTime PX, Cadence Joules), preventing public academic verification. Furthermore, no prior study has mathematically and empirically decoupled the physical failure boundaries between tabular macro-feature models and topology-aware graph neural networks under a shared benchmark.

---

## III. Physical Problem Formulation

To construct a machine learning surrogate faithful to semiconductor physics, power dissipation must not be modeled as an arbitrary scalar:

$$P_{\text{total}} = P_{\text{switching}} + P_{\text{internal}} + P_{\text{leakage}}$$

### 1. Capacitive Switching Power ($P_{\text{switch}}$)
$$P_{\text{switch}} = \frac{1}{2} V_{DD}^2 f_{\text{clk}} \sum_{i \in \mathcal{N}} \alpha_i \cdot \left( C_{\text{wire},i} + \sum_{j \in \text{fanout}(i)} C_{\text{pin},j} \right)$$
where $V_{DD} = 1.05\,\text{V}$ (Nangate45), $f_{\text{clk}} = 1.0\,\text{GHz}$, and $\alpha_i \in [0, 1]$ is the signal toggle activity factor.

### 2. Cell Internal Dynamic Power ($P_{\text{internal}}$)
$$P_{\text{internal}} = V_{DD} f_{\text{clk}} \sum_{k \in \mathcal{V}_{\text{cells}}} \left( Q_{\text{sc},k}(slew_k, C_{L,k}) + E_{\text{int},k}(\alpha_{\text{in},k}) \right)$$
Captures transient short-circuit crowbar currents ($I_{\text{sc}}$) during input slew transitions and charging/discharging of intermediate nodes inside complex multi-transistor compound gates (AOI22, XOR2).

### 3. Static Leakage Power ($P_{\text{leakage}}$)
$$P_{\text{leakage}} = V_{DD} \sum_{k \in \mathcal{V}_{\text{cells}}} I_{\text{leak},k}$$
$$I_{\text{subthreshold}} = \mu_0 C_{\text{ox}} \frac{W}{L} v_t^2 (1 - e^{-V_{DS}/v_t}) \exp\left( \frac{V_{GS} - V_{th}}{n v_t} \right)$$
Governed by transistor channel width ($W$), threshold voltage ($V_{th}$), operating junction temperature ($85^\circ\text{C}$), and subthreshold slope.

*Physical Justification for Decoupling:* Aggressive clock gating drives dynamic switching activity ($\alpha \to 0$) and eliminates $P_{\text{switch}}$, yet leaves $P_{\text{leakage}}$ unchanged. Decoupled modeling ensures the neural surrogate learns distinct underlying physical scaling laws rather than an empirical artifact.

---

## IV. Tabular Baseline Benchmark (Sprint 2A Deliverable)

### A. Dataset Ingestion & Partitioning
We ingested 5,004 verified 45nm design instances from [CircuitNet 3.0](https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0). The dataset was partitioned into an 80/10/10 split with zero information leakage:
- **Training Set (80%):** 4,003 designs
- **Validation Set (10%):** 500 designs
- **Held-Out Test Set (10%):** 501 designs
All continuous features were scaled using Robust Interquartile Range (IQR) normalization: $x_{\text{scaled}} = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}$.

### B. Engineered 20 Physical Macro-Features
1. **Structural Counts (4):** $N_{\text{total}}$, $N_{\text{comb}}$, $N_{\text{seq}}$, $N_{\text{inv}}$.
2. **Fanout Dynamics (4):** $\text{FO}_{\text{max}}$, $\mu_{\text{FO}}$, $\sigma_{\text{FO}}$, High-fanout ratio ($\text{FO} \ge 10$).
3. **Interconnect & Routing (4):** Rent's wirelength estimate ($L_{\text{wire}} \propto N^p$), net density ($\rho_{\text{net}} = |\mathcal{E}|/\text{Area}$), aspect ratio, active cell area ($A_{\text{cell}}\,\mu\text{m}^2$).
4. **Timing & Glitch Proxies (4):** Maximum topological logic depth ($D_{\text{max}}$), average path depth, nominal clock period ($T_{\text{clk}} = 1.0\,\text{ns}$), average signal transition slew.
5. **Electrical Metadata (4):** Input pin capacitance sum ($\sum C_{\text{in}}$), capacitive load drive proxy, average pin density, static leakage per gate multiplier.

### C. Empirical Leaderboard Results (501 Test Designs)

| Model Architecture | Input Representation | MAPE (%) | MAE (mW) | RMSE (mW) | Spearman Rank $\rho$ | Pearson $r$ | Inference Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Analytical Heuristic** | Linear Capacitance ($k \cdot N$) | 37.30% | 4.58 mW | 11.81 mW | 0.8914 | 0.8655 | $< 0.001\,\text{ms}$ |
| **Ridge Regression ($L_2$)** | Macro-Features (Linear) | 48.10% | 3.95 mW | 10.17 mW | 0.9261 | 0.9003 | $< 0.01\,\text{ms}$ |
| **Random Forest** | Macro-Features (Ensemble) | 13.88% | 1.85 mW | 7.33 mW | 0.9794 | 0.9498 | $0.03\,\text{ms}$ |
| **XGBoost (Champion)** | **Macro-Features (GBDT)** | **14.08%** | **1.74 mW** | **6.83 mW** | **0.9808** | **0.9571** | $\mathbf{< 0.01\,\text{ms}}$ |

---

## V. Physical Failure Modes of Tabular Models

Despite impressive test numbers on the standard distribution, rigorous stress testing reveals critical physical failure modes:

### 1. Scale Extrapolation Saturation
Decision trees partition feature space into orthogonal hyperplanes: $\hat{P}(\mathbf{x}) = \sum_{l=1}^L w_l \cdot \mathbb{I}(\mathbf{x} \in \mathcal{R}_l)$. As a consequence, predictions are fundamentally bounded by the maximum leaf weight observed during training:

```
Extrapolation Stress Test (14.4k to 144k Cells):
• Base Design (14,400 cells): True P = 196.2 mW ──► XGBoost: 146.1 mW
• 10x Scaled Circuit (144,000 cells): Expected True P ≈ 1,962.0 mW
• XGBoost Prediction at 144,000 cells: 146.4 mW (FLATLINE)
• Observed Relative Extrapolation Error: 92.5%
```

### 2. "Bag-of-Gates" Topology Blindness
Tabular models aggregate components into global counts, completely losing connectivity graphs. We prove this via the **32-bit Addition Counter-Example**:

| Metric | 32-bit Ripple-Carry Adder | 32-bit Brent-Kung Tree Adder |
| :--- | :---: | :---: |
| Full-Adder Cell Count | 32 cells | 32 cells |
| Bitwidth | 32 bits | 32 bits |
| Logic Depth ($D_{\text{max}}$) | **32 gates** | **5 gates** |
| Glitch / Hazard Transitions | Extremely High ($\mathcal{O}(N)$) | Minimal ($\mathcal{O}(\log N)$) |
| True Physical Dynamic Power | **1.45 mW** | **0.98 mW** |
| **XGBoost Prediction** | **1.18 mW** | **1.18 mW** |
| **Tabular Error** | **Blind (0% difference)** | **Blind (0% difference)** |

### 3. Dynamic Workload Blindness
Tabular features do not observe runtime switching traces ($\alpha$), predicting identical power whether an accelerator core is clock-gated (dormant) or running full-utilization SIMD stress patterns.

---

## VI. Proposed Static Graph Neural Surrogate (Increment 2)

To resolve topology blindness and scale saturation, Sprint 2 introduces the Static Graph Neural Network surrogate:

```
[Unmapped Verilog RTL] 
       │ Yosys Elaboration (proc; opt; write_json)
       ▼
[Dataflow Graph (DFG)] ──► PyG Data(x, edge_index, edge_attr, y)
       │
       ├─ Node Tensor x ∈ ℝ²² (Operator one-hot, bitwidth, fan-in/out, depth, sequential flag, α=0.1)
       ├─ Edge Tensor e ∈ ℝ³ (Net width, wire category: data/clock/control, toggle rate)
       │
       ▼
[Brody Dynamic Attention GATv2 Layers (3 Heads, 4 Layers)]
       │ Incorporates edge attributes: α_uv = softmax(LeakyReLU(W_1 h_u + W_2 h_v + W_e e_uv))
       ▼
[Global Attention Pooling (GAP)]
       │ Pools node embeddings into graph vector g ∈ ℝ⁶⁴ without diluting spatial hotspots
       ▼
[Multi-Task Regression Head]
       │ W_out g + b_out
       ▼
[Decoupled Power Predictions: P_switch, P_int, P_leak]
```

### Model Zoo Comparison
1. **GCN Baseline (`EXP-005`):** Standard first-order spectral convolution.
2. **GraphSAGE Baseline (`EXP-006`):** Inductive neighborhood sampling and max-pooling aggregation.
3. **Brody GATv2 Champion (`EXP-007`):** Universal dynamic attention capable of assigning high attention weights to high-capacitance bus drivers and deep carry chains, directly breaking the bag-of-gates ceiling.

---

## VII. Benchmark Suite & Simulation Infrastructure

To bridge into Sprint 3 (Dynamic Activity-Aware Surrogate), we have curated a portfolio of 10 open-source digital benchmark cores:
1. **PicoRV32:** 3-stage RV32IMC processor core.
2. **Ibex:** 2-stage RV32IMC embedded core.
3. **AES-128:** Cryptographic Rijndael block cipher.
4. **SHA-256:** Cryptographic Merkle-Damgård hashing engine.
5. **FIR Filter:** 16-tap transposed digital filter.
6. **Wallace Multiplier:** 32-bit carry-save multiplication tree.
7. **ALU-64:** Parameterized 64-bit arithmetic logic unit.
8. **Barrel Shifter:** 32-bit logarithmic data crossbar.
9. **UART Controller:** 16550-compatible serial interface.
10. **SPI Master:** Synchronous serial peripheral interface.

Each core is simulated in **Verilator 5.0+** across 15–20 stimulus workloads over 50,000 clock cycles. Streaming VCD parsers extract exact signal toggle rates ($\alpha_i$) and static probabilities ($P_{1,i}$). Golden power labels are extracted via **OpenSTA** on Nangate45 at $1.05\,\text{V}$, $85^\circ\text{C}$.

---

## VIII. Conclusion & Sprint Roadmap

| Milestone | Scope & Deliverables | Target Output | Status |
| :--- | :--- | :--- | :---: |
| **Sprint 1 (Delivered)** | Architecture, Formulation, Roadmap & 45nm Scope | 13-slide deck (`new ppt.pdf`) & report | ✅ Completed |
| **Sprint 2A (Delivered)** | CircuitNet Ingestion, 20 Macro-Features, 4 Baselines & Failure Proofs | XGBoost: 14.08% MAPE, $\rho = 0.9808$ | ✅ Completed |
| **Sprint 2B (Active)** | Yosys DFG $\to$ PyG Parser, Brody GATv2 Static GNN & Topology Validation | MAPE $\sim 20\text{–}25\%$, $\rho \ge 0.84$ | 🟡 Active |
| **Sprint 3 (Upcoming)** | Dynamic Verilator Activity Traces ($\alpha_i$), Multi-Task Heads & LODO | MAPE $\le 15\%$, $\rho \ge 0.90$, Speedup $\ge 30\times$ | ⚪ Upcoming |

---

### References
1. J. M. Rabaey, A. Chandrakasan, and B. Nikolić, *Digital Integrated Circuits: A Design Perspective*, 2nd ed. Upper Saddle River, NJ, USA: Pearson Prentice Hall, 2003.
2. SKLP-EDA-LAB, "CircuitNet3.0: An open-source dataset for machine learning applications in VLSI CAD," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, Benchmark Track, 2026.
3. Si2 and Synopsys, "Nangate 45nm open cell library," Silvaco Inc., 2011. [Online]. Available: https://si2.org/open-cell-library/
4. Y. Zhou et al., "PRIMAL: Power inference machine learning for early design space exploration," in *Proc. IEEE/ACM Design Autom. Conf. (DAC)*, Las Vegas, NV, USA, 2019, pp. 1–6.
5. Z. Zhang et al., "GRANNITE: Graph neural network inference for transferrable power estimation," in *Proc. IEEE/ACM Design Autom. Conf. (DAC)*, San Francisco, CA, USA, 2021, pp. 343–348.
6. Z. Wang et al., "MasterRTL: Self-supervised pre-training for RTL representation learning and PPA inference," in *Proc. IEEE/ACM Int. Conf. Comput.-Aided Design (ICCAD)*, San Francisco, CA, USA, 2023, pp. 1–9.
7. L. Chen et al., "VIRTUAL: Dynamic waveform-aware Transformer for pre-synthesis power prediction," in *Proc. Design, Autom. Test Eur. Conf. (DATE)*, Dresden, Germany, 2025.
8. H. Kim et al., "DR-GNN: Dynamic RTL graph neural network for fast cycle-accurate power modelling," *IEEE Trans. Very Large Scale Integr. (VLSI) Syst.*, vol. 33, no. 1, pp. 112–125, Jan. 2025.
9. S. Brody, U. Alon, and E. Yahav, "How attentive are graph attention networks?" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.
10. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph attention networks," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.
