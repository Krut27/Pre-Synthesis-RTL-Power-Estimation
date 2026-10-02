# Technical Specification: Pre-Synthesis RTL Power Estimation

## 1. Problem Formulation

The goal of this system is to predict post-synthesis dynamic and static power directly from Register-Transfer Level (RTL) representations and fast simulation activity, bypassing gate-level logic synthesis, physical placement, and sign-off timing/power simulation.

### 1.1 Mathematical Framing
Given:
- A digital circuit behavioral description at the RTL level: $\mathcal{C}_{\text{RTL}}$
- A runtime input stimulus sequence / workload: $\mathcal{W} = \{\mathbf{w}_1, \mathbf{w}_2, \dots, \mathbf{w}_T\}$ executed over $T$ clock cycles

Learn a parameterized mapping:
$$f_\theta: (\mathcal{C}_{\text{RTL}}, \mathcal{W}) \longrightarrow \mathbf{\hat{P}} = \begin{bmatrix} \hat{P}_{\text{switching}} \\ \hat{P}_{\text{internal}} \\ \hat{P}_{\text{leakage}} \end{bmatrix} \in \mathbb{R}^3_{\ge 0}$$

such that:
1. **Prediction Error is minimized:**
   $$\text{MAPE}(\mathbf{\hat{P}}, \mathbf{P}_{\text{signoff}}) \le 15\%$$
2. **Ranking Order is preserved across design variants:**
   $$\text{Spearman's } \rho(\mathbf{\hat{P}}_{\text{total}}, \mathbf{P}_{\text{total, signoff}}) \ge 0.90$$
3. **Turnaround Time is reduced by an order of magnitude:**
   $$\text{Speedup} = \frac{T_{\text{Synthesis}} + T_{\text{P\&R}} + T_{\text{Signoff\_STA}}}{T_{\text{RTL\_Elaboration}} + T_{\text{Verilator\_Sim}} + T_{\text{Model\_Inference}}} \ge 30\times$$

---

## 2. Feature Engineering & Representations

The framework processes circuit data at two granularities: **Macro-Tabular Features** (for rapid baseline screening) and **Activity-Annotated Graph Tensors** (for structural deep learning).

---

### 2.1 Tabular Macro-Features (Increment 1)
Extracted directly from unmapped/synthesized netlist metadata (`feature.json` in CircuitNet 3.0 or Yosys `proc; opt; write_json` AST summaries). Total feature vector dimensionality: $\mathbf{x}_{\text{tabular}} \in \mathbb{R}^{20}$.

| Feature Index | Feature Name | Data Type | Physical / Architectural Significance |
| :---: | :--- | :---: | :--- |
| 1 | `total_cells` | Integer | Total instance/gate count; proxy for physical silicon area. |
| 2 | `count_dff` | Integer | Flip-flop count; governs sequential clock-tree dynamic power. |
| 3 | `count_inv` | Integer | Inverter count; reflects signal buffering and negation paths. |
| 4 | `count_buf` | Integer | High-drive buffer count; indicates heavy capacitive driving lines. |
| 5 | `count_nand` | Integer | Universal logic primitive density (dominant in CMOS standard cells). |
| 6 | `count_and` | Integer | Static masking and control-decode logic count. |
| 7 | `count_nor` | Integer | Complementary logic gate count. |
| 8 | `count_or` | Integer | Multi-input OR reduction networks. |
| 9 | `count_xor` | Integer | Parity and arithmetic carry logic count; high internal power. |
| 10 | `count_mux` | Integer | Data steering multiplexer count; indicates datapath branch density. |
| 11 | `count_aoi_oai` | Integer | Complex And-Or-Invert / Or-And-Invert compound cells. |
| 12 | `count_adder` | Integer | Full/half-adder cells; core arithmetic entropy drivers. |
| 13 | `count_other` | Integer | Specialized cells (clock-gaters, scan FFs, latches). |
| 14 | `ratio_seq_to_comb` | Float | $\frac{N_{\text{DFF}}}{\max(1, N_{\text{cells}} - N_{\text{DFF}})}$; distinguishes control FSMs from datapaths. |
| 15 | `mean_drive_strength`| Float | Average transistor width multiplier ($X1, X2, X4, \dots$). |
| 16 | `max_drive_strength` | Float | Maximum cell drive strength; points to heavy clock or reset drivers. |
| 17 | `mean_fanout` | Float | Mean downstream pin load per net; correlates with routing capacitance. |
| 18 | `max_fanout` | Float | Worst-case net fanout; high-capacitance switching bottleneck. |
| 19 | `sum_fanout` | Float | Total pin connectivity sum; proxy for total wire parasitics. |
| 20 | `is_augmented` | Binary | Dataset provenance flag ($0 = \text{base}$, $1 = \text{AST-mutated}$). |

---

### 2.2 Graph Node Features (Increments 2 & 3)
In the graph representation $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, each node $v \in \mathcal{V}$ corresponds to a word-level or gate-level RTL operator extracted by Yosys. Node feature vector: $\mathbf{x}_v \in \mathbb{R}^{20}$.

| Dimension | Attribute | Encoding | Formula / Source |
| :---: | :--- | :---: | :--- |
| $[0 : 13]$ | `op_type` | One-Hot (14-dim) | ADD, SUB, MUL, DIV, MUX, AND, OR, XOR, NOT, DFF, DFFE, ADFF, BUF, OTHER. |
| 14 | `bitwidth` | Float | Output port bus width normalized by max design width: $\frac{W_v}{64.0}$. |
| 15 | `fanin_degree` | Float | Number of incoming data/control edges: $\text{deg}^-(v)$. |
| 16 | `fanout_degree` | Float | Number of outgoing driven nets: $\log_2(1 + \text{deg}^+(v))$. |
| 17 | `is_sequential` | Binary | $1$ if node contains state storage (DFF, memory), $0$ if combinational. |
| 18 | `has_clock_enable` | Binary | $1$ if cell possesses conditional clock/enable gating ($DFFE$). |
| 19 | `toggle_rate` ($\alpha_v$) | Float | Dynamic transition rate from Verilator simulation: $\frac{\text{Transitions}}{2 \times T_{\text{cycles}}}$. *(Defaults to $0.1$ in Increment 2)*. |
| 20 | `static_prob` ($P_{1,v}$) | Float | Fraction of cycles signal is HIGH: $\frac{\sum_{t=1}^T \mathbb{I}(s_v(t) == 1)}{T_{\text{cycles}}}$. *(Defaults to $0.5$ in Increment 2)*. |

---

### 2.3 Graph Edge Features (Increments 2 & 3)
Each directed edge $e_{uv} \in \mathcal{E}$ represents a connecting dataflow or control net from driving node $u$ to sink node $v$. Edge feature vector: $\mathbf{e}_{uv} \in \mathbb{R}^3$.

| Dimension | Attribute | Encoding | Physical Significance |
| :---: | :--- | :---: | :--- |
| 1 | `net_bitwidth` | Integer / Float | Bus width of the connecting wire ($\frac{W_{uv}}{64.0}$). |
| 2 | `crosses_reg_boundary` | Binary | $1$ if edge crosses sequential register boundary, $0$ if combinational net. |
| 3 | `net_toggle_rate` ($\alpha_{uv}$) | Float | Actual cycle-accurate toggle rate of the connecting net. |

---

### 2.4 Dynamic Activity Extraction from Verilator
1. **Compilation:** Verilog RTL is translated into optimized, cycle-accurate multithreaded C++ via:
   ```bash
   verilator --cc --trace --exe --build -Mdir obj_dir --top-module <top> <top>.v sim_main.cpp
   ```
2. **Execution & Trace:** Workload testbench runs for $T$ cycles ($10,000 \le T \le 50,000$) and streams transition records to a VCD or compact SAIF file.
3. **Signal Transition Metric:**
   $$\alpha_i = \frac{N_{\text{transitions}}(i)}{2 \times T} \in [0.0, 1.0]$$
4. **Static Duty-Cycle Metric:**
   $$P_{1,i} = \frac{T_{\text{HIGH}}(i)}{T} \in [0.0, 1.0]$$

---

## 3. Model Architectures & Specifications

---

### 3.1 Model 1: Analytical Physics Capacitance Baseline
A linear physics heuristic based on standard CMOS charging equations:

$$P_{\text{dynamic, est}} = \sum_{i \in \text{Signals}} \frac{1}{2} \cdot \alpha_i \cdot C_{\text{typ}} \cdot V_{DD}^2 \cdot f$$

* **Target PDK Parameters:** Nangate45 open standard-cell library.
  * Supply Voltage: $V_{DD} = 1.10\,\text{V}$ (or $1.05\,\text{V}$ TT corner).
  * Operating Frequency: $f = 1.0\,\text{GHz}$.
  * Typical Cell Output Capacitance: $C_{\text{typ}} \approx 1.5\text{–}2.5\,\text{fF}$.
* **Empirical Calibration:** Calibrated scalar factor $k = \frac{\mathbb{E}[P_{\text{signoff}}]}{\mathbb{E}[N_{\text{cells}}]}$.
* **Performance:** MAPE: **37.30%**, Spearman $\rho$: **0.8914**. Serves as the zero-ML lower bound.

---

### 3.2 Model 2: Ridge Regression Baseline
Regularized linear regression with an $L_2$ penalty to prevent collinearity blowup among correlated gate counts:

$$\min_{\mathbf{w}} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \alpha_{\text{reg}} \|\mathbf{w}\|_2^2$$

* **Hyperparameters:** $\alpha_{\text{reg}} = 1.0$, features standardized to zero mean and unit variance.
* **Performance:** MAPE: **48.10%**, Spearman $\rho$: **0.9261**.
* **Limitation:** Linear models fail to capture non-linear drive-strength and fanout load interactions.

---

### 3.3 Model 3: Random Forest Regressor
Ensemble of decorrelated decision trees using bagging:

* **Hyperparameters:**
  * `n_estimators`: 100 trees
  * `max_depth`: 12
  * `min_samples_split`: 2
  * `criterion`: Squared Error (MSE)
  * `n_jobs`: -1 (Parallel execution)
* **Performance:** MAPE: **13.88%**, Spearman $\rho$: **0.9794**, MAE: $1.85\,\text{mW}$.

---

### 3.4 Model 4: XGBoost Regressor (Increment 1 Deliverable)
Gradient-boosted decision tree ensemble minimizing second-order Taylor expansion of regularized objective:

$$\mathcal{L}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2} \lambda \sum_{j=1}^T w_j^2$$

* **Hyperparameters:**
  * `n_estimators`: 200 trees
  * `learning_rate` ($\eta$): 0.05
  * `max_depth`: 6
  * `subsample`: 0.8
  * `colsample_bytree`: 0.8
  * `reg_alpha` ($L_1$): 0.1
  * `reg_lambda` ($L_2$): 1.0
  * `objective`: `reg:squarederror`
* **Performance on 501 Held-Out Test Designs:**
  * **MAPE:** **14.08%**
  * **Spearman Rank Correlation ($\rho$):** **0.9808**
  * **Pearson Correlation ($r$):** **0.9571**
  * **Mean Absolute Error (MAE):** **1.7425 mW**
  * **Inference Latency:** **$< 0.01\,\text{ms}$** per design.

---

### 3.5 Model 5: Activity-Annotated GATv2 Neural Surrogate (AAGPP)
The proposed primary deep learning architecture implemented in PyTorch Geometric (PyG).

```
Input Graph G = (V, E)
Node Features: x_v ∈ ℝ²⁰  |  Edge Features: e_uv ∈ ℝ³
  │
  ▼
Linear Projection + BatchNorm1d (ℝ²⁰ ──► ℝ⁶⁴) + ReLU
  │
  ▼
GATv2Conv Layer 1 (64 ──► 64, heads=4, concat=True, edge_dim=3) ──► ℝ²⁵⁶ + Dropout(0.2)
  │
  ▼ (Residual Connection)
GATv2Conv Layer 2 (256 ──► 64, heads=4, concat=True, edge_dim=3) ──► ℝ²⁵⁶ + Dropout(0.2)
  │
  ▼
GATv2Conv Layer 3 (256 ──► 64, heads=1, concat=False, edge_dim=3) ──► ℝ⁶⁴ + Dropout(0.1)
  │
  ▼
Global Attention Pooling (Learned Gate: ℝ⁶⁴ ──► ℝ¹) ──► Graph Vector g ∈ ℝ⁶⁴
  │
  ▼
Multi-Task Decoupled MLP Regression Head:
  Linear(64 ──► 128) ──► ReLU ──► Dropout(0.2)
  Linear(128 ──► 64) ──► ReLU
  Linear(64 ──► 3)   ──► Output: [P_switching, P_internal, P_leakage]
```

#### Detailed Layer Specifications

1. **Input Embedding:**
   $$\mathbf{h}_v^{(0)} = \text{ReLU}\left(\text{BatchNorm}\left(\mathbf{W}_{\text{in}} \mathbf{x}_v + \mathbf{b}_{\text{in}}\right)\right), \quad \mathbf{W}_{\text{in}} \in \mathbb{R}^{64 \times 20}$$

2. **GATv2 Dynamic Attention Layer:**
   Unlike original GAT (which uses static rank-1 attention), GATv2 applies non-linear projection *after* concatenation, allowing query and key to interact dynamically:
   $$e_{ij} = \mathbf{a}^T \text{LeakyReLU}\left(\mathbf{W}_1 \mathbf{h}_i + \mathbf{W}_2 \mathbf{h}_j + \mathbf{W}_e \mathbf{e}_{ij}\right)$$
   $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i)} \exp(e_{ik})}$$
   $$\mathbf{h}_i^{(l+1)} = \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij} \mathbf{W}_v \mathbf{h}_j^{(l)}\right)$$

3. **Global Attention Pooling:**
   Instead of simple mean/sum pooling, a learned neural gating function computes soft selection weights over all nodes:
   $$\mathbf{s}_v = \sigma\left(\mathbf{w}_{\text{gate}}^T \mathbf{h}_v^{(L)} + b_{\text{gate}}\right)$$
   $$\mathbf{g} = \sum_{v \in \mathcal{V}} \mathbf{s}_v \odot \mathbf{h}_v^{(L)} \in \mathbb{R}^{64}$$

4. **Multi-Task Decoupled Output Head:**
   $$\mathbf{\hat{P}} = \begin{bmatrix} \hat{P}_{\text{switching}} \\ \hat{P}_{\text{internal}} \\ \hat{P}_{\text{leakage}} \end{bmatrix} = \text{Linear}_{64 \to 3}\left(\text{MLP}(\mathbf{g})\right)$$

---

## 4. Optimization & Loss Formulation

To ensure the model achieves both **low relative percentage error** on varied circuit scales and **strict rank-ordering preservation** for architectural exploration, we use a hybrid multi-task loss.

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MAPE}} + \lambda \cdot \mathcal{L}_{\text{ranking}}$$

### 4.1 Component-Weighted Relative Error Loss
$$\mathcal{L}_{\text{MAPE}} = \sum_{k \in \{\text{switch, int, leak}\}} w_k \cdot \frac{1}{B} \sum_{i=1}^B \frac{|\hat{P}_{i,k} - P_{i,k}|}{P_{i,k} + \epsilon}$$
- Default weights: $w_{\text{switch}} = 0.4$, $w_{\text{internal}} = 0.4$, $w_{\text{leakage}} = 0.2$.
- Numerical stability: $\epsilon = 1\times 10^{-4}\,\text{mW}$.

### 4.2 Pairwise Margin-Ranking Loss
For all pairs of designs $(i, j)$ in a training mini-batch where ground-truth total power $P_i^{\text{total}} > P_j^{\text{total}}$:

$$\mathcal{L}_{\text{ranking}} = \frac{1}{M} \sum_{i=1}^B \sum_{j=1}^B \mathbb{I}\left(P_i^{\text{total}} > P_j^{\text{total}}\right) \cdot \max\left(0, \gamma - (\hat{P}_i^{\text{total}} - \hat{P}_j^{\text{total}})\right)$$

- Margin parameter: $\gamma = 0.05 \times \text{std}(\mathbf{P}^{\text{total}})$.
- Weighting coefficient: $\lambda = 0.5$.
- Enforces that higher-power variants are strictly separated in latent space from lower-power variants.

---

## 5. Dataset & Ground-Truth Generation Specifications

---

### 5.1 Primary Ingested Dataset: CircuitNet 3.0
- **Source:** `SKLP-EDA-LAB/CircuitNet3.0` (ICLR 2026).
- **Scale:** 8,659 open-source RTL source designs expanded to 15,863 instances via syntax-tree mutation.
- **Technology Library:** Industrial 45nm Planar CMOS standard-cell library (`gsclib45nm`).
- **Operating Corner:** Typical-Typical (TT), $V_{DD} = 1.05\,\text{V}$, Temperature $T = 85^\circ\text{C}$, Target Clock $f = 1.0\,\text{GHz}$.
- **Processed Split Summary:**
  - Total Clean Validated Designs: **5,004 instances**
  - Training Partition (`train.csv`): **4,003 designs (80%)**
  - Validation Partition (`val.csv`): **500 designs (10%)**
  - Held-out Test Partition (`test.csv`): **501 designs (10%)**
- **Target Distribution (Total Power):**
  - Minimum: $0.2424\,\text{mW}$
  - 25th Percentile: $3.6728\,\text{mW}$
  - Median (50th): $6.5751\,\text{mW}$
  - Mean: $15.5464\,\text{mW}$
  - 75th Percentile: $13.1006\,\text{mW}$
  - Maximum: $218.5857\,\text{mW}$
  - Standard Deviation: $25.7546\,\text{mW}$

---

### 5.2 Custom Evaluation Benchmark Suite (~165 Workload Pairs)
Designed for Leave-One-Design-Out (LODO) cross-validation and dynamic vector-awareness ablation:

| Hardware Module | Architecture Type | Source Repo | Workload Stimuli Generated |
| :--- | :--- | :--- | :---: |
| **PicoRV32** | 32-bit RISC-V RV32IMC | Clifford Wolf | 30 assembly/C traces (Dhrystone, CoreMark, sorting, NOPs) |
| **Ibex Core** | 32-bit 2-stage RISC-V | lowRISC | 25 real firmware & hazard/pipeline stall workloads |
| **RISC-V ALU** | 32-bit Arithmetic/Logic | PicoRV32 submodule | 20 corner-case and randomized arithmetic vectors |
| **Wallace Multiplier** | 32×32-bit tree multiplier | OpenCores | 15 varying bit-entropy operand streams |
| **AES-128 Engine** | Cryptographic block cipher | OpenCores | 15 continuous encryption cipher streams |
| **SHA-256 Hasher** | Cryptographic hash engine | OpenCores | 15 message digest streaming blocks |
| **FIR Filter** | 8-tap DSP filter | OpenCores | 15 audio/sinusoidal signal inputs |
| **UART Controller** | Serial communication | OpenCores | 10 packet transmission bursts and idle lines |
| **SPI Master** | Synchronous serial bus | OpenCores | 10 multi-slave data transfer patterns |
| **Barrel Shifter** | 32-bit combinational shifter | Custom Verilog | 10 logical/arithmetic shift permutations |

---

### 5.3 Sign-Off Ground-Truth EDA Toolchain
- **Logic Synthesis:** Yosys 0.38+ (`synth -top <top>; dfflibmap; abc -liberty nangate45.lib`).
- **Static Timing & Power Analysis:** OpenSTA (integrated with OpenROAD).
  - Power calculation mode: Vector-driven dynamic power analysis reading VCD switching traces.
  - Generates power categorized into $P_{\text{switching}}$, $P_{\text{internal}}$, and $P_{\text{leakage}}$.

---

## 6. Evaluation Protocol & Summary Table

### 6.1 Evaluation Metrics
1. **Mean Absolute Percentage Error (MAPE):**
   $$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^N \frac{|y_i - \hat{y}_i|}{y_i}$$
2. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i| \quad (\text{in mW})$$
3. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2} \quad (\text{in mW})$$
4. **Spearman Rank Correlation Coefficient ($\rho$):**
   $$\rho = 1 - \frac{6 \sum d_i^2}{N(N^2 - 1)}, \quad d_i = \text{rank}(y_i) - \text{rank}(\hat{y}_i)$$
5. **Kendall Rank Correlation Coefficient ($\tau$):**
   $$\tau = \frac{N_{\text{concordant}} - N_{\text{discordant}}}{\frac{1}{2} N (N - 1)}$$

---

### 6.2 Empirical Results Summary (501 Unseen Test Designs)

| Model Name | Stage | Input Representation | MAPE (%) | MAE (mW) | RMSE (mW) | Spearman Rank $\rho$ | Pearson $r$ | Inference Latency |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Analytical Physics Heuristic** | Baseline | Calibrated linear $k \cdot N_{\text{cells}}$ | 37.30% | 4.5778 mW | 11.8127 mW | 0.8914 | 0.8655 | $< 0.001\,\text{ms}$ |
| **2. Ridge Regression** | Baseline | 20 tabular macro-features ($L_2$) | 48.10% | 3.9513 mW | 10.1714 mW | 0.9261 | 0.9003 | $< 0.01\,\text{ms}$ |
| **3. Random Forest Regressor** | Baseline | 100 trees, depth 12 | 13.88% | 1.8464 mW | 7.3291 mW | 0.9794 | 0.9498 | $0.025\,\text{ms}$ |
| **4. XGBoost Regressor** | **Inc 1** | **200 trees, $\eta=0.05$, depth 6** | **14.08%** | **1.7425 mW** | **6.8296 mW** | **0.9808** | **0.9571** | **$0.010\,\text{ms}$** |
| *5. Static GATv2* | *Inc 2* | *Yosys unmapped DFG (vectorless)* | *Target: ~20%* | *TBD* | *TBD* | *Target: ≥0.84* | *TBD* | *~5.0 ms* |
| *6. Dynamic AAGPP* | *Inc 3* | *DFG + Verilator VCD + Rank Loss* | *Target: ≤15%* | *TBD* | *TBD* | *Target: ≥0.90* | *TBD* | *~10.0 ms* |
