# 🎙️ Sprint 1 Presentation Speech Script & Dialogues
## Pre-Synthesis RTL Power Estimation via Graph Neural Networks & Switching Traces
**Course:** ML for EE — EEE G513 | **Sprint 1 Review**  
**Team Members:** Harsh Shah · Krutiksinh Rana · Badal Sardana  
**Target Duration:** ~8–10 Minutes Total (~40–50 seconds per slide)

---

### 👥 Recommended Speaker Breakdown
* **Speaker 1 (Krutiksinh Rana):** Slides 1 – 4 *(Introduction, Problem Statement, Scope, Approach)*
* **Speaker 2 (Badal Sardana):** Slides 5 – 7 *(3 Increments, Model Architecture, Dataset Strategy)*
* **Speaker 3 (Harsh Shah):** Slides 8 – 13 *(Prior Art, Key Differentiators, Metrics, Work Split, Timeline, Q&A)*

*(Note: If one person is presenting the entire deck, simply read all sections continuously.)*

---

## 📑 Slide-by-Slide Complete Dialogue

### 🔷 Slide 1: Title Slide
* **Visual:** Project Title, Course Badge (EEE G513), Team Names, Subtitle.
* **Speaker:** Speaker 1
* **Duration:** ~30 seconds

> "Good morning, Professor and peers. Today, our team—Harsh Shah, Badal Sardana, and myself, Krutiksinh Rana—is presenting our Sprint 1 progress on **Pre-Synthesis RTL Power Estimation**.
>
> In digital chip design, power analysis is one of the most expensive steps in the electronic design automation flow. Our project builds a lightweight machine learning surrogate that fuses unmapped RTL circuit structure with cycle-accurate simulation traces to predict post-synthesis dynamic and leakage power in milliseconds—allowing chip architects to explore dozens of design alternatives without waiting hours for logic synthesis."

---

### 🔷 Slide 2: The Problem — Power Numbers Arrive Too Late
* **Visual:** Traditional EDA pipeline (minutes $\to$ hours), 1–5 hrs callout, architectural trade-off questions.
* **Speaker:** Speaker 1
* **Duration:** ~45 seconds

> "To understand why this is a critical problem, look at the traditional design cycle on this slide.
>
> In VLSI design, roughly 80% of all power optimization happens right at the architectural and RTL stage. Designers must constantly answer fundamental microarchitectural questions:
> * *Should we pipeline this multiplier or keep it single-cycle?*
> * *Is a 16-bit vs. 32-bit datapath worth the dynamic power tradeoff?*
> * *Does inserting clock gating on this sub-module actually save more power than the gate overhead it introduces?*
>
> But to get a trustworthy power report, the RTL code must be pushed through logic synthesis, place-and-route, and gate-level power simulation. That takes between **1 to 5+ hours for a single design point**.
>
> Because feedback takes hours, designers can only afford to test two or three configurations. The vast majority of power-efficient options never get checked, and power-hungry designs escape into the final silicon. Our goal is to collapse this multi-hour loop down to seconds."

---

### 🔷 Slide 3: Our Goal and Scope
* **Visual:** Input/Output transformation, In Scope vs. Out of Scope cards.
* **Speaker:** Speaker 1
* **Duration:** ~45 seconds

> "Here is our exact problem formulation and operational boundary.
>
> As shown at the top, our model takes two lightweight inputs: the unmapped Verilog RTL code, and a quick cycle-accurate simulation trace from Verilator. From that, our GATv2 model predicts three physical power metrics in milliseconds: capacitive switching power, cell internal power, and static leakage.
>
> **In scope:** We target digital building blocks spanning arithmetic units, cryptographic accelerators like AES and SHA, peripherals like UART and SPI, and full 32-bit RISC-V processor cores. Our target standard-cell library is the open-source **45nm Nangate45 PDK**. Our objective is twofold: instantly reject designs that violate power budgets, and achieve a high rank correlation ($\rho \ge 0.90$) so the designer always knows which architectural variant is more power-efficient.
>
> **Out of scope:** We are not replacing golden sign-off tools like PrimeTime for final tape-out sign-off, nor do we model detailed post-route wire parasitics. This is strictly a fast pre-synthesis exploration tool."

---

### 🔷 Slide 4: Our Approach — The Dual-Modality Pipeline
* **Visual:** Verilog RTL branching into Verilator (activity), Yosys (graph), and OpenSTA (offline labels) $\to$ GATv2 $\to$ Power decomposition.
* **Speaker:** Speaker 1
* **Duration:** ~50 seconds

> "This slide illustrates our system architecture and how we achieve our speedup.
>
> When a designer submits an RTL file, we never run logic synthesis. Instead, we take two fast paths:
> 1. **Structural Path:** Yosys elaborates the RTL into an operator-level dataflow graph in milliseconds, mapping arithmetic, multiplexers, and registers as graph nodes and dataflow nets as edges.
> 2. **Dynamic Path:** In parallel, Verilator compiles the Verilog into C++ and simulates thousands of cycles in less than a second, recording real signal toggle rates ($\alpha$) and static probabilities ($P_1$).
>
> We fuse these two: each operator node in the graph is annotated with its real switching entropy. This activity-annotated graph is passed into our GATv2 graph neural network, which predicts dynamic and leakage power in five milliseconds.
>
> Notice the bottom branch: Yosys synthesis and OpenSTA are used **strictly offline during training** to generate ground-truth labels. During actual deployment, that bottom path is completely bypassed, delivering a 30 to 50 times speedup."
>
> *(Handover cue: 'Now, Badal will walk us through our incremental development roadmap and model architecture.')*

---

### 🔷 Slide 5: Built in 3 Increments
* **Visual:** 3 Milestone Cards: Tabular Baseline $\to$ Static Graph GNN $\to$ Activity-Aware GATv2.
* **Speaker:** Speaker 2
* **Duration:** ~50 seconds

> "Thank you, Krutik. To eliminate project risk and verify our engineering hypotheses systematically, we structured the framework into three incremental milestones.
>
> **Increment 1** is our baseline. It uses flat summary counts of flip-flops, multiplexers, and logic depth without any simulation. It sets the baseline floor to beat. While our initial course target was around 30 to 35% error, **we are pleased to report that for this Sprint 1 milestone, we have already trained our Increment 1 XGBoost baseline on 5,004 CircuitNet designs, achieving an empirical 14.08% MAPE and a 0.98 rank correlation**, beating our initial target.
>
> **Increment 2**, which is our active focus for Sprint 2, transitions from flat tables to graph neural networks operating on unmapped Yosys dataflow graphs. This proves that structural circuit topology, fanout cones, and logic depth improve generalization across unseen microarchitectures.
>
> **Increment 3** is our primary research contribution. Here, we inject real cycle-accurate switching traces from Verilator into the graph nodes. This allows our activity-aware model to achieve sub-15% error and 0.90 rank fidelity on running dynamic workloads."

---

### 🔷 Slide 6: GATv2 as the Main Model
* **Visual:** 3 Why GATv2 pillars (left), Neural Network stack with layers/dimensions (right), Composite Loss (bottom).
* **Speaker:** Speaker 2
* **Duration:** ~50 seconds

> "Slide 6 details our choice of neural architecture. Why GATv2 instead of a standard GCN or original GAT?
>
> In digital hardware, connected gates are physically unequal. A 64-bit multiplier bus switching at 50% frequency dissipates orders of magnitude more power than an idle control flag. A standard GCN applies uniform averaging across neighbors, which washes out that critical difference.
>
> GATv2 solves this through dynamic multi-head attention. Unlike original GAT, which computes static attention rankings regardless of query state, **GATv2 computes dynamic attention conditioned on both the driving and receiving operator**. It learns to identify physical 'hot paths' where high switching frequency feeds into deep logic cones.
>
> On the right, you see our network stack: we embed node features, pass them through 3 multi-head GATv2 layers with residual skip connections, and pool the entire circuit into a design vector using learned global attention gating.
>
> At the bottom is our loss function: we optimize a multi-task MAPE loss combined with a **pairwise margin ranking loss**. This ensures the model not only predicts accurate power numbers, but strictly penalizes any inverted ranking between design variants."

---

### 🔷 Slide 7: The Dataset Strategy
* **Visual:** Public Dataset (CircuitNet 3.0) + Custom Portfolio (10 designs, 165 workloads chart).
* **Speaker:** Speaker 2
* **Duration:** ~45 seconds

> "Slide 7 outlines our data strategy. To ensure high generalization, we use a two-pronged dataset:
>
> First, on the left, is public pre-labelled data: we downloaded and processed **CircuitNet 3.0**, which provides 5,004 validated design instances in 45nm CMOS. We partitioned this into 4,003 training, 500 validation, and 501 held-out test designs to bootstrap our models.
>
> Second, on the right, is our custom contribution of **165 planned simulation workloads across 10 distinct hardware families**. 
>
> As shown on the chart:
> * The top bars represent full 32-bit RISC-V processor cores—**PicoRV32 and lowRISC Ibex**—evaluated on 25 to 30 real software benchmarks and firmware traces.
> * The middle bars cover high-entropy arithmetic and cryptographic blocks—including 64-bit **Wallace Multipliers, AES-128, and SHA-256**.
> * The bottom bars cover control-dominated peripherals like **UART and SPI**.
>
> Crucially, our evaluation is split strictly by design family, never by sample, ensuring the model is always evaluated on circuit topologies it has never seen."
>
> *(Handover cue: 'I will now hand over to Harsh to cover prior art, our key differentiators, and our execution roadmap.')*

---

### 🔷 Slide 8: Previous Works (Literature Survey)
* **Visual:** Chronological table: PRIMAL (2019), GRANNITE (2021), StructRTL (2024), VIRTUAL (2025), DR-GNN (2026).
* **Speaker:** Speaker 3
* **Duration:** ~45 seconds

> "Thank you, Badal. Looking at prior literature, early power estimation has evolved across three distinct waves:
>
> In 2019, **PRIMAL** introduced machine learning for RTL power using classical tree boosting and CNNs on simulated switching activity. However, it used flat feature vectors with zero circuit graph structure.
>
> In 2021, NVIDIA's **GRANNITE** proved that GNNs can propagate toggle rates through circuits, achieving an 18x speedup. But GRANNITE required a synthesized gate-level netlist first, defeating the purpose of pre-synthesis exploration.
>
> In 2024, frameworks like **MasterRTL and StructRTL** introduced operator-level control-dataflow graphs, but focused heavily on static structural metrics rather than dynamic activity.
>
> Finally, in 2025 and 2026, **VIRTUAL and DR-GNN** demonstrated that combining graph neural networks with dynamic simulation traces achieves state-of-the-art accuracy. However, both frameworks rely on closed, proprietary commercial EDA tools for ground-truth generation."

---

### 🔷 Slide 9: How Our Approach Is Different
* **Visual:** Feature comparison matrix (PRIMAL, VIRTUAL, DR-GNN vs. Ours), Core Research Question.
* **Speaker:** Speaker 3
* **Duration:** ~45 seconds

> "Slide 9 highlights our unique contribution in the comparison matrix:
>
> 1. **Complete Graph + Dynamic Activity Fusion:** Like VIRTUAL and DR-GNN, we leverage both topological dataflow graphs and real simulation switching activity.
> 2. **100% Free & Open-Source Stack:** While prior papers rely on commercial licenses like Synopsys PrimeTime or Cadence Voltus, our pipeline uses Yosys, Verilator, and OpenSTA on the open Nangate45 PDK, making our research completely reproducible by any academic lab.
> 3. **Direct Vectorless vs. Vectored Scientific Ablation:** This answers our central research question: *Exactly how much accuracy and ranking fidelity do you gain by injecting real cycle-accurate switching traces ($\alpha$) compared to the default assumption of $\alpha = 0.1$?* We will provide the first direct empirical answer to this question."

---

### 🔷 Slide 10: How Will We Measure Success
* **Visual:** 4 Metric Cards: Accuracy (MAPE/MAE), Ranking ($\rho/\tau$), Speedup ($30\times\text{–}45\times$), Generalisation (LODO).
* **Speaker:** Speaker 3
* **Duration:** ~40 seconds

> "To evaluate our tool honestly, we benchmark across four rigorous dimensions:
>
> 1. **Absolute Accuracy:** We measure Mean Absolute Percentage Error (MAPE) and MAE in microwatts against golden OpenSTA power reports.
> 2. **Ranking Fidelity:** We track Spearman's rho and Kendall's tau to guarantee that low-power microarchitectures are correctly ranked below high-power variants.
> 3. **Wall-Clock Speedup:** We measure the total time saved—comparing the full EDA synthesis and STA runtime against our fast elaboration, simulation, and GNN inference time, targeting a 30 to 45 times speedup.
> 4. **Generalization via LODO:** We use Leave-One-Design-Out cross-validation. We train on 9 design families and test on the 10th unseen design, guaranteeing that the model cannot simply memorize known topologies."

---

### 🔷 Slide 11: Work Distribution
* **Visual:** 3 Column Ownership Cards: Data & Graphs, EDA & Simulation, ML & Evaluation.
* **Speaker:** Speaker 3
* **Duration:** ~40 seconds

> "Our team responsibilities are cleanly divided along modular interface boundaries:
>
> * **Krutiksinh Rana leads Data & Graphs:** He owns the CircuitNet 3.0 preprocessing pipeline, the custom design portfolio curation, and writing the Yosys JSON to PyTorch Geometric graph parser.
> * **Harsh Shah leads EDA & Simulation:** I own setting up the OpenROAD and OpenSTA ground-truth synthesis flow on Nangate45, compiling Verilator C++ testbenches, and extracting streaming VCD toggle activity.
> * **Badal Sardana leads ML Modeling & Evaluation:** He owns implementing our baseline models, designing the PyG GATv2 architecture, formulating the pairwise ranking loss, and conducting the Leave-One-Design-Out ablation study."

---

### 🔷 Slide 12: Progress Plan & Checkpoints
* **Visual:** 6-Week Gantt Timeline with milestones marked from Wk 1 to Wk 6.
* **Speaker:** Speaker 3
* **Duration:** ~40 seconds

> "Here is our six-week execution roadmap:
>
> * **Week 1 (Toolchain Validation):** OpenSTA, Yosys, and Verilator were installed and validated on a reference ALU. *(Status: Completed)*
> * **Week 2 (Increment 1 Baseline):** We ingested 5,004 CircuitNet designs and delivered our trained XGBoost baseline, achieving 14.08% MAPE ahead of schedule. *(Status: Completed)*
> * **Week 3 (Increment 2 - Active):** We are currently building our Yosys graph extraction script and training our static graph GNN.
> * **Week 4 (Activity Extraction):** We will annotate graph nodes with Verilator toggle rates across our 10 custom designs.
> * **Week 5 (Increment 3):** We will evaluate the full activity-aware GATv2 model under Leave-One-Design-Out validation and construct the speedup Pareto frontier.
> * **Week 6 (Final Deliverables):** Compiling our final report, ablation figures, and publishing our reproducible GitHub repository."

---

### 🔷 Slide 13: Final Goal & Risk Register
* **Visual:** Key Target Metrics ($\le 15\%$ MAPE, $\ge 0.90\,\rho$, Seconds vs. Hours), 3 Risk Mitigation Cards.
* **Speaker:** Speaker 3
* **Duration:** ~45 seconds

> "In conclusion, our target deliverable is an early PPA estimation tool that delivers **sub-15% error, a 0.90 rank correlation, and evaluates designs in seconds instead of hours**.
>
> We have actively planned for our top three technical risks:
> 1. *Overfitting on small custom datasets:* Mitigated by pre-training on 5,000 CircuitNet graphs and using strong dropout and L2 regularization.
> 2. *Open-source RTL synthesis failures:* Mitigated by pre-screening all candidate Verilog blocks with Yosys syntax checks before adding them to our portfolio.
> 3. *Huge VCD simulation file sizes:* Mitigated by streaming activity parsing using `pyvcd` and compact SAIF formats over short simulation windows.
>
> All of our code, experiment logs, and dataset preprocessing scripts are tracked and publicly available on our GitHub repository. 
>
> Thank you for your time, and we welcome any questions!"

---

## 🎯 Quick Q&A Defense Cheat-Sheet (For Tough Professor Questions)

| Likely Professor Question | Winning 1-Sentence Answer |
| :--- | :--- |
| **Q1: Why not just use gate-level simulation if you want dynamic power?** | *"Gate-level simulation takes hours because it simulates millions of individual NAND/NOR gates, whereas Verilator compiles behavioral C++ and simulates tens of thousands of cycles in less than two seconds."* |
| **Q2: Why do you need GATv2 if your XGBoost baseline already got 14% error?** | *"XGBoost only achieved 14% on static, vectorless benchmarks. If you run an idle loop versus an AES encryption workload on the same processor, XGBoost predicts identical power because cell counts don't change—only a dynamic graph model can track workload shifts."* |
| **Q3: What happens if a design has clock gating?** | *"Clock gating is captured directly in our graph representation: gating cells are tagged as `$dffe` with enable pins, and their downstream toggle rates ($\alpha$) drop to near zero in the Verilator simulation trace, correctly predicting power reduction."* |
| **Q4: How does your model generalize to a completely new circuit it has never seen?** | *"By training on word-level operator abstractions—like adders, multiplexers, and logic depth—rather than memorizing netlists, and evaluating strictly under Leave-One-Design-Out validation."* |
