# Dataset & Benchmark Master Guide: Pre-Synthesis RTL Power Estimation

**Course:** EEE G513 / Machine Learning in Electronics Engineering  
**Project:** Pre-Synthesis RTL Power Estimation in 45nm Nangate45 CMOS  
**Scope:** Complete Data Provenance, Directory Schemas, Acquisition Commands, and Offline Fallbacks

---

## 1. Executive Summary

This repository evaluates pre-synthesis RTL power estimation across **7 distinct benchmark suites** totaling **3,044 unique circuits**. 

If you are cloning this repository on a new machine or if the raw multi-gigabyte files are missing, **you do not need to download gigabytes of raw data to run the models**. The clean, pre-extracted tabular features and synthesized netlists are already pre-packaged in the repository.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        Master Benchmark Corpus: 3,044 Circuits                         │
├──────────────────────────┬─────────────────────────────────┬───────────────────────────┤
│ Benchmark Suite          │ Circuit Count & Description     │ Storage Path / Fallback   │
├──────────────────────────┼─────────────────────────────────┼───────────────────────────┤
│ 1. CircuitNet 3.0 Test   │ 501 held-out real chip macros   │ data/processed/test.csv   │
│ 2. Blind Holdout         │ 1,000 unseen validation macros  │ data/custom/blind_*.csv   │
│ 3. Tricky Holdout        │ 1,500 extreme corner-cases      │ data/custom/tricky_*.csv  │
│ 4. Module 3 IP Cores     │ 12 external open-source cores   │ data/custom/cores/        │
│ 5. ISCAS'85 Academic     │ 9 canonical IEEE circuits       │ data/custom/iscas85/      │
│ 6. Pathological Edge     │ 12 microarchitectures (pure DFF)│ data/custom/tricky_circ*/ │
│ 7. EPFL Combinational    │ 10 canonical LSI EPFL circuits  │ data/custom/epfl/         │
└──────────────────────────┴─────────────────────────────────┴───────────────────────────┘
```

---

## 2. Benchmark Suite Breakdown & Acquisition

### Suite 1: CircuitNet 3.0 Standard Dataset (5,004 Macros)
* **Description:** Open-source dataset generated from RISC-V cores, OpenSPARC accelerators, and crypto blocks placed & routed in Nangate45 45nm CMOS ($V_{dd} = 1.1\,\text{V}$, $f_{\text{clk}} = 50 - 200\,\text{MHz}$).
* **Splits:**
  * Training: 4,003 designs (`data/processed/train.csv`)
  * Validation: 500 designs (`data/processed/val.csv`)
  * Held-Out Test: 501 designs (`data/processed/test.csv`)
* **How to acquire if raw data is missing:**
  ```bash
  python scripts/download_circuitnet.py
  python scripts/preprocess_circuitnet.py
  ```
  *HuggingFace Source:* `https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0`
* **Offline Fallback:** `data/processed/test.csv` (74 KB) is already committed in git. You can train and evaluate tabular models immediately without running the download script.

---

### Suite 2: CircuitNet 3.0 Blind Holdout (1,000 Macros)
* **Description:** 1,000 completely held-out, unseen designs from the CircuitNet 3.0 distribution used to verify that models do not suffer from data leakage or split overfitting.
* **Storage Path:** `data/custom/blind_dataset_1000.csv`
* **How to regenerate from scratch:**
  ```bash
  python scripts/prepare_blind_dataset.py
  ```

---

### Suite 3: Tricky Corner-Case Holdout (1,500 Macros)
* **Description:** 1,500 designs sampled specifically from the extreme tails of the physical distribution: high placement density ($>80\%$), extreme floorplan aspect ratios ($0.5$ and $2.0$), and low sequential-to-combinational ratios ($<0.05$).
* **Storage Path:** `data/custom/tricky_blind_augmented_1500.csv`
* **How to regenerate from scratch:**
  ```bash
  python scripts/build_comprehensive_tricky_and_blind_benchmark.py
  ```

---

### Suite 4: Module 3 External Real-World IP Cores (12 Designs)
* **Description:** 12 complete, production-grade RTL cores collected from OpenCores and academic repositories, completely independent of CircuitNet:
  * Arithmetic & DSP: `fir_filter` (2,151 gates), `picorv32_div` (1,298 gates), `alu_64` (152 gates), `cordic_core` (481 gates), `brent_kung32` (157 gates), `ripple32` (157 gates), `dalU_block` (749 gates).
  * Control & Serial: `fmrv32im_cpu` (67 gates), `spi_ctrl` (79 gates), `uart_rx` (77 gates), `sync_fifo` (118 gates), `aes_rcon` (6 gates).
* **Storage Path:** `data/custom/cores/`
  * RTL Verilog: `data/custom/cores/*.v`
  * Mapped Gate Netlists: `data/custom/cores/*.netlist.v`
  * Characterized Golden Power: `data/custom/cores/module3_calibrated_power.csv`
* **How to regenerate and synthesize from scratch:**
  ```bash
  python scripts/curate_custom_cores.py
  python scripts/synthesize_custom_cores.py
  python scripts/characterize_module3_ground_truth.py
  ```

---

### Suite 5: Canonical Academic ISCAS'85 Suite (9 Circuits)
* **Description:** The IEEE ISCAS'85 combinational benchmark suite (`c432`, `c499`, `c880`, `c1355`, `c1908`, `c3540`, `c5315`, `c6288`, `c7552`), spanning 155 to 3,462 gates.
* **Storage Path:** `data/custom/iscas85/`
* **How to fetch and synthesize from scratch:**
  ```bash
  python scripts/characterize_iscas85_benchmark.py
  ```
  *(Downloads standard Verilog, runs `yowasp-yosys` mapping to Nangate45, and extracts standard cell ground truth).*

---

### Suite 6: Pathological Tricky Microarchitectures (12 Circuits)
* **Description:** 12 microarchitectures designed specifically to probe failure modes:
  * Pure Sequential: `shift_reg_pure_128` (100% DFF), `ring_counter_64`, `johnson_counter_64`, `lfsr_fibonacci_64`.
  * Sparse Dynamic: `onehot_decoder_6to64` (only 2 of 64 gates toggle).
  * High Routing Overlap: `kogge_stone_32` prefix adder, `crossbar_switch_4x4_8bit`.
  * Complex Control: `fsm_traffic_complex`, `crc32_parallel`, `priority_encoder_64to6`, `cla_64`, `rca_64`.
* **Storage Path:** `data/custom/tricky_circuits/`
* **How to generate and characterize from scratch:**
  ```bash
  python scripts/curate_and_characterize_tricky_circuits.py
  ```

---

### Suite 7: Canonical EPFL Combinational Benchmark Suite (10 Circuits)
* **Description:** Canonical benchmark suite from the Integrated Systems Laboratory (LSI) at EPFL Switzerland:
  * Random Control: `i2c` (1,142 gates), `priority` (846 gates), `dec` (264 gates), `router` (198 gates), `cavlc` (611 gates), `voter` (11,648 gates).
  * Arithmetic: `sin` (4,863 gates), `sqrt` (23,016 gates), `max` (2,572 gates), `div` (18,484 gates).
* **Storage Path:** `data/custom/epfl/`
* **How to fetch and synthesize from scratch:**
  ```bash
  python scripts/characterize_epfl_benchmark.py
  ```
  *(Fetches canonical Verilog from GitHub, synthesizes with Yosys, and computes cell power).*

---

## 3. Data Schema: 20 Macro Features

All tabular datasets (`train.csv`, `test.csv`, `val.csv`) adhere to the following schema:

| Column Name | Type | Physical Description |
| :--- | :---: | :--- |
| `design_name` | String | Unique identifier of the circuit macro |
| `total_cells` | Integer | Total number of standard cells in the netlist |
| `count_dff` | Integer | Number of sequential registers / D-type flip-flops |
| `count_comb` | Integer | Number of combinational logic gates |
| `count_inv` | Integer | Number of inverters and simple buffers |
| `count_nand` | Integer | Number of NAND logic gates |
| `count_nor` | Integer | Number of NOR logic gates |
| `count_and` | Integer | Number of AND logic gates |
| `count_or` | Integer | Number of OR logic gates |
| `count_xor` | Integer | Number of XOR / XNOR logic gates |
| `count_mux` | Integer | Number of 2-to-1 or multi-input multiplexers |
| `count_aoi` | Integer | Number of complex AOI (AND-OR-Invert) gates |
| `count_oai` | Integer | Number of complex OAI (OR-AND-Invert) gates |
| `mean_fanout` | Float | Average number of receiver input pins driven per net |
| `max_fanout` | Integer | Maximum fanout driven by a single net |
| `high_fanout_ratio` | Float | Fraction of nets driving $>10$ loads |
| `ratio_seq_to_comb` | Float | Ratio of sequential flip-flops to combinational gates |
| `logic_depth_proxy` | Float | Maximum topological distance from inputs/registers to outputs |
| `total_input_pin_cap_ff`| Float | Total input pin capacitance in femtofarads ($C_{\text{in}}$) |
| `rent_wirelength_proxy` | Float | Analytical wirelength proxy based on Rent's rule ($N^p$) |
| **`golden_signoff_power_mW`** | Float | **Ground Truth Target:** Total signoff power in milliwatts ($mW$) |

---

## 4. What To Do In Case Data Is Not There (Troubleshooting)

### Scenario 1: Fresh Clone on a Teammate's Laptop
1. **You already have the data!** The processed CSVs (`data/processed/train.csv`, `test.csv`, `val.csv`) and Module 3 netlists are committed to the git repository.
2. Verify by running:
   ```bash
   python -c "import pandas as pd; df=pd.read_csv('data/processed/test.csv'); print(f'Test designs loaded: {len(df)}')"
   ```
   *Expected output: `Test designs loaded: 501`*

### Scenario 2: You Need to Re-run the Full 3,044 Grand Evaluation
To re-evaluate models across all 7 benchmark suites:
```bash
python scripts/compute_grand_overall_mape.py
```
This automatically verifies the existence of all 7 dataset files and calculates grand overall MAPE.

### Scenario 3: An External Suite File Is Missing
If one of the custom suites is missing, run its one-line characterization script:
* Missing Module 3? $\to$ `python scripts/characterize_module3_ground_truth.py`
* Missing ISCAS'85? $\to$ `python scripts/characterize_iscas85_benchmark.py`
* Missing EPFL? $\to$ `python scripts/characterize_epfl_benchmark.py`
* Missing Tricky Edge Cases? $\to$ `python scripts/curate_and_characterize_tricky_circuits.py`
* Missing 1,000 Blind Holdouts? $\to$ `python scripts/prepare_blind_dataset.py`

Every single external dataset script is fully automated: it downloads raw RTL from open repositories, invokes `yowasp-yosys` to map cells to Nangate45, and characterizes ground truth power using the Nangate45 standard cell library.

