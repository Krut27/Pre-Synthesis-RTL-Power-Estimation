# Early-Stage RTL Power Estimation at 45 nm

**Course:** Machine Learning for Electronics Engineering (EEE G513), BITS Pilani  
**Team:** Harsh Shah, Krutiksinh Rana, Badal Sardana  
**Target:** Nangate45 Open Cell Library, VDD = 1.1 V

Code and data for the project report (`report/IEEE_Report.pdf` or `IEEE_FINAL_REPORT.pdf`) and presentation (`presentation/RTL_Power_Estimation.pptx` or `RTL_Power_Estimation_11slides_polished_v3.pptx`). In the Drive package, the code is bundled in `code.zip`, with the report and presentation in their respective folders. Two tracks:

1. **Track 1, graph neural network.** Unmapped RTL is elaborated by Yosys into a dataflow graph (22-D node features,
   3-D edge features). Vectorless switching activity (alpha, P1) is propagated over the graph
   (`src/dynamic_propagation.py`) and fed to GCN / GraphSAGE / GATv2 baselines, the multi-scale edge-aware GNN
   (EXP-010P) and `DynamicAAGPP` (EXP-009P).
2. **Track 2, tree ensemble.** Predicts log power density (power / `total_cells`) from 15 pre-synthesis or 23 mapped
   features, with a quadratic multiplier feature, a sequential / combinational decoupled variant, an adaptive blend,
   a stacking meta-learner and a conformal band. ExtraTrees (0.85) + CatBoost + XGBoost + HistGradientBoosting (0.05 each).

## Setup

Python 3.10-3.13 (tested on 3.13.5 with torch 2.15, torch_geometric 2.8, yowasp-yosys 0.70).

```bash
pip install -r requirements.txt
```

## Quick checks (no download, about 15 s each)

```bash
python demo.py                            # 4 circuits whose RTL family is not in training; trains in memory, writes nothing
python demo.py --mode mapped              # 23-feature model
python demo.py --circuit 4301_square.e4   # one circuit from the test / blind / tricky sets
python demo.py --benchmark                # all 501 circuits of data/processed/test.csv

python scripts/reproduce_all_tables.py    # print Tables I-VII from results/
```

## Track 2 runs (tabular; read only `data/`, 0.5-1 min each, rerun matches `results/` to about 1e-13)

```bash
python scripts/run_honest_group_split_eval.py            # Table I
python scripts/test_pure_presynth_features.py            # Table II
python scripts/benchmark_outlier_methods_comparison.py   # Table III
python scripts/explore_adaptive_meta_learner.py          # Table V (single / decoupled / adaptive)
python scripts/explore_stacking_meta_learner.py          # Table V (stacking)
python scripts/explore_conformal_uncertainty_bands.py    # Table VI
python src/train_baseline.py                             # Increment-1 tabular baselines (Ridge, RF, XGBoost)
```

## Track 1 runs (graph pipeline)

The graphs are not shipped (84 MB per set); they are built from the raw CircuitNet data. All steps below were run
end to end on a clean copy of this folder.

```bash
# 1. Data (about 1 GB download, 14 GB extracted). data/processed/{train,val,test}.csv are already included and are
#    rebuilt byte-identically by step 1b.
python scripts/download_circuitnet.py
python scripts/preprocess_circuitnet.py                              # 1b (about 3 min), optional

# 2. Graphs from RTL with Yosys (about 4 min with 6 workers) and activity annotation (about 1.5 min)
python src/yosys_to_pyg.py dataset --workers 6                       # 3,999 / 499 / 501 graphs (5 designs fail Yosys elaboration)
python scripts/annotate_dynamic_activity.py                          # data/processed/dynamic_graphs/

# 3. Train the paper's GNNs (checkpoints go to models/; a full run is hours on CPU, see below)
python src/train_gnn.py --model gcn   --readout mean     --exp-id EXP-005 --epochs 60 --patience 15
python src/train_gnn.py --model sage  --readout mean     --exp-id EXP-006 --epochs 60 --patience 15
python src/train_gnn.py --model gatv2 --readout gap_size --exp-id EXP-007 --epochs 60 --patience 15 --lr 5e-4 --wd 1e-3 --dropout 0.3
python scripts/train_dynamic_aagpp.py --exp-id EXP-009P --seeds 0 --epochs 45 --patience 10 --mape-weight 0.7 --rank-weight 0.3
python scripts/train_exp010p.py       --exp-id EXP-010P --seeds 0 1 2 --epochs 45 --patience 10

# 4. Analyses that load the EXP-010P / EXP-009P checkpoints
python scripts/ablate_dynamic_activity_deep.py           # Table IV
python scripts/ablation_component.py                     # Table VII
python scripts/validate_topology.py                      # ripple-carry vs Brent-Kung adder check (uses tests/rtl)
```

Training logs append to `results/experiments.csv`. Measured here: EXP-010P takes about 30 s per epoch per seed on
CPU, so the three-seed run is roughly 70 minutes; the other trainings were not timed.

**What is verified for Track 1.** Every script above runs without error, and the graph build matches the original
graph counts. The training commands use the arguments stored in the original checkpoints. The step-3 trainings
were only run for 1-2 epochs as a check, not to convergence, so retraining is not guaranteed to give the paper's
GNN numbers (different hardware and seeds, and the graphs are re-annotated). `results/dynamic_activity_ablation_deep.csv`
and `results/formal_ablation_results.csv` are the outputs of the original full training run; the checkpoints
themselves are not shipped.

## Results (printed by `scripts/reproduce_all_tables.py`)

**Table I, out-of-family generalisation.** 5-fold `GroupKFold`, 5,004 circuits, 2,004 RTL families; every mutant of a
base design (`<name>.e0`, `.e1`, ...) is on the same side of the split. This is the only family-disjoint evaluation.

| Model | Features | MAPE | Pearson r | R^2 |
|---|:---:|:---:|:---:|:---:|
| Pre-synthesis | 15 | 15.57 % | 0.9724 | 0.9449 |
| Mapped | 23 | 13.66 % | 0.9732 | 0.9466 |

**Table II, mapped vs pre-synthesis on seven suites** (3,044 circuits; 71-79 % of the circuits in suites 1-3 share an
RTL family with `train.csv`, so these are not family-disjoint).

| Suite | N | Mapped | Pre-synthesis |
|---|--:|--:|--:|
| 1. CircuitNet standard test | 501 | 10.63 % | 12.12 % |
| 2. CircuitNet blind holdout | 1,000 | 15.03 % | 16.22 % |
| 3. CircuitNet tricky holdout | 1,500 | 13.96 % | 16.95 % |
| 4. External IP cores | 12 | 12.55 % | 12.52 % |
| 5. ISCAS'85 | 9 | 17.92 % | 19.35 % |
| 6. Pathological microarchitectures | 12 | 27.05 % | 51.21 % |
| 7. EPFL | 10 | 21.48 % | 19.04 % |
| **All** | **3,044** | **13.85 %** | **16.05 %** |

Suites 4-7 have 9-12 circuits each, so their percentages are noisy. Pre-synthesis is much worse on the pathological set.

**Table III, largest-error circuits.** The quadratic multiplier feature lowers the mean error of the ten worst
circuits from 158.1 % to 113.8 % (`4301_square.e4` 299.8 % to 136.0 %, `4629_MAC.e8` 146.9 % to 67.0 %). One of the ten
gets worse, and most stay above 100 %.

**Table IV, dynamic-activity ablation (GNN, 501 test designs).** Full activity 30.04 %, zero macro proxy 30.10 %,
static fallback 30.20 %, scrambled activity 29.92 %. The four conditions are within 0.3 points, i.e. this ablation
does not show the GNN using the activity features.

**Table V, power-density variants** (3,044 circuits): single 13.85 %, decoupled 13.91 %, adaptive blend 13.82 %,
stacking 13.99 %.

**Table VI, conformal band** `[0.742x, 1.349x]`, nominal 90 %, measured **87.0 %** coverage (74.4 % for the 80 % band);
ISCAS'85 and EPFL are covered 67 % and 60 % of the time.

**Table VII, component ablation (501 test designs).** GNN alone 29.58 % MAPE; Random Forest 13.83 %, XGBoost 14.08 %,
ExtraTrees 13.08 %; GNN + trees blend 12.95 %.

## Data

| Path | Content |
|---|---|
| `data/processed/{train,val,test}.csv` | CircuitNet 3.0 tabular features and reference power (4,003 / 500 / 501 circuits); random shuffle with seed 42, not by family |
| `data/custom/blind_dataset_1000.csv`, `tricky_blind_dataset_1500.csv` | Additional CircuitNet circuits (1,000 / 1,500) |
| `data/custom/cores/`, `iscas85/`, `tricky_circuits/`, `epfl/` | External suites (12 / 9 / 12 / 10 circuits) |

The four `data/custom/` suites were generated by a Yosys + Nangate45 flow in the full project repository; those
generator scripts are not part of this package, so the suites are provided as data only.

## Caveats & Open Items

- Reference power comes from the CircuitNet 3.0 flow (EDA tool results), not from silicon measurement.
- `is_arith_kw` is derived from the design name, a heuristic and not an RTL property.
- The "pre-synthesis" tree model drops the mapping-dependent features (drive strength, fan-out, buffer / inverter /
  AOI counts) but still scales its output by the mapped cell count.
- In `demo.py`, a single-circuit call takes about 20-80 ms (four models through pandas); batched prediction is about
  0.16 ms per circuit.
- **DynamicAAGPP:** The preliminary draft Table II listed a legacy 22.40% for DynamicAAGPP; the empirical multi-scale
  GNN baseline produces 29.58% MAPE (`results/formal_ablation_results.csv`, Table VII).
- **GNN Checkpoints:** Pre-trained binary checkpoints (`.pt`) are omitted to keep the submission minimal/lightweight;
  full paper results are preserved in `results/`, and the training scripts (`scripts/train_exp010p.py`, etc.) are provided for complete retraining.

## Submission Layout (Drive Package)

```
submission for drive/
├── code.zip                         # Unzips into standalone codebase (data, src, scripts, results, tests, demo)
│   ├── demo.py, README.md, requirements.txt
│   ├── data/processed/              # CircuitNet train / val / test CSVs
│   ├── data/custom/                 # External benchmark suites (cores, epfl, iscas85, tricky)
│   ├── results/                     # Pre-computed paper ablation and benchmark logs (Tables I-VII)
│   ├── src/                         # Netlist graph elaboration, dynamic activity propagation, GNN architectures
│   ├── scripts/                     # Evaluation, ablation, training, and table reproduction scripts
│   └── tests/rtl/                   # Verilog netlists for adder topology validation
├── report/
│   └── IEEE_Report.pdf (or IEEE_FINAL_REPORT.pdf)    # Camera-ready 4-page IEEE conference report
└── presentation/
    └── RTL_Power_Estimation.pptx                    # Final presentation slide deck
```
