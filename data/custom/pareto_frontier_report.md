# Pareto Efficiency Report: Latency vs. Accuracy Tradeoff

| Experiment ID | Model Architecture | Latency (ms) | Test MAPE (%) | Spearman $\rho$ | Pareto Optimal? |
|---------------|--------------------|--------------|---------------|------------------|-----------------|
| EXP-001 | Analytical Physics Heuristic | 0.001 | 37.30% | 0.8914 | YES (Frontier) |
| EXP-004 | XGBoost Regressor | 0.010 | 14.08% | 0.9808 | YES (Frontier) |
| EXP-008P | Multi-Scale Edge-GNN | 2.347 | 31.08% | 0.9145 | No |
| EXP-010P | Rent-Calibrated Multi-Scale GNN | 2.450 | 30.59% | 0.9156 | No |
| EXP-012P | Fine-Tuned Clean-Base GNN | 2.450 | 23.77% | 0.9421 | No |
| EXP-011P | Clean-Base Multi-Scale GNN | 2.450 | 26.80% | 0.9346 | No |
| EXP-014T | Physics Tri-Ensemble Stack | 2.500 | 12.84% | 0.9808 | YES (Frontier) |
| EXP-013H | Hybrid Topology-Macro Stack | 2.500 | 18.37% | 0.9732 | No |
| EXP-015U | Unified Generalized Ensemble | 2.500 | 12.96% | 0.9825 | No |
| EXP-015U-UNBIASED | Quad-Blend (Val-Derived) | 3.500 | 12.95% | 0.9824 | No |
| EXP-006P | GraphSAGE (max-aggr) | 4.213 | 32.24% | 0.9116 | No |
| EXP-009P | Dynamic AAGPP | 5.125 | 31.25% | 0.9109 | No |
| EXP-005 | GCN Baseline | 8.752 | 42.99% | 0.8233 | No |
| EXP-007P | Static GATv2 | 9.951 | 34.15% | 0.8971 | No |
