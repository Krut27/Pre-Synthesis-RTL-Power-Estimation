# MLEE Pre-Synthesis Power Estimation: Team Reproducibility Guide

## 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Fast Verification Commands

### A. Run Data Integrity & Schema Audit
```powershell
python scripts/audit_data_integrity.py
```

### B. Run Dynamic Switching Activity Unit Test
```powershell
python scripts/test_outlier_dynamic_activity.py
```

### C. Reproduce SOTA Meta-Learner (EXP-023: 13.82% Grand MAPE)
```powershell
python scripts/explore_adaptive_meta_learner.py
```

### D. Reproduce Outlier-Resilient Stacking (EXP-025: 13.90% Pathological MAPE)
```powershell
python scripts/explore_stacking_meta_learner.py
```

### E. Run Full 3,044-Circuit Benchmark Across All 7 Suites
```powershell
python scripts/benchmark_outlier_methods_comparison.py
```

### F. Verify Conformal Prediction Uncertainty Bounds (90% CI)
```powershell
python scripts/explore_conformal_uncertainty_bands.py
```

## 3. Documentation Index
- `reports/FINAL_COMPREHENSIVE_PROJECT_REPORT.md`: Master project report with all architectures, prior art comparisons, and benchmark tables.
- `reports/PROJECT_CAVEMAN_AUDIT.md`: Complete audit findings, bug resolutions, and verification logs.
- `PROGRESS_TRACKER.md`: Global model leaderboard and sprint milestone status.
- `TECHNICAL_SPECIFICATIONS.md`: Mathematical formulation, Nangate45 cell library specs, and loss functions.
- `IEEE_CONFERENCE_PAPER.tex`: Full IEEE conference paper source.
