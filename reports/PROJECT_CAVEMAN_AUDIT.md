# PROJECT CAVEMAN AUDIT
**Run:** 2026-11-23 | **Mode:** Caveman — signal-only, zero filler  
**Scope:** `src/`, `scripts/`, `data/`, `requirements.txt`, docs

---

## 🔴 CRITICAL BUGS (data corruption / wrong model outputs)

### BUG-01 · `src/dynamic_propagation.py` ↔ `scripts/yosys_to_pyg.py` OP-index schema mismatch
**Location:** `src/dynamic_propagation.py` L9 vs `scripts/yosys_to_pyg.py` L34  
**Problem:** Two completely different OP orderings. Yosys encodes `DFF=4, AND=5, OR=6, XOR=7, NOT=8`; `dynamic_propagation.py` constants have `OP_AND=4, OP_OR=5, OP_XOR=6, OP_NOT=7, OP_DFF=12`.

**Live impact on 50 test graphs (confirmed):**
| PT file op_idx | Yosys meaning | dynamic_propagation *thinks* it is | Count in 50 PTs |
|---|---|---|---|
| 4 | DFF (register) | OP_AND (uses AND formula: `p_out=prod(p_in)`) | **292 nodes** |
| 5 | AND | OP_OR | 369 nodes |
| 6 | OR | OP_XOR (`p_out=0.5` fixed) | 230 nodes |
| 7 | XOR | OP_NOT (single-input invert) | 25 nodes |
| 8 | NOT | OP_SHIFT → falls to `else` (generic mean) | 160 nodes |
| 12 | OP_DFF branch **never fires** (only 3 OTHER nodes at idx=12) | — | 3 nodes |

**Consequence:**
- DFF nodes (292 hits): assigned `p_out=prod(p_in)` (AND logic) instead of `alpha=0.20, p1=0.5`. No glitch suppression. Sequential circuits get wrong activity → wrong `dyn_power_proxy` → wrong GNN features.  
- AND/OR/XOR/NOT: all shifted by one slot → wrong Boolean propagation everywhere idx≥4.  
- `dyn_power_proxy` scalar (used in `AdvancedPowerGNN.compute_macro_features` L159) is computed from corrupted `alpha` values.  
- `alpha` col (x[:,18]) and `p1` col (x[:,19]) embedded in PT files are computed by this same buggy propagation during `annotate_dynamic_activity.py` / `yosys_to_pyg.py`.

**Fix:** Align constants in `dynamic_propagation.py` to match yosys ordering:
```python
# CORRECT (matching yosys_to_pyg.py OP_TYPES order)
OP_ADD, OP_SUB, OP_MUL, OP_MUX, OP_DFF, OP_AND, OP_OR, OP_XOR, OP_NOT, OP_SHIFT, OP_CMP, OP_BUF, OP_OTHER = range(13)
```
Then re-run `annotate_dynamic_activity.py` to regenerate all 501 test + 4,003 train PT files.

> [!CAUTION]
> This is the highest-priority fix. All GNN experiments (EXP-009P through EXP-012P) trained/inferred on corrupted dynamic activity features. The tabular-only models (EXP-017F, EXP-023, EXP-025) are **unaffected** (they don't use PT files). Current SOTA MAPE numbers from tabular models are valid.

---

### BUG-02 · `src/dynamic_propagation.py` L101-103 — `OP_MUL` falls to `else` branch
**Location:** L91-103  
**Problem:** `elif op in (OP_ADD, OP_SUB):` handles adders, `elif op == OP_DFF:` handles DFFs (but never fires, see BUG-01). `OP_MUL` has **no explicit branch** — after BUG-01 fix, MUL nodes (op=2) will correctly hit the `elif op in (OP_ADD, OP_SUB)` block... wait, no: `OP_MUL=2` and `OP_ADD=0, OP_SUB=1`, so MUL does fall to `else`. Wrong.  
**Fix:** Add explicit MUL handler:
```python
elif op == OP_MUL:
    # Partial-product cascade: high toggle, near-uniform output
    p_out = 0.5
    glitch_factor = 1.0 + 0.15 * min(float(node_depth[v]), 20.0)
    a_out = min(np.mean(a_in) * glitch_factor * 1.3, 1.8)  # ~30% higher than adder
```

---

## 🟡 MEDIUM RISKS (correctness degradation / reproducibility)

### RISK-01 · No model persistence for EXP-023 / EXP-025
**Location:** `scripts/explore_adaptive_meta_learner.py`, `scripts/explore_stacking_meta_learner.py`  
**Problem:** No `joblib.dump` / `pickle.dump` calls. Models retrain on every import. Any downstream script that `from scripts.explore_stacking_meta_learner import predict_stacked_ensemble` triggers a full ~3-min retraining silently.  
**Fix:** Add at end of each script:
```python
import joblib
joblib.dump({'m1': m1_full, 'm2': m2_full, ...}, 'data/custom/exp025_model.pkl')
```
Load with `joblib.load(...)` on next import if file exists.

### RISK-02 · `catboost` missing from `requirements.txt`
**Location:** `requirements.txt` (14 lines, no catboost entry)  
**Problem:** `catboost==1.2.10` is used in 6+ scripts (`benchmark_outlier_methods_comparison.py`, `explore_adaptive_meta_learner.py`, `explore_stacking_meta_learner.py`, etc.) but absent from requirements. Fresh `pip install -r requirements.txt` → ImportError on all these scripts.  
**Fix:** Add `catboost>=1.2.0` to `requirements.txt`.

### RISK-03 · `graph_dataset.py` loads from `data/processed/graphs/` but test PTs are in `data/processed/dynamic_graphs/test/`
**Location:** `src/graph_dataset.py` L13: `GRAPH_ROOT = os.path.join(ROOT, "data", "processed", "graphs")`  
**Problem:** Actual test data lives in `data/processed/dynamic_graphs/test/` (501 `.pt` files, confirmed). `PowerGraphDataset("test")` → `FileNotFoundError`. GNN training via `train_gnn.py` can't load any data with default paths.  
**Fix:** Either update `GRAPH_ROOT` or add a `dynamic_graphs` root parameter to `make_loaders()`. Check if `data/processed/graphs/` exists at all:

```powershell
# likely missing or empty
Get-ChildItem "data\processed\graphs" -ErrorAction SilentlyContinue
```

### RISK-04 · `explore_stacking_meta_learner.py` OOF fold uses `ExtraTreesRegressor(n_estimators=100)` but full-pool uses `n_estimators=300`
**Location:** L66-75 (fold) vs L97-100 (full)  
**Problem:** OOF predictions are generated from weaker 100-tree models; meta-weights are fitted on these OOF preds; then final inference uses 300-tree models. Distribution mismatch — meta-weights calibrated on weaker OOF don't optimally weight stronger full-pool models.  
**Fix:** Match n_estimators in OOF and full-pool, or note this as an intentional bias-variance tradeoff.

### RISK-05 · `compute_dynamic_activity()` called with `data.node_op` but `annotate_dynamic_activity.py` / `yosys_to_pyg.py` both write `data.node_op` using yosys ordering → feeding back into buggy constants
**Location:** cascades from BUG-01  
**Problem:** Even after fixing BUG-01 constants, all existing `.pt` files have corrupted `alpha` / `p1` / `dyn_power_proxy`. Need full regeneration.  
**Impact:** ~2h regeneration time for 4,500 graphs on current hardware.

### RISK-06 · `PROGRESS_TRACKER.md` leaderboard is severely stale
**Location:** `PROGRESS_TRACKER.md` L19-41  
**Problem:** Shows EXP-017F as top model at 10.42% on 501 test circuits. Actual current best: EXP-025 Stacking (13.99% grand MAPE across 7 suites, 13.90% pathological). These are different metrics on different test populations — tracker conflates 501-circuit test-only MAPE with 7-suite grand MAPE. Misleading.  
**Fix:** Add a clear header distinguishing "501-test MAPE" vs "7-suite grand MAPE (3,044 circuits)". Update with EXP-023 / EXP-025 results.

### RISK-07 · `predict_ensemble()` hardcodes ensemble weights `0.85/0.05/0.05/0.05` without normalization check
**Location:** `scripts/benchmark_outlier_methods_comparison.py` L121  
**Problem:** `0.85 + 0.05 + 0.05 + 0.05 = 1.00` ✓ — OK numerically. But weights are hardcoded, not learned. EXP-025 stacking shows better learned weights exist. Document this as a fixed assumption.

---

## 🔵 MINOR ISSUES (nits / tech debt)

### NIT-01 · `src/graph_dataset.py` uses `torch.load(weights_only=False)` — deprecation warning on PyTorch 2.15
**Location:** L32, L43  
**Problem:** `FutureWarning: torch.jit.script is deprecated` spams every run. Also `weights_only=False` on untrusted data is a security risk (pickle RCE).  
**Fix:** Use `weights_only=True` with `safe_globals` allowlist for PyG `Data` objects, or suppress explicitly.

### NIT-02 · `add_derived_features()` uses `df.get("column", 0)` — silent zero-fill on missing columns
**Location:** `scripts/benchmark_outlier_methods_comparison.py` L74-90  
**Problem:** `df_out.get("count_and", 0)` returns scalar `0`, not a Series, if column is missing. This silently zeroes out features instead of raising. For `is_arith_kw` (L81), if `ids_series` falls to the `else` branch (all "base"), all circuits get `is_arith_kw=0` — multiply-heavy circuits lose their flag.  
**Fix:** Check columns explicitly: `assert "count_and" in df_out.columns, f"Missing column..."` or use `df_out.get("count_and", pd.Series(0, index=df_out.index))`.

### NIT-03 · `iscas_df` constructed with synthetic gate ratios — not real ISCAS-85 netlists
**Location:** `scripts/benchmark_outlier_methods_comparison.py` (iscas suite definition)  
**Problem:** Acknowledged in prior analysis. ISCAS-85 circuits have known gate counts; heuristic ratios `(0.4 NAND, 0.2 INV...)` are not ground truth.  
**Fix:** Add a comment `# SYNTHETIC APPROXIMATION — not actual ISCAS-85 gate-level netlists`.

### NIT-04 · `generate_complete_pareto_and_sota_summary.py` hardcodes metrics — goes stale immediately
**Location:** Script body  
**Problem:** All MAPE/latency numbers are hardcoded strings, not recomputed. After any experiment update, this file is wrong.  
**Fix:** Either load from JSON results files or add a staleness timestamp with `# Last updated: <date>`.

### NIT-05 · `PROGRESS_TRACKER.md` team checklist items marked incomplete that are now done
**Location:** L67 (`Annotate PyG graph nodes with Verilator switching rate vectors`) — implemented via `dynamic_propagation.py` (vectorless). L84-87 (GCN, GATv2, ranking loss — all done). Checklist is misleading.  
**Fix:** Mark completed items `[x]` with clarifying note `(vectorless approximation, Verilator not used)`.

### NIT-06 · `requirements.txt` pins `torch>=2.2.0` but actual installed is `2.15.0` — version mismatch in minor
**Location:** `requirements.txt` L11  
**Problem:** `2.15.0 >= 2.2.0` is True (semver), but torch 2.15 deprecates `torch.jit.script`. Should pin `>=2.4.0` to match actual usage or document version.

### NIT-07 · `src/model_dynamic_aagpp.py` and `src/model_advanced.py` both define `slog()` and `edge_features()` — duplicated code
**Location:** Both files, top of file  
**Problem:** 100% identical `slog()` and `edge_features()` implementations. If one changes, other doesn't.  
**Fix:** Extract to `src/utils.py`, import from both.

### NIT-08 · `src/model_baselines.py` `_build()` raises `NotImplementedError` in base `PowerGNN`
**Location:** L57  
**Problem:** Intentional abstract method — OK. But no `@abstractmethod` decorator, so static type checkers / IDE won't catch missing implementations.  
**Fix:** Add `from abc import abstractmethod` and `@abstractmethod`.

### NIT-09 · `graph_dataset.py` has no `__len__` overriding parent — relies on PyG `Dataset.len()`
**Location:** L39-40  
**Problem:** PyG `Dataset` expects `len()` method, not `__len__`. This works via PyG's internal dispatch but is non-idiomatic. Direct `len(dataset)` calls may behave unexpectedly.  
**Fix:** Add `__len__ = len` alias or override `__len__`.

### NIT-10 · `.gitignore` status unknown — large data files may be tracked
**Problem:** `data/processed/train.csv` (4,003 rows × 22 cols), `data/processed/dynamic_graphs/test/*.pt` (501 × avg 10KB = 5MB+), `data/custom/*.json` (experiment results). If not gitignored, repo is bloated.  
**Fix:** Verify `.gitignore` excludes `data/`, `*.pt`, `*.pkl`.

---

## DATA INTEGRITY AUDIT RESULTS

| Check | Result | Status |
|---|---|---|
| `train.csv` NaN | 0 | ✅ |
| `train.csv` neg power | 0 | ✅ |
| `train.csv` zero power | 0 | ✅ |
| `train.csv` dup design_id | 0 | ✅ |
| `train.csv` power range | 0.43 – 195.87 mW | ✅ |
| `is_augmented` values | {0, 1} | ✅ |
| `test.csv` col alignment vs train | Identical | ✅ |
| `blind_dataset_1000.csv` NaN | 0 | ✅ |
| `blind_dataset_1000.csv` missing cols | None | ✅ |
| `tricky_blind_dataset_1500.csv` NaN | 0 | ✅ |
| PT file count vs test.csv rows | 501 == 501 | ✅ |
| PT `x` feature dim | 22 (all files) | ✅ |
| PT `alpha` col range | 0.24 – 0.38 (dynamic, not all 0.25) | ✅ |
| PT `dyn_power_proxy` range | 2.0 – 63.0 (non-trivial) | ✅ |
| Dynamic propagation OP ordering | **WRONG (see BUG-01)** | 🔴 |

---

## ENVIRONMENT AUDIT

| Package | Required | Installed | Status |
|---|---|---|---|
| torch | >=2.2.0 | 2.15.0 | ✅ (mismatched pin, see NIT-06) |
| torch_geometric | >=2.5.0 | 2.8.1 | ✅ |
| numpy | >=1.26.0 | 2.5.3 | ✅ |
| pandas | >=2.2.0 | 2.3.1 | ✅ |
| scikit-learn | >=1.4.0 | 1.9.1 | ✅ |
| xgboost | >=2.0.0 | 3.4.1 | ✅ |
| scipy | >=1.12.0 | 1.18.1 | ✅ |
| catboost | **NOT IN requirements.txt** | 1.2.10 | 🟡 |
| pyvcd | >=0.5.0 | unknown | ❓ |

---

## PRIORITY ACTION PLAN

```
P0 — TODAY
  1. Fix BUG-01: dynamic_propagation.py L9 — reorder OP constants to match yosys
  2. Fix BUG-02: dynamic_propagation.py — add explicit OP_MUL handler
  3. Regenerate all PT files after fix (annotate_dynamic_activity.py)
  4. Add catboost to requirements.txt (RISK-02)

P1 — THIS WEEK  
  5. Fix RISK-03: graph_dataset.py GRAPH_ROOT path
  6. Add model persistence to EXP-023/025 scripts (RISK-01)
  7. Update PROGRESS_TRACKER.md leaderboard with correct metrics (RISK-06)
  8. Fix NIT-02: add column existence checks in add_derived_features()

P2 — NICE TO HAVE
  9. Extract slog()/edge_features() to src/utils.py (NIT-07)
  10. Add staleness timestamp to generate_complete_pareto_and_sota_summary.py (NIT-04)
  11. Update team checklist in PROGRESS_TRACKER.md (NIT-05)
  12. Verify .gitignore excludes large data files (NIT-10)
```

---

## VERDICT

**2 critical bugs, 7 medium risks, 10 nits.**

SOTA MAPE numbers from **tabular-only models (EXP-017F, EXP-023, EXP-025) are unaffected and valid** — they don't touch PT files or dynamic_propagation.  
All GNN models (EXP-008P through EXP-012P) **trained on corrupted dynamic features**. After BUG-01 fix + PT regeneration, GNN MAPE should improve (DFFs no longer mistaken for AND gates).
