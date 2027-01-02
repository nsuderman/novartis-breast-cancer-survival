# Architecture Deep Dive

This document describes the feature engineering views, survival model paradigms, and study-stratified ensembling rules implemented in `src/novartis_pfs/`.

---

## 1. Problem Formulation & Domain Shift

- **Objective:** Predict relative risk of breast cancer disease progression beyond a **Day-99 clinical landmark** (`PROGRESSDAY >= 100`) using baseline oncology characteristics, Days `<= 99` longitudinal visits (`VS`, `ECOG`, `ECG`, `QS1`, `QS2`), and pre-study treatment history (`PriorMED`, `PriorRAD`, `PriorSUR`).
- **Evaluation Metric:** Domain-Stratified Harrell's C-index averaged **50/50** across:
  - `STUDYTYPE = 1`: Interventional clinical trials (strict protocol schedules, homogeneous prior-therapy eligibility).
  - `STUDYTYPE = 2`: Observational registries (heterogeneous follow-up cadence, diverse real-world treatment histories).
- **Training Distribution Mismatch:** The training set (`n = 1,146`, `606` events) is **100% `STUDYTYPE = 2`**. Any model that over-relies on observational visit counts, ECG frequency, or registry-specific prior-therapy similarities degrades on clinical trials.

---

## 2. Multi-View Feature Engineering (`src/novartis_pfs/features/`)

| Module | Representation | Design Goal |
|---|---|---|
| `clinical_panels.py` | `wide` (9-stat trajectories + patient/prior/sparse), `trio` (per-day deduplicated trajectories), `physio` (hemodynamics, Fridericia QTcF, QoL reserve, decaying recency), `landmark` | Comprehensive baseline + Day 0–99 physiological state with schedule-free column menus (`core`, `nosched`, `clinical`). |
| `landmark_views.py` | `landmark_2w` (2-window schedule-invariant landmark), `dom_pair` (domain-interaction panel) | Eliminates visit-count artifacts and stabilizes SurvivalPFN & FreeTimeNoTher companions under schedule shift. |
| `clinical_trio.py` | **Clean Clinical Trio**: `compute_late_visits`, `CMATCCoxBlock`, `compute_old_therapy` | Adds three orthogonal, placebo-verified clinical signals that crack the shared-error wall without diluting `V17`'s Trial backbone. |

### The Clean Clinical Trio (Detailed)
1. **Protocol-Adaptive Day 77–99 Continuity (`compute_late_visits`):**
   - Checks active monitoring across `VS`, `ECOG`, `ECG`, and `QS1` during Days `77–99`.
   - Automatically falls back to the 3 ECG-free modalities (`VS`, `ECOG`, `QS1`) when late ECG prevalence is `< 5%` (`NoECG` safety).
   - Achieves **`0.5386`** accuracy on the `120,280` pairs where both `V17` and `V23` fail (`+0.0386` over chance).
2. **Fit-Only Concomitant Medication ATC Ontology (`CMATCCoxBlock`):**
   - Operates strictly on the 69 `CMATC_*` medication classes (`91.9%` patient coverage) using fit-only log1p counts, IDF weighting, standardization, and heavy L2-Cox regularization (`l2 = 30.0`, `min_nz = 8`).
   - Nearly orthogonal to both `V17` (`r = 0.07`) and `V23` (`r = 0.04`), scoring **`0.5108`** on shared-error pairs and lifting **4/4** harsh shift cohorts (`+0.0023` Mean4).
3. **Ongoing Old Prior Therapy (`compute_old_therapy`):**
   - Leverages the dataset specification that prior medication end days occurring after Day 99 are blanked (`NaN`). Flags `PTMEDSTARTDAY < -365 & PTMEDENDDAY.isna()`, guarded at `<= 15%` prevalence so generic missingness safely disables the flag.

---

## 3. Survival Model Paradigms (`src/novartis_pfs/models/`)

### `V17Ensemble` (`anchor_ensemble.py`) — Proven `0.72` Public LB Anchor
Combines 7 complementary survival families (`WideClinical`, `MultiViewTrio`, `Day100 + SurvivalPFN v0.1`, `50-bag ProbitEnsemble`, `25-fold RepeatedBaggedHazard`, `DomainPair`, and study-specific 7th ranker) with a bounded normal-score pull toward therapy/ECG-free `FreeTimeNoTher` plus `68 / 20 / 12` normal-score fusion with fixed-3-window `EarlyRiskKM` and `TimeCourseCox`.

### `V23Ensemble` (`deep_survival.py`) — 5-Paradigm Grandmaster
Integrates five structurally distinct survival paradigms:
1. **6-View Multi-Scale Newton-Laplace Cox-GP (`coxgp_kernel.py`):** Exact Laplace-approximated Gaussian Process Cox regression combining linear, pairwise-interaction RBF, radiation/surgery RBF, and multi-scale pre-study event-sequence kernels (`ev_kernel`, `ls = 0.45 / 1.0 / 2.2`) across 6 horizons (`180, 365, 547, 730, 1095, 1825` days).
2. **PyTorch TabM Survival (`multiparadigm_v22.py`):** Parameter-efficient deep tabular ensemble trained jointly with Cox partial likelihood, pairwise ranking, and censored AFT losses across full and shift-safe 3-window views.
3. **TabM-DeepHit LogisticHazard (`deep_survival.py`):** 12-bin discrete-time LogisticHazard NLL + DeepHit pairwise ranking network fed with fit-only 16-dim `ev_kernel` KPCA embeddings.
4. **ReducedKernel + CatBoost AFT (`domain_blocks.py`):** Centered RBF/Laplacian kernel rankers + CatBoost survival AFT.
5. **Discrete-Time Interval Hazards (`multiparadigm_v22.py`):** CatBoost + LightGBM person-period discrete-time hazard models.

### `V24aEnsemble`, `V25SplitEnsemble`, and `V26ClinicalEnsemble` (`clinical_trio_ensembles.py`)
- **`V24aEnsemble` (`v24a-strong`):** Layers the Clean Clinical Trio directly onto `V17Ensemble` (`a_late = 0.30`, `a_old = 0.45`, `w_cm = 0.10`) with zero observational Registry kernel dilution on Trial. Achieved our **current best Public LB (`0.72`, Rank `#839 / 5,296`)**.
- **`V25SplitEnsemble` (`v25-ipcw-split`):** Domain-split Private-LB Grandmaster partner pairing `70% V17 + 30% SafeIPCWKernelBlock` (`0-ev_kernel`) on Trial with `20/80` exponential-hazard (`-log(1 - r)`) `V25b-4P` on Registry (`0.6716` Registry / `0.6592` Trial Untouched Lock-Box CV).
- **`V26ClinicalEnsemble` (`v26a` & `v26b`):** Preserves `100% V17Ensemble` intact (zero extra observational models), upgrades the Clean Clinical Nonet to be **100% alias-safe** (restricting `max_cmatc` and `cm_ratio` strictly to training-active `CMATC_*` columns without `CMCOUNT`, immune to the 57 hidden trial-only alias columns), and blends `8%` of **Zero-Training Published Ribociclib Clinical Trial Priors** (`compute_published_ribociclib_prior`: 8 published oncology log hazard ratios including `PTMEDSET == 3` advanced pretreatment and `THERAPY5 == 1` goserelin). Passed a 500-permutation incremental Placebo Gate (`z = +2.33, p = 0.0040`), `10/10` Dev folds (`+0.0071`), `4/4` Shift4 (`+0.0088`), Lock-Box `0.6570 / 0.6579`, and `93.2%` Public LB bootstrap win rate (`62.1%` P(cross ~0.73), `0.4%` downside risk).

---

## 4. Study-Stratum Isolation & Edge-Case Guarantees

- Test patients are partitioned strictly by `STUDYTYPE` (`trial` vs `registry`) prior to normal-score ranking and Clean Clinical Trio fusion.
- Automated tests (`tests/test_isolation_and_edges.py`) verify:
  - **Bit-for-bit cross-study isolation:** `max|pred_mixed[trial] - pred_trial_only| == 0.00e+00`.
  - **Graceful edge-case degradation:** empty `ECG`/`PriorMED` tables, missing `CMATC_*` columns, and tiny cohorts (`n = 1` or `n < 10`) always produce finite, valid rankings.
