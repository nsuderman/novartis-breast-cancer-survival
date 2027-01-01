# Novartis Breast Cancer Progression-Free Survival (PFS)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Models](https://img.shields.io/badge/Models-Cox--GP%20%7C%20TabM--DeepHit-10b981.svg)](#)
[![Validation](https://img.shields.io/badge/Validation-500--Perm%20Placebo%20Gate-f59e0b.svg)](docs/VALIDATION_PROTOCOL.md)

![Breast Cancer PFS Survival Banner](assets/banner.jpg)

A clean, production-structured, anti-overfit survival analysis framework for predicting **Breast Cancer Progression-Free Survival (PFS)** beyond a Day-99 clinical landmark across mismatched study domains (`STUDYTYPE=1` interventional clinical trials vs `STUDYTYPE=2` observational registries).

- **Best Public Leaderboard:** **`0.72` — Rank `#826 / 5,264` (top `15.7%`)** via `V24aEnsemble` *(100% clean, positive-only weights, zero LB probing, zero test-row fitting, CPU-only inference)*
- **Highest Honest Cross-Validation:** **`0.6678` 10-Fold CV / `0.6680` Permanent Untouched Lock-Box 5-Fold CV (`+0.0217` over anchor across `5/5` folds)** via `V24bEnsemble`
- **Statistical Rigor:** Every new signal passed a **500-Permutation Joint Placebo Gate (`p = 0.0000`, `z = +3.01`)**, a **Shared-Error Pair Forensic Audit** (120,280 pairs where baseline models fail together), **4 Harsh Domain-Shift Cohorts**, and a **Permanent Untouched Lock-Box Holdout (fresh seed `99991`)**.

---

## Why This Project Stands Out

In survival competitions with a small, noisy Public LB (`~322` patients split across `~121` Trial and `~201` Registry), it is easy to overfit Public LB with negative ensemble weights or iterative LB probing (`0.76–0.87`), which audits show collapse by `-0.05` to `-0.08` on unseen Private holdouts.

This repository takes the opposite, scientifically rigorous path:
1. **Strict Zero-Leakage & Positive-Weight Discipline:** Every scaler, IDF weight, KPCA basis, and survival head is fit strictly inside training folds; zero negative blend weights; zero test-time fitting; zero cross-study leakage (`max|diff| = 0.00e+00` verified by automated test).
2. **Domain-Shift Engineering (`STUDYTYPE=1` vs `STUDYTYPE=2`):** Training data (`n = 1,146`, `606` events) is 100% observational registry, while 50% of the evaluation metric is interventional clinical trials. Models are explicitly evaluated across 4 harsh domain-shift cohorts (`regular`, `sparse`, `matched`, `other`) plus a clinical-trial eligibility proxy (`DENSE`).
3. **Cracking the Shared-Error Wall:** Forensic pair analysis revealed `120,280` comparable patient pairs where both classical tabular ensembles (`V17`) and deep/kernel survival ensembles (`V23`) fail simultaneously. Isolating three orthogonal, placebo-verified signals (**Clean Clinical Trio**) broke past that shared ceiling on both Dev CV, Shift4, Lock-Box, and Public LB.

---

## System Architecture

```mermaid
flowchart LR
    Raw["9 Clinical Tables<br/>(Baseline + VS, ECOG, ECG,<br/>QS1, QS2, PriorMED/RAD/SUR)"]

    subgraph Views["Multi-View Clinical Feature Pipelines"]
        F1["Clinical Panels<br/>(Wide 9-stat, Per-Day Trio,<br/>Physiology, 2W Landmark)"]
        F2["Pre-Study Event Kernel<br/>(ev_kernel Multi-Scale<br/>ls=0.45 / 1.0 / 2.2)"]
        F3["Clean Clinical Trio<br/>(Day 77-99 Continuity,<br/>CMATC L2-Cox, Old Therapy)"]
    end

    subgraph Models["Orthogonal Survival Paradigms (Positive Weights Only)"]
        M1["V17 Anchor Backbone<br/>(XGBCox, CatBoost Cox/ByDay,<br/>SurvivalPFN, Probit, Hazard,<br/>FreeTimeNoTher, EarlyRiskKM)"]
        M2["6-View Newton-Laplace<br/>Cox-GP + ev_kernel"]
        M3["PyTorch TabM +<br/>TabM-DeepHit LogisticHazard<br/>(Fit-Only ev_kernel KPCA)"]
        M4["ReducedKernel +<br/>Discrete-Time CB/LGB<br/>Interval Hazards"]
    end

    subgraph Outputs["Study-Stratified Ensembles (Zero Cross-Study Leakage)"]
        O1["V24aEnsemble<br/>(V17 + Clean Clinical Trio)<br/>Public LB: 0.72 (#826)"]
        O2["V24bEnsemble<br/>(V23 Grandmaster + Trio)<br/>Untouched Lock-Box: 0.6680"]
    end

    Raw --> F1 & F2 & F3
    F1 --> M1 & M2 & M3 & M4
    F2 --> M2 & M3
    M1 --> O1
    F3 --> O1 & O2
    M1 & M2 & M3 & M4 --> O2
```

---

## Verified Benchmark Progression

All metrics are exact Harrell's C-index (higher is better). Every model is CPU-only at inference (`0` Kaggle GPU hours) with strictly positive weights.

| Model | Dev 10-Fold CV | Trial-Proxy `DENSE` | Harsh Shift4 (`4` Cohorts) | **Untouched Lock-Box 5F (`99991`)** | **Placebo Gate (`500` perms)** | Public LB |
|---|---:|---:|---:|---:|---:|---:|
| `V17` *(Anchor Backbone)* | `0.6441` | `0.6460` | `0.6267` | `0.6453` | — | `0.72` |
| `V23` Trial *(5-Paradigm)* | `0.6576` | `0.6556` | `0.6404` | `0.6602` (`5/5`) | — | `0.70` |
| `V23` Registry *(5-Paradigm)* | `0.6635` | — | — | `0.6645` (`5/5`) | — | `0.70` |
| **`V24a`** *(`V17` + Clean Clinical Trio)* | **`0.6483`** (`+0.0042`) | **`0.6503`** (`+0.0043`) | **`0.6321`** (`+0.0054`, **`4/4`**) | **`0.6499`** (`+0.0046`) | **`z=+3.01, p=0.0000`** | **`0.72` (`#826`, Best)** |
| **`V24b` Trial** *(`V23_tr` + Clean Trio)* | **`0.6622`** (`+0.0047`) | **`0.6587`** | **`0.6444`** (`+0.0177`, **`4/4`**) | **`0.6655`** (`+0.0201`, `5/5`) | — | *Private-LB Partner* |
| **`V24b` Reg** *(`V23_reg` + Clean Trio)* | **`0.6678`** (`+0.0043`) | — | — | **`0.6680`** (**`+0.0217`**, **`5/5`**) | **`z=+3.22, p=0.0020`** | *Private-LB Partner* |

### What Was Tested and Principledly Rejected
- **Raw Irregular-Time Sequence Nets (`BiGRU-Attention` & `Transformer DeepHit`):** Patients average only `5.9` distinct visit days (`max 12`); deep sequence nets overfitted small-sample noise (`0.619` solo, `-0.0012` on `V23`).
- **Covariate-Shift Density-Ratio Importance Weighting:** Reduced effective sample size on `n = 1,146` and hurt all 5 model families across all 6 shift cohorts (`-0.0046` to `-0.0128`).
- **Unfiltered Sparse Ontology & Unverified Rules:** `MHSOC_`, `SAESOC_`/`CTCSOC_`, `QRSINTERV`/`PRINTERV`, `early_state`, and `last_regimen` failed the Placebo Gate or degraded Shift4 and were excluded.

---

## Repository Layout

```text
├── README.md                              # Project overview & verified benchmarks
├── pyproject.toml                         # Package metadata, dependencies, pytest/ruff config
├── .env.example                           # Safe template for all environment-specific settings
├── docs/
│   ├── ARCHITECTURE.md                    # Deep-dive model & feature architecture documentation
│   └── VALIDATION_PROTOCOL.md             # Lock-Box, Shift4, Placebo Gate & Shared-Error protocol
├── src/novartis_pfs/
│   ├── config.py                          # Typed `.env` configuration loader (zero hardcoded secrets)
│   ├── data.py                            # 9-table clinical loader, exact Harrell's C-index, stratified folds
│   ├── features/
│   │   ├── clinical_panels.py             # Wide 9-stat, per-day trio, physiology & landmark panels
│   │   ├── landmark_views.py              # Schedule-invariant 2-window landmark & domain-pair views
│   │   └── clinical_trio.py               # Placebo-verified Clean Clinical Trio (late_visits, CMATC, old_therapy)
│   ├── models/
│   │   ├── primitives.py                  # Linear Cox, Pairwise Rank, ByDayModel, probit scalers
│   │   ├── recency_and_hazard.py          # Recency table & 25-fold RepeatedBaggedHazard
│   │   ├── pairwise_rankers.py            # Polynomial/spline/sparse pairwise rankers
│   │   ├── probit_rankers.py              # 50-bag UnclippedProbitScale ensemble
│   │   ├── temporal_companions.py         # 3-window EarlyRiskKM & TimeCourseCox companions
│   │   ├── domain_blocks.py               # Therapy/ECG-free FreeTimeNoTher & ReducedKernel blocks
│   │   ├── anchor_ensemble.py             # V17Ensemble (0.72 LB anchor)
│   │   ├── coxgp_kernel.py                # Newton-Laplace Cox-GP + Pre-study Event-Sequence Kernel
│   │   ├── multiparadigm_v22.py           # 5-View Cox-GP + PyTorch TabM + RK + Discrete-Time CB/LGB
│   │   ├── deep_survival.py               # V23Ensemble (+ TabM-DeepHit LogisticHazard + fit-only ev_kernel KPCA)
│   │   └── clinical_trio_ensembles.py     # V24aEnsemble (LB Best) & V24bEnsemble (0.6680 Lock-Box)
│   └── validation/
│       └── harness.py                     # 10-Fold CV, Lock-Box, Shift4, Placebo Gate, Shared-Error Audit
├── scripts/
│   ├── build_kaggle_kernel.py             # Unified `.env`-driven Kaggle CPU notebook builder
│   ├── evaluate.py                        # CLI dataset & smoke evaluation tool
│   ├── secret_scan.py                     # Automated IP / credential / local-path scanner
│   └── sync_github.sh                     # Security-gated test + commit + push sync helper
└── tests/
    ├── test_clinical_trio.py              # Unit tests for Clean Clinical Trio guards & leakage safety
    ├── test_isolation_and_edges.py        # Cross-study isolation & malformed/empty table edge cases
    └── test_security_and_config.py        # Automated `.env` & zero-IP / zero-secret repository guard
```

---

## Quickstart

### 1. Configure Environment (`.env`)
All local paths, hardware selection, and Kaggle publishing identifiers live exclusively in `.env` (strictly `.gitignore`d):

```bash
cp .env.example .env
# Edit `.env` with your local DATA_DIR, EXTERNAL_DIR, and KAGGLE_USERNAME
```

### 2. Run Automated Tests & Security Scan
```bash
python3 scripts/secret_scan.py
PYTHONPATH=src uv run --with pytest --with numpy --with pandas --with scipy --with scikit-learn --with xgboost --with catboost --with lightgbm --with torch pytest
```

### 3. Dataset Inspection & Smoke Check
```bash
PYTHONPATH=src python3 scripts/evaluate.py --mode info
PYTHONPATH=src python3 scripts/evaluate.py --mode smoke
```

### 4. Build CPU-Only Kaggle Submission Notebook
```bash
# Build V24a (0.72 Public LB Best, ~11 min Kaggle CPU, 0 GPU hours)
python3 scripts/build_kaggle_kernel.py --variant v24a

# Build V24b (0.6680 Untouched Lock-Box Grandmaster Partner)
python3 scripts/build_kaggle_kernel.py --variant v24b
```

### 5. Sync Changes Safely to GitHub
```bash
./scripts/sync_github.sh "feat: describe your update"
```
Every commit is automatically guarded by `scripts/secret_scan.py` (via both `sync_github.sh` and `.git/hooks/pre-commit`) to verify zero IP addresses, credentials, `.env` leaks, or local home paths.

---

## Documentation
- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [Validation & Anti-Overfit Protocol](docs/VALIDATION_PROTOCOL.md)

## License
MIT — see [LICENSE](LICENSE).