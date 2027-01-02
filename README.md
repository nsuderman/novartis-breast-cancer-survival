# Novartis Breast Cancer Progression-Free Survival (PFS)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Models](https://img.shields.io/badge/Models-Cox--GP%20%7C%20TabM--DeepHit-10b981.svg)](#)
[![Validation](https://img.shields.io/badge/Validation-500--Perm%20Placebo%20Gate-f59e0b.svg)](docs/VALIDATION_PROTOCOL.md)

![Breast Cancer PFS Survival Banner](assets/banner.jpg)

A clean, production-structured, anti-overfit survival analysis framework for predicting **Breast Cancer Progression-Free Survival (PFS)** beyond a Day-99 clinical landmark across mismatched study domains (`STUDYTYPE=1` interventional clinical trials vs `STUDYTYPE=2` observational registries).

- **Best Public Leaderboard:** **`0.72` — Rank `#839 / 5,296` (top `15.8%`)** via `V24aEnsemble` (`v24a-strong`) *(100% clean, positive-only weights, zero LB probing, zero test-row fitting, CPU-only inference)*
- **Next Verified Upgrade Ready for Submission:** **`V26ClinicalEnsemble` (`v26a` / `v26b`)** — `100% V17` backbone + **Alias-Safe Clean Clinical Nonet** (immune to the 57 hidden trial-only `CMATC_*` alias columns) + **8% Zero-Training Published Ribociclib Priors** (`p = 0.0040` incremental Placebo Gate, **`+0.0071` across `10/10` Dev folds**, **`+0.0088` across `4/4` Shift4**, **`0.6570 / 0.6579` Lock-Box**, **`93.2%` Public LB bootstrap win rate**)
- **Highest Honest Cross-Validation:** **`0.6699` Registry Dev CV / `0.6716` Registry & `0.6592` Trial Permanent Untouched Lock-Box 5-Fold CV** via `V25SplitEnsemble` (`v25-ipcw-split`, Private-LB Grandmaster partner)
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

![Architecture Diagram](assets/architecture.png)

---

## Verified Benchmark Progression

All metrics are exact Harrell's C-index (higher is better). Every model is CPU-only at inference (`0` Kaggle GPU hours) with strictly positive weights.

| Model | Dev 10-Fold CV | Trial-Proxy `DENSE` | Harsh Shift4 (`4` Cohorts) | **Untouched Lock-Box 5F (`99991`)** | **Placebo Gate (`500` perms)** | Public LB |
|---|---:|---:|---:|---:|---:|---:|
| `V17` *(Anchor Backbone)* | `0.6441` | `0.6460` | `0.6267` | `0.6453` | — | `0.72` |
| `V23` Trial *(5-Paradigm)* | `0.6576` | `0.6556` | `0.6404` | `0.6602` (`5/5`) | — | `0.70` |
| `V23` Registry *(5-Paradigm)* | `0.6635` | — | — | `0.6645` (`5/5`) | — | `0.70` |
| **`V24a`** *(`V17` + Clean Trio `0.25/0.40/0.08`)* | `0.6483` (`+0.0042`) | `0.6503` (`+0.0043`) | `0.6321` (`+0.0054`, `4/4`) | `0.6499` (`+0.0046`) | **`z=+3.01, p=0.0000`** | `0.72` *(beat V17)* |
| **`V24a-strong`** *(`V17` + Clean Trio `0.30/0.45/0.10`)* | `0.6484` (`+0.0043`) | `0.6497` (`+0.0037`) | `0.6329` (`+0.0063`, `4/4`) | `0.6501` (`+0.0048`) | — | **`0.72` (`#839`, Best)** |
| `V24dh` *(`85% V17 + 15% TabM-DH` + Trio)* | `0.6508` (`+0.0067`) | `0.6513` (`+0.0053`) | `0.6343` (`+0.0076`, `4/4`) | `0.6528` (`+0.0075`, `4/5`) | — | `0.71` |
| `V24b` *(`V23` Grandmaster + Clean Trio)* | `0.6678` (`+0.0043`) | — | `0.6444` (`+0.0177`, `4/4`) | `0.6680` (`+0.0217`, `5/5`) | **`z=+3.22, p=0.0020`** | `0.69` |
| **`V25-pure-ipcw`** *(`80% V17 + 20% IPCW-RKHS` + Cal. Nonet, `0 ev`)* | `0.6561` (`+0.0078`) | **`0.6573`** *(LB D)* | `0.6415` (`+0.0085`, `4/4`) | `0.6572` *(Tr)* / `0.6568` *(Reg)* | **`z=+3.70, p=0.0000`** | `0.71` |
| **`V25-split`** *(Trial=`V17`+Nonet, Reg=`20/80 V25b-4P` exp)* | **`0.6699`** *(Reg)* | `0.6555` *(Tr)* | **`0.6531`** *(Reg)* / `0.6414` *(Tr)* | **`0.6716`** *(Reg)* / `0.6547` *(Tr)* | **`z=+3.54, p=0.0000`** | `0.70` |
| **`V25-ipcw-split`** *(Trial=`70/30 IPCW-RKHS`, Reg=`20/80 4P`)* | **`0.6699`** *(Reg)* | **`0.6592`** *(Tr)* | **`0.6531`** *(Reg)* / `0.6448` *(Tr)* | **`0.6716`** *(Reg)* / **`0.6592`** *(Tr)* | **`p=0.0000`** | `0.70` *(Private-LB Partner)* |
| **`V26b`** *(`100% V17` + Cal. Alias-Safe Nonet + `8%` LitPrior)* | `0.6548` (`+0.0064`, `10/10`) | `0.6540` *(LB D)* | `0.6393` (`+0.0064`, `4/4`) | `0.6557` *(Tr)* / `0.6563` *(Reg)* | **`z=+2.33, p=0.0040`** | *Ready (91.2% beat)* |
| **`V26a`** *(`100% V17` + Full Alias-Safe Nonet + `8%` LitPrior)* | **`0.6555`** (`+0.0071`, `10/10`) | **`0.6549`** *(LB D)* | **`0.6417`** (`+0.0088`, `4/4`) | **`0.6570`** *(Tr)* / **`0.6579`** *(Reg)* | **`z=+2.33, p=0.0040`** | *Ready (93.2% beat)* |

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
│   │   └── clinical_trio.py               # Placebo-verified Clean Clinical Trio/Nonet + Zero-Training Ribociclib Priors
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
│   │   ├── ipcw_rkhs.py                   # Trial-safe 0-ev_kernel Multi-Horizon IPCW-Brier RKHS
│   │   └── clinical_trio_ensembles.py     # V24a/V24b, V25Split/PureIPCW, and V26ClinicalEnsemble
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
# Build V26a (100% V17 + Alias-Safe Nonet + 8% Published Ribociclib Priors, ~10.5 min CPU, 0 GPU hours)
uv run python scripts/build_kaggle_kernel.py --variant v26a

# Build V26b (Calibrated Alias-Safe Nonet + 8% Published Ribociclib Priors)
uv run python scripts/build_kaggle_kernel.py --variant v26b

# Build V25-ipcw-split (0.6716 Reg / 0.6592 Trial Untouched Lock-Box Private-LB Partner)
uv run python scripts/build_kaggle_kernel.py --variant v25-ipcw-split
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