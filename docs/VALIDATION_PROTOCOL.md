# Validation & Anti-Overfit Protocol

This project enforces a four-layer local validation protocol (`src/novartis_pfs/validation/harness.py`) so that modeling decisions generalize to unseen Private LB patients rather than memorizing Public LB noise.

---

## 1. Why Public LB Alone Is Unreliable Here

The Public LB contains only **~322 patients** (`~121` Trial + `~201` Registry) and rounds C-index to 2 decimal places (`0.72`, `0.73`). On `n = 322`, a single unchanged model exhibits a 90% sampling spread of roughly `±0.03`, and two genuinely different clean models differing by `0.01` on Public LB retain that ordering on Private LB only ~60% of the time.

Consequently, **no model change is accepted based on Public LB alone** and **negative ensemble weights / test-time fitting / LB probing are strictly prohibited**.

---

## 2. Four-Layer Acceptance Gate

Every feature block or model family must pass all four gates:

### Gate 1 — Multi-Seed 10-Fold Stratified CV (`SEEDS_DEV = (25000, 25001)`)
- Two independent 5-fold event-stratified splits (`10` total folds), evaluated both on full `n = 1,146` patients and on the `DENSE` clinical-trial eligibility proxy (`n = 545`, `ECOG <= 1`, `STAGEBSL == 8`, known `RECSTATUS2` & `HISTGRAD`, all 5 visit tables present).
- All scalers, IDF weights, KPCA bases, and survival parameters are fit strictly on training folds.

### Gate 2 — 4 Harsh Out-of-Distribution Shift Cohorts (`Shift4`)
Models are trained on the complement `~mask` and evaluated out-of-distribution on `mask`:
- **`regular` (`n = 345`):** Trial-eligible patients with dense Day 70–99 multi-modality follow-up.
- **`sparse` (`n = 169`):** Trial-eligible patients with sparse late follow-up (`< 2` modalities after Day 64).
- **`matched` (`n = 287`):** Trial-eligible, `THERAPY2 == 1`, de novo Stage IV (`STAGEINIT == 8`) — hardest Trial-like cohort (`V17` scores `0.5680`, while `V24b` reaches `0.6444` Mean4).
- **`other` (`n = 276`):** Alternative backbone therapy (`~THERAPY2`).

### Gate 3 — 500-Permutation Joint Placebo Gate & Shared-Error Audit
- Randomly permutes candidate signal vectors across patients 500 times and measures whether the true gain significantly exceeds the null permutation distribution (`z > 2.5`, `p < 0.01`).
- Verifies whether the candidate beats chance (`> 0.5000`) specifically on the **`120,280` shared-error pairs** where both `V17` and `V23` rank the patient pair incorrectly.

**Clean Clinical Trio Placebo Gate Results:**
- On `V17`: real delta **`+0.0042`** vs placebo `-0.0019 ± 0.0020` → **`z = +3.01, p = 0.0000`** (`0 / 500` permutations beat it).
- On `V23`: real delta **`+0.0043`** vs placebo `-0.0024 ± 0.0021` → **`z = +3.22, p = 0.0020`**.

### Gate 4 — Permanent Untouched Lock-Box 5-Fold CV (`SEED_LOCKBOX = 99991`)
- A fresh 5-fold stratified split (`seed = 99991`) never touched during feature selection or hyperparameter tuning across `v1–v23`.
- Verified zero selection-bias decay:
  - `V17` → `V24a`: `+0.0042` Dev 10F → **`+0.0046` Untouched Lock-Box** (`0.6453 → 0.6499`)
  - `V23_reg` → `V24b_reg`: `+0.0043` Dev 10F → **`0.6680` Untouched Lock-Box (`+0.0217` vs `V17`, `5/5` folds)**

---

## 3. Private LB Portfolio Strategy

Because Private LB rewards genuine out-of-sample generalization across both study domains, our two final selections are deliberately orthogonal:
1. **`V24aEnsemble` (`0.72` Public LB `#826`):** Anchored on `V17` + Clean Clinical Trio for maximum stability on interventional clinical trials (`STUDYTYPE=1`).
2. **`V24bEnsemble` (`0.6680` Untouched Lock-Box CV):** Full 5-paradigm multi-scale Cox-GP + PyTorch TabM + TabM-DeepHit + Clean Clinical Trio for maximum accuracy across heterogeneous registries and hard Trial-proxy shifts (`matched` & `Shift4`).
