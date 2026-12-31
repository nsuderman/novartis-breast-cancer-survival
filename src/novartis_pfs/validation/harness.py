"""Anti-overfit validation suite: Lock-Box CV, Domain-Shift Cohorts, Placebo Gate, and Shared-Error Audit.

Implements the four-layer validation discipline used to prevent Public LB overfitting:
  1. Multi-seed 10-fold stratified CV (`SEEDS_DEV = (25000, 25001)`).
  2. Permanent untouched Lock-Box 5-fold CV (`SEED_LOCKBOX = 99991`, never used for tuning).
  3. 4 Harsh Domain-Shift Cohorts (`regular`, `sparse`, `matched`, `other`) plus Trial-proxy `DENSE`.
  4. Permutation Placebo Gate & Shared-Error Pair forensic audit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from novartis_pfs.data import PATIENT_ID, VISIT_DAY_COLS, harrell_cindex, stratified_event_folds
from novartis_pfs.models.primitives import probit_scores

SEEDS_DEV: tuple[int, ...] = (25000, 25001)
SEED_LOCKBOX: int = 99991


def build_dense_trial_proxy_mask(main: pd.DataFrame, tabs: Mapping[str, pd.DataFrame]) -> np.ndarray:
    """Identify patients closely resembling interventional clinical-trial eligibility."""
    ids = main[PATIENT_ID]
    has_all5 = (
        ids.isin(tabs["VS"][PATIENT_ID])
        & ids.isin(tabs["ECOG"][PATIENT_ID])
        & ids.isin(tabs["ECG"][PATIENT_ID])
        & ids.isin(tabs["QS1"][PATIENT_ID])
        & ids.isin(tabs["QS2"][PATIENT_ID])
    ).to_numpy()
    ecog0 = (
        tabs["ECOG"]
        .sort_values([PATIENT_ID, "ECOGDAY"])
        .groupby(PATIENT_ID)
        .ECOG.first()
        .reindex(ids)
        .to_numpy()
    )
    return (
        (np.nan_to_num(ecog0, nan=0.0) <= 1)
        & (main.STAGEBSL.to_numpy() == 8)
        & main.RECSTATUS2.notna().to_numpy()
        & main.HISTGRAD.replace(99, np.nan).notna().to_numpy()
        & has_all5
    )


def build_shift_cohorts(main: pd.DataFrame, tabs: Mapping[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """Construct the 6 harsh out-of-distribution evaluation cohorts."""
    ids = main[PATIENT_ID]
    baseline_ecog = tabs["ECOG"].sort_values("ECOGDAY").groupby(PATIENT_ID).ECOG.first()
    prior = tabs["PriorMED"]
    exclude = prior.loc[prior.PTMEDNAM.isin([5, 6]) & prior.PTMEDSET.eq(3), PATIENT_ID]
    eligible = (
        ids.map(baseline_ecog).fillna(0).le(1)
        & main.RECSTATUS1.ne(1)
        & main.META.eq(1)
        & main.AGEGROUP.le(4)
        & ~ids.isin(exclude)
    )

    def _seen(table: str, lower_day: int) -> pd.Series:
        day_col = VISIT_DAY_COLS[table]
        return ids.isin(tabs[table].loc[tabs[table][day_col].between(lower_day, 99), PATIENT_ID]).astype(int)

    late = sum(_seen(k, 70) for k in ("VS", "ECG", "ECOG", "QS1"))
    any_end = sum(_seen(k, 64) for k in ("VS", "ECG", "ECOG", "QS1", "QS2"))
    th2 = main.THERAPY2.eq(1)

    return {
        "regular": (eligible & (late >= 3)).to_numpy(),
        "sparse": (eligible & (any_end < 2)).to_numpy(),
        "matched": (eligible & th2 & main.STAGEINIT.eq(8)).to_numpy(),
        "other": (~th2).to_numpy(),
        "denovo": main.STAGEINIT.eq(8).to_numpy(),
        "recurr": main.STAGEINIT.lt(8).to_numpy(),
    }


def evaluate_oof(
    oof: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    seeds: tuple[int, ...] = SEEDS_DEV,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return fold-by-fold Harrell's C-index across all `(seed, fold)` splits."""
    scores: list[float] = []
    for si, seed in enumerate(seeds):
        fold_ids = stratified_event_folds(events, n_splits=5, seed=seed)
        for j in range(5):
            m = (fold_ids == j) if mask is None else ((fold_ids == j) & mask)
            scores.append(harrell_cindex(times[m], oof[si, m], events[m]))
    return np.asarray(scores, dtype=float)


@dataclass(frozen=True)
class PlaceboGateResult:
    """Statistical verdict from a permutation placebo test."""

    baseline_mean: float
    real_mean: float
    delta: float
    fold_wins: int
    n_folds: int
    placebo_mean: float
    placebo_std: float
    z_score: float
    p_value: float


def run_placebo_gate(
    base_oof: np.ndarray,
    transform_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    times: np.ndarray,
    events: np.ndarray,
    seeds: tuple[int, ...] = SEEDS_DEV,
    n_permutations: int = 500,
    rng_seed: int = 2026,
) -> PlaceboGateResult:
    """Verify that `transform_fn(base_slice, row_idx)` beats random row permutations.

    Parameters
    ----------
    base_oof : np.ndarray, shape (n_seeds, n_patients)
        Out-of-fold baseline risk predictions.
    transform_fn : callable
        Takes `(base_slice, perm_indices)` for a validation fold and returns the
        updated risk ranking for that fold.
    """
    n_patients = len(events)
    base_scores = evaluate_oof(base_oof, times, events, seeds=seeds)

    def _score_with_perm(perm: np.ndarray) -> np.ndarray:
        out = np.zeros_like(base_oof)
        for si, seed in enumerate(seeds):
            fold_ids = stratified_event_folds(events, n_splits=5, seed=seed)
            for j in range(5):
                idx = np.flatnonzero(fold_ids == j)
                out[si, idx] = rankdata(transform_fn(base_oof[si, idx], perm[idx])) / len(idx)
        return evaluate_oof(out, times, events, seeds=seeds)

    identity = np.arange(n_patients)
    real_scores = _score_with_perm(identity)
    real_delta = float(real_scores.mean() - base_scores.mean())
    wins = int(np.sum(real_scores > base_scores))

    rng = np.random.default_rng(rng_seed)
    perm_deltas = np.empty(n_permutations, dtype=float)
    for k in range(n_permutations):
        perm_deltas[k] = float(_score_with_perm(rng.permutation(n_patients)).mean() - base_scores.mean())

    z_score = (real_delta - float(perm_deltas.mean())) / max(float(perm_deltas.std()), 1e-9)
    p_value = float(np.mean(perm_deltas >= real_delta))
    return PlaceboGateResult(
        baseline_mean=float(base_scores.mean()),
        real_mean=float(real_scores.mean()),
        delta=real_delta,
        fold_wins=wins,
        n_folds=len(base_scores),
        placebo_mean=float(perm_deltas.mean()),
        placebo_std=float(perm_deltas.std()),
        z_score=float(z_score),
        p_value=p_value,
    )


def shared_error_pair_accuracy(
    candidate: np.ndarray,
    anchor_a: np.ndarray,
    anchor_b: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> tuple[float, float, int]:
    """Measure concordance of `candidate` overall and on pairs where BOTH anchors fail."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    p_i_parts, p_j_parts = [], []
    for i in np.flatnonzero(e == 1):
        js = np.flatnonzero((t > t[i]) | ((t == t[i]) & (e == 0)))
        if len(js):
            p_i_parts.append(np.full(len(js), i, dtype=np.int32))
            p_j_parts.append(js.astype(np.int32))
    p_i = np.concatenate(p_i_parts)
    p_j = np.concatenate(p_j_parts)

    both_wrong = (anchor_a[p_i] < anchor_a[p_j]) & (anchor_b[p_i] < anchor_b[p_j])
    cand_all = float(np.mean((candidate[p_i] > candidate[p_j]) + 0.5 * (candidate[p_i] == candidate[p_j])))
    cand_err = float(
        np.mean(
            (candidate[p_i[both_wrong]] > candidate[p_j[both_wrong]])
            + 0.5 * (candidate[p_i[both_wrong]] == candidate[p_j[both_wrong]])
        )
    )
    return cand_all, cand_err, int(both_wrong.sum())
