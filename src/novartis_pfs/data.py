"""Data loading, survival metrics, and stratified cross-validation utilities.

Handles the 9-table clinical dataset schema (patient baseline table plus 8
longitudinal visit and prior-therapy subtables) and implements exact
Harrell's Concordance Index (C-index) with tie handling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping
import numpy as np
import pandas as pd

PATIENT_ID = "USUBJID"
SUBTABLES: tuple[str, ...] = (
    "VS",
    "ECOG",
    "ECG",
    "QS1",
    "QS2",
    "PriorMED",
    "PriorRAD",
    "PriorSUR",
)
VISIT_DAY_COLS: dict[str, str] = {
    "VS": "VSTESTDAY",
    "ECG": "ECGDAY",
    "ECOG": "ECOGDAY",
    "QS1": "QSDAY",
    "QS2": "QSDAY",
}


def load_split(data_dir: str | Path, split: str = "train") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load the baseline patient table and all 8 longitudinal subtables for a split.

    Missing subtables are gracefully represented as empty DataFrames containing
    only the `USUBJID` column so downstream pipelines remain schema-safe.
    """
    root = Path(data_dir)
    main = pd.read_csv(root / f"{split}.csv")
    tabs: dict[str, pd.DataFrame] = {}
    for name in SUBTABLES:
        path = root / split / f"{name}.csv"
        tabs[name] = pd.read_csv(path) if path.is_file() else pd.DataFrame({PATIENT_ID: []})
    return main, tabs


def subset_patients(
    main: pd.DataFrame,
    tabs: Mapping[str, pd.DataFrame],
    indices: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Slice both the baseline patient frame and all 8 subtables to `indices`."""
    sub = main.iloc[indices].reset_index(drop=True)
    keep_ids = set(sub[PATIENT_ID])
    sub_tabs = {
        name: df[df[PATIENT_ID].isin(keep_ids)].reset_index(drop=True)
        for name, df in tabs.items()
    }
    return sub, sub_tabs


def harrell_cindex(times: np.ndarray, risk: np.ndarray, events: np.ndarray) -> float:
    """Compute exact Harrell's C-index (higher risk = earlier progression).

    Comparable pairs (i, j) satisfy: event_i == 1 and either time_j > time_i
    or (time_j == time_i and event_j == 0). Ties in predicted risk count 0.5.
    """
    t = np.asarray(times, dtype=float)
    r = np.asarray(risk, dtype=float)
    e = np.asarray(events, dtype=int)
    concordant = 0.0
    comparable = 0.0
    for i in np.flatnonzero(e == 1):
        later = (t > t[i]) | ((t == t[i]) & (e == 0))
        if not np.any(later):
            continue
        diff = r[i] - r[later]
        concordant += float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
        comparable += float(np.sum(later))
    return concordant / comparable if comparable > 0.0 else 0.5


def stratified_event_folds(events: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Deterministic event-stratified K-fold assignment array in `0 .. n_splits - 1`."""
    e = np.asarray(events, dtype=int)
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(len(e), dtype=int)
    for label in (0, 1):
        idx = rng.permutation(np.flatnonzero(e == label))
        fold_ids[idx] = np.arange(len(idx)) % n_splits
    return fold_ids
