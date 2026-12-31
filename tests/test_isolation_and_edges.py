"""Cross-study isolation and edge-case tests for Harrell's C-index, data loading, and Clean Trio fusion."""
import numpy as np
import pandas as pd

from novartis_pfs.data import harrell_cindex, stratified_event_folds
from novartis_pfs.features.clinical_trio import (
    apply_clinical_trio,
    compute_late_visits,
    compute_old_therapy,
)


def test_harrell_cindex_perfect_and_inverse():
    times = np.array([100.0, 200.0, 300.0, 400.0])
    events = np.array([1, 1, 1, 0])
    perfect_risk = np.array([0.9, 0.7, 0.4, 0.1])
    inverse_risk = -perfect_risk
    tied_risk = np.ones(4)

    assert harrell_cindex(times, perfect_risk, events) == 1.0
    assert harrell_cindex(times, inverse_risk, events) == 0.0
    assert harrell_cindex(times, tied_risk, events) == 0.5


def test_stratified_event_folds_deterministic_and_balanced():
    events = np.array([0] * 50 + [1] * 50)
    f1 = stratified_event_folds(events, n_splits=5, seed=99991)
    f2 = stratified_event_folds(events, n_splits=5, seed=99991)
    assert np.array_equal(f1, f2)
    for fold in range(5):
        mask = f1 == fold
        assert mask.sum() == 20
        assert events[mask].sum() == 10


def test_empty_tables_and_single_row_edge_cases():
    base1 = pd.DataFrame({"USUBJID": ["ONLY_ONE"]})
    empty_tabs = {k: pd.DataFrame({"USUBJID": []}) for k in ("VS", "ECOG", "ECG", "QS1", "PriorMED")}

    assert compute_late_visits(base1, empty_tabs).tolist() == [0.0]
    assert compute_old_therapy(base1, empty_tabs).tolist() == [0.0]
    out = apply_clinical_trio(np.array([0.5]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert out.shape == (1,) and np.isfinite(out).all()
