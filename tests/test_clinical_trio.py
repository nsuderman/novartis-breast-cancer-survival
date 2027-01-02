"""Unit tests for the Clean Clinical Trio (guards, NoECG fallback, and fit-only CMATC)."""
import numpy as np
import pandas as pd

from novartis_pfs.features.clinical_trio import (
    CMATCCoxBlock,
    apply_clinical_nonet,
    apply_clinical_trio,
    compute_clinical_nonet_flags,
    compute_late_visits,
    compute_old_therapy,
    compute_protocol_dropoff,
)


def _synthetic_cohort(n: int = 30):
    ids = [f"P{i:03d}" for i in range(n)]
    base = pd.DataFrame({"USUBJID": ids})
    for k in range(1, 10):
        base[f"CMATC_{k}"] = (np.arange(n) % (k + 1) == 0).astype(float)

    # First half has active Day 80 visits across VS, ECOG, QS1 (no ECG); second half has Day 20 only
    rows_vs, rows_ecog, rows_qs1 = [], [], []
    for i, uid in enumerate(ids):
        day = 85 if i < n // 2 else 20
        rows_vs.append({"USUBJID": uid, "VSTESTDAY": day})
        rows_ecog.append({"USUBJID": uid, "ECOGDAY": day})
        rows_qs1.append({"USUBJID": uid, "QSDAY": day})

    # Two patients (6.7% <= 15%) have open prior med started < -365
    prior_med = pd.DataFrame(
        [
            {"USUBJID": ids[0], "PTMEDSTARTDAY": -500, "PTMEDENDDAY": np.nan},
            {"USUBJID": ids[1], "PTMEDSTARTDAY": -420, "PTMEDENDDAY": np.nan},
            {"USUBJID": ids[2], "PTMEDSTARTDAY": -100, "PTMEDENDDAY": np.nan},  # too recent
            {"USUBJID": ids[3], "PTMEDSTARTDAY": -600, "PTMEDENDDAY": -50},     # already ended
        ]
    )
    tabs = {
        "VS": pd.DataFrame(rows_vs),
        "ECOG": pd.DataFrame(rows_ecog),
        "ECG": pd.DataFrame({"USUBJID": [], "ECGDAY": []}),
        "QS1": pd.DataFrame(rows_qs1),
        "PriorMED": prior_med,
    }
    return base, tabs


def test_late_visits_automatic_noecg_fallback():
    base, tabs = _synthetic_cohort(30)
    sig = compute_late_visits(base, tabs)
    # First 15 patients have >=3 modalities (VS/ECOG/QS1) on Day 85 -> -1.0 (lower risk)
    assert np.all(sig[:15] == -1.0)
    assert np.all(sig[15:] == 0.0)


def test_old_therapy_prevalence_guard():
    base, tabs = _synthetic_cohort(30)
    flag = compute_old_therapy(base, tabs, max_prev=0.15)
    assert flag[0] == 1.0 and flag[1] == 1.0
    assert flag[2] == 0.0 and flag[3] == 0.0

    # If prevalence exceeds max_prev (e.g., generic missing end dates), guard disables flag cleanly
    all_open = pd.DataFrame(
        [{"USUBJID": u, "PTMEDSTARTDAY": -500, "PTMEDENDDAY": np.nan} for u in base["USUBJID"][:10]]
    )
    tabs_noisy = {**tabs, "PriorMED": all_open}
    guarded = compute_old_therapy(base, tabs_noisy, max_prev=0.15)
    assert np.all(guarded == 0.0)


def test_cmatc_block_handles_missing_test_columns():
    base, _ = _synthetic_cohort(40)
    rng = np.random.default_rng(7)
    times = rng.uniform(120, 1200, size=len(base))
    events = rng.integers(0, 2, size=len(base))

    blk = CMATCCoxBlock(l2=30.0, min_nz=4).fit(base, times, events)
    assert len(blk.cols_) >= 3

    # Test dataframe missing half the CMATC columns must still produce finite predictions
    te_partial = base.drop(columns=blk.cols_[:2])
    scores = blk.predict_raw(te_partial)
    assert scores.shape == (len(base),)
    assert np.isfinite(scores).all()


def test_apply_clinical_trio_small_cohort_noop():
    base_pred = np.linspace(0.1, 0.9, 6)
    out = apply_clinical_trio(
        base_pred, np.zeros(6), np.ones(6), np.arange(6, dtype=float), min_rows=10
    )
    assert np.isfinite(out).all()
    assert np.allclose(out, np.linspace(1 / 6, 1.0, 6))


def test_protocol_dropoff_and_nonet_flags():
    base, tabs = _synthetic_cohort(30)
    # Add CMATC escalation + QS2 spike + narrow pulse pressure + W2->W3 dropout
    base["CMATC_1"] = 0.0
    base.loc[0, "CMATC_1"] = 3.0
    base["CMCOUNT"] = base[[c for c in base.columns if c.startswith("CMATC_")]].sum(axis=1)
    tabs["QS2"] = pd.DataFrame([
        {"USUBJID": "P001", "QSDAY": 1, "SCORE4": 10.0},
        {"USUBJID": "P001", "QSDAY": 60, "SCORE4": 25.0},
    ])
    tabs["VS"] = pd.concat([
        tabs["VS"],
        pd.DataFrame([
            {"USUBJID": "P002", "VSTESTDAY": 45, "SYSBP": 105.0, "DIABP": 75.0},
            {"USUBJID": "P020", "VSTESTDAY": 50, "SYSBP": 120.0, "DIABP": 70.0},
        ]),
    ], ignore_index=True)
    tabs["ECOG"] = pd.concat([
        tabs["ECOG"],
        pd.DataFrame([{"USUBJID": "P020", "ECOGDAY": 50}]),
    ], ignore_index=True)

    late = compute_late_visits(base, tabs)
    drop = compute_protocol_dropoff(base, tabs, late)
    flags = compute_clinical_nonet_flags(base, tabs)

    assert drop.shape == (30,) and np.isfinite(drop).all()
    assert flags[0] >= 0.18  # max_cmatc >= 3
    assert flags[1] >= 0.14  # SCORE4 spike >= 10
    assert flags[2] >= 0.12  # pulse pressure 105 - 75 = 30 < 40
    assert flags[20] >= 0.16  # W2 active -> W3 VS+ECOG dropout

    fused = apply_clinical_nonet(np.linspace(0.1, 0.9, 30), base, tabs, np.zeros(30))
    assert fused.shape == (30,) and np.isfinite(fused).all()

