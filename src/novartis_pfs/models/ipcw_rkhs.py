"""Trial-Safe Multi-Ridge Multi-Horizon IPCW-Weighted Kernel Brier Score (RKHS).

Implements a strictly `0-ev_kernel`, `0-ECG`, `0-THERAPY`, `0-SAE`, `0-max/min`
closed-form proper-scoring-rule survival model trained on schedule-invariant
3-window clinical features (`_feats_shift_safe_v19`) plus a fit-only `CMATC_*`
IDF-Cosine kernel across 6 horizons `(180, 365, 547, 730, 1095, 1460d)`.

Unlike Cox partial likelihood (exponential risk weights sensitive to registry
censoring), IPCW-weighted Kernel Brier regression optimizes a bounded `[0, 1]`
proper scoring rule using stabilized Kaplan-Meier inverse censoring weights
(`min_g = 0.12`), running in ~2 seconds on CPU via exact ridge linear solves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from novartis_pfs.data import PATIENT_ID
from novartis_pfs.models.coxgp_kernel import (
    _V19_IK_SAFE,
    _cn_cgp_v19,
    _feats_shift_safe_v19,
    _lin_cgp_v19,
    _pw_df_v19,
    _rbf_cgp_v19,
    _std_pair_v19,
)
from novartis_pfs.models.primitives import probit_scores, rank01


def _fit_km_censoring(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit Kaplan-Meier censoring survival curve G(t) = P(C >= t)."""
    c_times = np.unique(times[events == 0])
    c_times.sort()
    if len(c_times) == 0:
        return np.array([0.0]), np.array([1.0])
    surv = 1.0
    g_vals = np.empty(len(c_times), dtype=float)
    for idx, t in enumerate(c_times):
        n_risk = float(np.sum(times >= t))
        d_c = float(np.sum((times == t) & (events == 0)))
        if n_risk > 0.0:
            surv *= max(1.0 - d_c / n_risk, 0.0)
        g_vals[idx] = surv
    return c_times, g_vals


def _eval_km_censoring(
    c_times: np.ndarray,
    g_vals: np.ndarray,
    query_times: np.ndarray,
    left_limit: bool = False,
    min_g: float = 0.12,
) -> np.ndarray:
    """Evaluate stabilized KM censoring probability G(t) or G(t-)."""
    side = "left" if left_limit else "right"
    idx = np.searchsorted(c_times, query_times, side=side) - 1
    out = np.ones_like(query_times, dtype=float)
    valid = idx >= 0
    out[valid] = g_vals[idx[valid]]
    return np.maximum(out, min_g)


def _cmatc_idf_cosine_kernel(
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cm_cols: list[str],
    min_nz: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit-only IDF-weighted cosine kernel over `CMATC_*` concomitant medication classes."""
    n_tr, n_te = len(tr_df), len(te_df)
    if not cm_cols:
        return np.eye(n_tr, dtype=float), np.zeros((n_te, n_tr), dtype=float)

    ca = np.log1p(tr_df[cm_cols].fillna(0.0).clip(lower=0.0).to_numpy(np.float64))
    keep = (ca > 0).sum(axis=0) >= min_nz
    if int(keep.sum()) < 2:
        return np.eye(n_tr, dtype=float), np.zeros((n_te, n_tr), dtype=float)

    kept_cols = [c for c, k in zip(cm_cols, keep) if k]
    ca = ca[:, keep]
    cb = np.log1p(
        te_df.reindex(columns=kept_cols, fill_value=0.0)
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(np.float64)
    )
    df_freq = (ca > 0).sum(axis=0)
    idf = np.log((len(ca) + 1.0) / (df_freq + 1.0)) + 1.0
    wa, wb = ca * idf, cb * idf
    na = np.sqrt((wa ** 2).sum(axis=1) + 1.0)
    nb = np.sqrt((wb ** 2).sum(axis=1) + 1.0)
    k_aa = (wa @ wa.T) / (na[:, None] * na[None, :])
    k_ba = (wb @ wa.T) / (nb[:, None] * na[None, :])
    return k_aa, k_ba


class SafeIPCWKernelBlock:
    """Closed-form Multi-Ridge Multi-Horizon IPCW-Brier RKHS survival model (0-ev_kernel, 0-ECG, 0-THERAPY)."""

    def __init__(
        self,
        horizons: tuple[float, ...] = (180.0, 365.0, 547.0, 730.0, 1095.0, 1460.0),
        lams: tuple[float, ...] = (1.2, 3.0, 6.5),
        w_cm: float = 0.05,
        min_g: float = 0.12,
    ) -> None:
        self.horizons = tuple(horizons)
        self.lams = tuple(lams)
        self.w_cm = float(w_cm)
        self.min_g = float(min_g)

    def fit(self, tr: pd.DataFrame, ttabs: dict[str, pd.DataFrame], sb_tr=None) -> "SafeIPCWKernelBlock":
        self.tr_df_ = tr.reset_index(drop=True)
        self.T_tr_ = self.tr_df_.PROGRESSDAY.to_numpy(float)
        self.E_tr_ = self.tr_df_.PROGRESS.to_numpy(int)
        self.Xsafe_tr_ = _feats_shift_safe_v19(self.tr_df_, ttabs, sb=sb_tr)
        self.cm_cols_ = sorted(c for c in self.tr_df_.columns if c.startswith("CMATC_"))
        self.c_times_, self.g_vals_ = _fit_km_censoring(self.T_tr_, self.E_tr_)
        return self

    def predict(self, te: pd.DataFrame, etabs: dict[str, pd.DataFrame], Xsafe_te=None) -> np.ndarray:
        """Predict IPCW-Brier RKHS survival risk rankings for `te`."""
        te = te.reset_index(drop=True)
        n_te = len(te)
        if n_te <= 1:
            return np.full(n_te, 0.5, dtype=float)

        Xtr = self.Xsafe_tr_
        Xva = _feats_shift_safe_v19(te, etabs) if Xsafe_te is None else Xsafe_te
        Xva = Xva.reindex(columns=Xtr.columns)

        cols = list(Xtr.columns)
        ik = [k for k in _V19_IK_SAFE if k in Xtr.columns]
        KA, KB = _std_pair_v19(Xtr[ik].fillna(0.0), Xva[ik].fillna(0.0))
        L = [
            _lin_cgp_v19(Xtr, Xva, cols, 8),
            _lin_cgp_v19(Xtr, Xva, ["prior_safe"], 8),
            _cn_cgp_v19(*_rbf_cgp_v19(_pw_df_v19(KA, ik), _pw_df_v19(KB, ik), 10)),
            _cn_cgp_v19(*_rbf_cgp_v19(Xtr, Xva, 10)),
        ]
        ww = (0.20, 0.13, 0.14, 0.12)
        G_b = sum(w * k[0] for w, k in zip(ww, L))
        Gv_b = sum(w * k[1] for w, k in zip(ww, L))

        if self.w_cm > 0.0 and self.cm_cols_:
            kc = _cn_cgp_v19(*_cmatc_idf_cosine_kernel(self.tr_df_, te, self.cm_cols_, min_nz=8))
            sc = (0.59 - self.w_cm) / 0.59
            G = sc * G_b + self.w_cm * kc[0]
            Gv = sc * Gv_b + self.w_cm * kc[1]
        else:
            G, Gv = G_b, Gv_b

        Gs = 0.5 * (G + G.T)
        Ta, Ea = self.T_tr_, self.E_tr_
        horizon_preds = []
        for h in self.horizons:
            ev_h = (Ea == 1) & (Ta <= h)
            alive_h = Ta > h
            keep = np.flatnonzero(ev_h | alive_h)
            if int(ev_h.sum()) < 5 or int(alive_h.sum()) < 5:
                continue
            y_h = ev_h[keep].astype(float)
            g_ev = _eval_km_censoring(self.c_times_, self.g_vals_, Ta[keep], left_limit=True, min_g=self.min_g)
            g_h = float(_eval_km_censoring(self.c_times_, self.g_vals_, np.array([h]), left_limit=False, min_g=self.min_g)[0])
            w_h = np.where(y_h == 1.0, 1.0 / g_ev, 1.0 / g_h)
            w_h = w_h / max(float(np.mean(w_h)), 1e-8)

            Gk = Gs[np.ix_(keep, keep)]
            Gvk = Gv[:, keep]
            nk = len(keep)
            ones = np.ones(nk, dtype=float)
            eye = 1e-6 * np.eye(nk, dtype=float)
            ph_list = []
            for lam in self.lams:
                A = Gk + np.diag(lam / np.maximum(w_h, 1e-4)) + eye
                sol = np.linalg.solve(A, np.column_stack([y_h, ones]))
                a_y, a_1 = sol[:, 0], sol[:, 1]
                b_int = float(a_y.sum()) / max(float(a_1.sum()), 1e-12)
                alpha = a_y - b_int * a_1
                ph_list.append(probit_scores(Gvk @ alpha + b_int))
            horizon_preds.append(np.mean(ph_list, axis=0))

        if not horizon_preds:
            return np.full(n_te, 0.5, dtype=float)
        return rank01(np.mean(horizon_preds, axis=0))
