"""Version 14: Exact 1.0000-parity 0.72+ 7-ranker backbone + Capped Agreement Refinement
(Jackknife RMST + Early-Progression Risk) — 100% Kaggle CPU, zero LB-overfit negative weights.

Key improvements over v13 (#1,175 / top 25.8%):
1. UnclippedProbitScale (removes [-4, 4] truncation) -> 1.0000 Spearman parity across all 6
   ProbitEnsemble members (+0.0045 jump on ProbitEnsemble).
2. Disables 40% omitted-table dilution inside ProbitEnsemble & RepeatedBaggedHazard (5x faster
   hidden-test inference + cleaner complete-visit trial rankings).
3. Adds Capped Normal-Score Agreement Refinement (inspired by Roman M's Dec 28 breakthrough):
   - Registry (STUDYTYPE=2): nudges 12% toward Jackknife RMST (365/730/1095d), capped at +-0.09.
   - Trial (STUDYTYPE=1): nudges 22% toward the nearer challenger ONLY when both Jackknife RMST
     and Early-Progression Risk (180/270/365d IPCW CatBoost) agree on direction, capped at +-0.11.
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import SplineTransformer
from catboost import CatBoostRegressor

from novartis_pfs.features.clinical_panels import (
    menus_v8, usable_v8, _clean_tabs, _build_wide, _build_physio, _build_landmark,
)
from novartis_pfs.features.landmark_views import make_features_v10
from novartis_pfs.models.primitives import (
    rank01, martingale_target, FlagScaler, MedianScaler,
    fit_line_cox, fit_line_pairs, _train_xgb_cox,
    ByDayModel, RMSTHead, WEEKS7, YEARS4, TRIO3,
)
from novartis_pfs.models.primitives import probit_scores, probit_blend, _spfn_early_risk
from novartis_pfs.models.recency_and_hazard import build_recency_table, RepeatedBaggedHazard
from novartis_pfs.models.pairwise_rankers import SPLINE_CURVES, _probit_vec, _comparable_ij, _ScaledCatAFTV13


class UnclippedProbitScale:
    """Median fill + 1-99% clip + Rank-Gauss normal scores (>10 levels) + z-score (no [-4,4] clip)."""
    def __init__(self, X):
        X = X.astype(float)
        self.cols = list(X.columns)
        self.med = X.median().fillna(0.0)
        self.lo = X.quantile(0.01)
        self.hi = X.quantile(0.99)
        Z = X.fillna(self.med).clip(self.lo, self.hi, axis=1)
        self.levels = {c: np.sort(Z[c].to_numpy(float)) for c in self.cols if Z[c].nunique() > 10}
        G = self._gauss(Z)
        self.mu = G.mean(axis=0)
        sd = G.std(axis=0)
        self.sd = np.where(sd > 1e-6, sd, 1.0)

    def _gauss(self, Z):
        out = Z.to_numpy(dtype=float, copy=True)
        for j, c in enumerate(self.cols):
            if c in self.levels:
                v = self.levels[c]
                x = out[:, j]
                r = 0.5 * (np.searchsorted(v, x, side="left") + np.searchsorted(v, x, side="right"))
                out[:, j] = norm.ppf(np.clip((r + 0.5) / (len(v) + 1.0), 1e-4, 1.0 - 1e-4))
        return out

    def __call__(self, X):
        Z = X.reindex(columns=self.cols).astype(float).fillna(self.med).clip(self.lo, self.hi, axis=1)
        G = self._gauss(Z)
        return np.ascontiguousarray(np.nan_to_num((G - self.mu) / self.sd, nan=0.0))


class _PolyPairsV14:
    def __init__(self, gap=0.0, l2=0.015):
        self.gap, self.l2 = gap, l2

    def _gram(self, A, B):
        lin = (A @ B.T) / max(A.shape[1], 1)
        return lin + 0.30 * (lin * lin)

    def fit(self, X, T, E):
        self.sc = UnclippedProbitScale(X)
        Z = self.sc(X)
        self.Z = Z
        K = self._gram(Z, Z)
        w, U = np.linalg.eigh(K)
        keep = w > max(w[-1], 1e-12) * 1e-8
        Phi = U[:, keep] * np.sqrt(w[keep])
        B = U[:, keep] / np.sqrt(w[keep])
        i, j = _comparable_ij(T, E)
        wp = np.power(np.maximum(np.log(np.maximum(T[j], 1.0) / np.maximum(T[i], 1.0)), 1e-3), self.gap) if self.gap > 0 else np.ones(len(i))
        wp = wp / max(wp.sum(), 1e-12)
        n = len(T)

        def loss(u):
            s = np.clip(Phi @ u, -30.0, 30.0)
            d = s[j] - s[i]
            g = wp * expit(d)
            ds = np.bincount(j, weights=g, minlength=n) - np.bincount(i, weights=g, minlength=n)
            return float((wp * np.logaddexp(0.0, d)).sum() + 0.5 * self.l2 * (u @ u)), Phi.T @ ds + self.l2 * u

        u = minimize(loss, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
        self.alpha = B @ u
        return self

    def predict(self, X):
        return self._gram(self.sc(X), self.Z) @ self.alpha


class _SplinePairsV14:
    def fit(self, X, T, E):
        self.sc = UnclippedProbitScale(X)
        Z = self.sc(X)
        self.at = [k for k, c in enumerate(self.sc.cols) if c in SPLINE_CURVES]
        self.sp = SplineTransformer(n_knots=4, degree=2, include_bias=False).fit(Z[:, self.at])
        B = self.sp.transform(Z[:, self.at])
        self.mu = B.mean(axis=0)
        self.sd = np.where(B.std(axis=0) > 1e-6, B.std(axis=0), 1.0)
        Zw = self._widen(Z)
        i, j = _comparable_ij(T, E)
        n, m = len(T), max(len(i), 1)

        def loss(w):
            s = np.clip(Zw @ w, -30.0, 30.0)
            d = s[j] - s[i]
            g = expit(d) / m
            ds = np.bincount(j, weights=g, minlength=n) - np.bincount(i, weights=g, minlength=n)
            return float(np.logaddexp(0.0, d).mean() + 0.5 * 2.0 * (w @ w)), Zw.T @ ds + 2.0 * w

        self.w = minimize(loss, np.zeros(Zw.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
        return self

    def _widen(self, Z):
        return np.ascontiguousarray(np.hstack([Z, 0.5 * ((self.sp.transform(Z[:, self.at]) - self.mu) / self.sd)]))

    def predict(self, X):
        return self._widen(self.sc(X)) @ self.w


class _SparsePairsV14:
    def fit(self, X, T, E, l1=0.002, l2=3.0):
        self.sc = UnclippedProbitScale(X)
        Z = self.sc(X)
        i, j = _comparable_ij(T, E)
        n, p = Z.shape
        m = max(len(i), 1)
        w = np.zeros(p)
        y = np.zeros(p)
        k = 1.0
        step = 1.0 / (l2 + 0.5 * (Z * Z).sum(axis=1).mean() + 1e-6)
        for _ in range(200):
            s = np.clip(Z @ y, -30.0, 30.0)
            g = expit(s[j] - s[i]) / m
            grad = Z.T @ (np.bincount(j, weights=g, minlength=n) - np.bincount(i, weights=g, minlength=n)) + l2 * y
            z = y - step * grad
            new = np.sign(z) * np.maximum(np.abs(z) - step * l1, 0.0)
            k_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * k * k))
            y = new + ((k - 1.0) / k_new) * (new - w)
            w, k = new, k_new
        self.w = w
        return self

    def predict(self, X):
        return self.sc(X) @ self.w


class _ProbitCoxV14:
    def fit(self, X, T, E, l2=1.5):
        self.sc = UnclippedProbitScale(X)
        self.w = fit_line_cox(self.sc(X), T, E, l2=l2, norm_by="n")
        return self

    def predict(self, X):
        return self.sc(X) @ self.w


class ProbitEnsembleV14:
    """Exact 1.0000-parity 6-member bagged probit ensemble (UnclippedProbitScale)."""
    def __init__(self, repeats=5, nthread=4):
        self.repeats, self.nthread = repeats, nthread

    def _spec(self):
        nt = self.nthread
        return {
            "poly0": (0.26, lambda s: _PolyPairsV14(gap=0.0, l2=0.015)),
            "polyg": (0.16, lambda s: _PolyPairsV14(gap=0.35, l2=0.015)),
            "spline": (0.10, lambda s: _SplinePairsV14()),
            "sparse": (0.08, lambda s: _SparsePairsV14()),
            "cox": (0.10, lambda s: _ProbitCoxV14()),
            "cataft": (0.30, lambda s: _ScaledCatAFTV13(
                [11 + s, 29 + s, 47 + s, 73 + s] if s is not None else [101 + 37 * k for k in range(12)], nthread=nt
            )),
        }

    def fit(self, X, T, E):
        T, E = np.asarray(T, float), np.asarray(E, int)
        self.cols = usable_v8(X, min_nonmode=10)
        Xf = X[self.cols]
        layer = 4 * E + pd.qcut(T, 4, labels=False, duplicates="drop")
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=self.repeats, random_state=2026)
        splits = list(rskf.split(Xf, layer)) if self.repeats > 0 else []
        self.full, self.bags = {}, {}
        for nm, (_, mk) in self._spec().items():
            self.full[nm] = mk(None).fit(Xf, T, E)
            self.bags[nm] = [mk(7 * k).fit(Xf.iloc[tr_i], T[tr_i], E[tr_i]) for k, (tr_i, _) in enumerate(splits)]
        return self

    def predict(self, X):
        Xf = X.reindex(columns=self.cols)
        total = np.zeros(len(Xf), dtype=float)
        for nm, (w, _) in self._spec().items():
            one = _probit_vec(self.full[nm].predict(Xf))
            bag = self.bags[nm]
            if bag:
                b_avg = _probit_vec(np.mean([_probit_vec(m.predict(Xf)) for m in bag], axis=0))
                one = 0.5 * b_avg + 0.5 * one
            total += w * _probit_vec(one)
        return rank01(total)


def capped_agreement_reg(base_p, rmst_p, alpha=0.12, cap=0.09, min_rows=10):
    if len(base_p) < min_rows:
        return rank01(base_p)
    zb, zr = probit_scores(base_p), probit_scores(rmst_p)
    return rank01(zb + np.clip(alpha * (zr - zb), -cap, cap))


def capped_agreement_trial(base_p, c1_p, c2_p, alpha=0.22, cap=0.11, min_rows=10):
    if len(base_p) < min_rows:
        return rank01(base_p)
    zb, z1, z2 = probit_scores(base_p), probit_scores(c1_p), probit_scores(c2_p)
    d1, d2 = z1 - zb, z2 - zb
    agree = (d1 * d2) > 0
    near = np.where(agree, np.sign(d1) * np.minimum(np.abs(d1), np.abs(d2)), 0.0)
    return rank01(zb + np.clip(alpha * near, -cap, cap))


class V14Ensemble:
    """Clean 1.0000-parity 7-ranker backbone + Capped Agreement Refinement (RMST + Early-Risk)."""

    def __init__(self, spfn_ckpt=None, spfn_pkg_dir=None, trio_seeds=(512, 539, 584, 617, 701),
                 nthread=4, spfn_device="cpu", probit_repeats=5, hazard_repeats=5, use_agreement=True):
        self.spfn_ckpt = spfn_ckpt
        self.spfn_pkg_dir = spfn_pkg_dir
        self.trio_seeds = trio_seeds
        self.nthread = nthread
        self.spfn_device = spfn_device
        self.probit_repeats = probit_repeats
        self.hazard_repeats = hazard_repeats
        self.use_agreement = use_agreement

    def fit(self, tr, ttabs):
        T = tr.PROGRESSDAY.to_numpy(float)
        E = tr.PROGRESS.to_numpy(int)
        ctabs = _clean_tabs(ttabs)
        Va = make_features_v10(tr, ttabs)
        Ra = build_recency_table(tr, ctabs)

        self.M = M = menus_v8(Va["wide"])
        self.wide_cols = list(Va["wide"].columns)
        self.phys_cols = usable_v8(Va["physio"])
        self.lm_ph_cols = [c for c in Va["landmark_ph"].columns if Va["landmark_ph"][c].nunique() > 1]
        self.lm_2w_cols = [c for c in Va["landmark_2w"].columns if Va["landmark_2w"][c].nunique() > 1]
        self.dom_cols = list(Va["dom_pair"].columns)
        self.rec_cols = list(Ra.columns)
        self.rec_few_cols = self.rec_cols[:-14]
        self.trio_raw_cols = {k: list(v.columns) for k, v in Va["trio"].items()}

        Wa = Va["wide"]
        Pa = Va["physio"][self.phys_cols]
        L_ph = Va["landmark_ph"][self.lm_ph_cols]
        L_2w = Va["landmark_2w"][self.lm_2w_cols]
        Da = Va["dom_pair"]
        Ta = Va["trio"]
        y_mart = martingale_target(T, E)

        # --- 1. WideClinical (42% Trial / 39% Registry) ---
        self.sc_core = FlagScaler(Wa[M["core"]])
        Zca = self.sc_core(Wa[M["core"]])
        self.w_cox_core = fit_line_cox(Zca, T, E, l2=1.0, norm_by="n")
        self.et_core0 = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zca, y_mart)
        self.et_core1 = ExtraTreesRegressor(450, min_samples_leaf=12, max_features=0.18, n_jobs=self.nthread, random_state=73).fit(Zca, y_mart)
        self.xgb_nos0 = _train_xgb_cox(Wa[M["nosched"]].to_numpy(), T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, nthread=self.nthread)
        self.xgb_bag = [
            (ck, _train_xgb_cox(Wa[M[ck]].to_numpy(), T, E, seed=sd, max_depth=d, rounds=rd, mcw=8, l2=8.0, nthread=self.nthread))
            for ck, sd, d, rd in (("core", 31, 2, 340), ("nosched", 47, 2, 400), ("nosched", 89, 3, 245), ("core", 97, 1, 540))
        ]
        self.xgb_clin = _train_xgb_cox(Wa[M["clinical"]].to_numpy(), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)

        # --- 2. Fixed MultiViewTrio (21% Trial / 20% Registry) ---
        self.trio_cols, self.trio_m = {}, {}
        for view in ("core", "full", "compact"):
            X = Ta[view]
            cols = list(X.columns[(X.nunique(dropna=False) > 1) & (X.notna().sum() >= 12) & (X.fillna(0.0) != 0.0).sum().ge(8)])
            self.trio_cols[view] = cols
            sc = MedianScaler(X[cols], centre="median", floor=0.25, percentiles=True)
            self.trio_m[(view, "sc")] = sc
            self.trio_m[(view, "line")] = fit_line_cox(sc(X[cols]), T, E, l2=0.30 if view == "core" else 0.60, norm_by="events")
            Xv = X[cols].to_numpy(float)
            self.trio_m[(view, "cat")] = [
                CatBoostRegressor(
                    loss_function="Cox", iterations=420, depth=4, learning_rate=0.035, l2_leaf_reg=12,
                    random_seed=s, thread_count=self.nthread, verbose=0, allow_writing_files=False
                ).fit(Xv, np.where(E == 1, T, -T))
                for s in self.trio_seeds
            ]
            self.trio_m[(view, "days")] = ByDayModel(TRIO3, kind="cat", seeds=self.trio_seeds, nthread=self.nthread).fit(Xv, T, E)
        self.trio_tree = _train_xgb_cox(Ta["tree"].to_numpy(float), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)
        self.sc_raw = MedianScaler(Ta["raw"], centre="mean", ddof=0, floor=None, percentiles=False, limit=5.0)
        self.w_raw = fit_line_cox(self.sc_raw(Ta["raw"]), T, E, l2=0.10, norm_by="events")

        # --- 3. Day100 + Dual-Landmark SurvivalPFN v0.1 (21% Trial / 19% Registry) ---
        self.sc_clin = FlagScaler(Wa[M["clinical"]])
        Zcla = self.sc_clin(Wa[M["clinical"]])
        self.w_cox_clin = fit_line_cox(Zcla, T, E, l2=0.15, norm_by="n")
        self.w_opp_clin = fit_line_cox(Zcla, T, E, l2=0.25, by_opponents=True)
        self.w_pairs_clin = fit_line_pairs(Zcla, T, E, l2=0.30, balance=True)
        self.by_year = ByDayModel(YEARS4, kind="hist").fit(Wa[M["clinical"]].to_numpy(), T, E)

        self.spfn_2w = self.spfn_zph = None
        if self.spfn_ckpt is not None:
            import torch
            if self.spfn_pkg_dir and str(self.spfn_pkg_dir) not in sys.path:
                sys.path.insert(0, str(self.spfn_pkg_dir))
            from survivalpfn.survival_estimator import SurvivalEstimator
            t_sh = np.maximum(T.astype(np.float32) - 99.0, 0.5)
            e_f = E.astype(np.float32)
            self.ps_ph_lm = UnclippedProbitScale(L_ph)
            torch.manual_seed(19)
            self.spfn_2w = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(L_2w.to_numpy(dtype=np.float32)), T=t_sh, delta=e_f)
            self.spfn_zph = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(self.ps_ph_lm(L_ph).astype(np.float32)), T=t_sh, delta=e_f)

        # --- 4. Exact 1.0000-Parity ProbitEnsembleV14 (8% Trial / 10% Registry) ---
        self.probit_ens = ProbitEnsembleV14(repeats=self.probit_repeats, nthread=self.nthread).fit(Va["physio"], T, E)

        # --- 5. 25-Fold RepeatedBaggedHazard on Fixed Physio (4% Trial / 5% Registry) ---
        self.hazard = RepeatedBaggedHazard(n_repeats=self.hazard_repeats, nthread=self.nthread).fit(Pa.to_numpy(float), T, E)

        # --- 6. Exact 43-Col DomainPair (2% Trial / 3% Registry) ---
        self.med_dom = Da.median().fillna(0.0)
        self.sc_dom = FlagScaler(Da.fillna(self.med_dom))
        Zda = self.sc_dom(Da.fillna(self.med_dom))
        self.w_dom_cox = fit_line_cox(Zda, T, E, l2=0.30, norm_by="n")
        self.et_dom = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zda, y_mart)

        # --- 7. Study-Specific 7th Ranker (2% Trial / 4% Registry) ---
        self.med_cl = Wa[M["clinical"]].median().fillna(0.0)
        self.cb7_cl = ByDayModel(WEEKS7, kind="cat", seeds=(0,), nthread=self.nthread).fit(
            Wa[M["clinical"]].fillna(self.med_cl).to_numpy(float), T, E
        )
        self.med_rec = Ra.median().fillna(0.0)
        Ra_f = Ra.fillna(self.med_rec)
        self.rec_few_cb = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Ra_f[self.rec_few_cols].to_numpy(float), T, E)
        self.rec_all_cb = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Ra_f.to_numpy(float), T, E)
        self.sc_rec_few = FlagScaler(Ra_f[self.rec_few_cols])
        self.w_rec_pairs = fit_line_pairs(self.sc_rec_few(Ra_f[self.rec_few_cols]), T, E, l2=0.50)

        # --- 8. Capped Agreement Challengers (Jackknife RMST + Early-Progression Risk) ---
        self.ps_agree = UnclippedProbitScale(Pa)
        Zpa = self.ps_agree(Pa)
        self.rmst_head = RMSTHead(nthread=self.nthread).fit(Zpa, T, E)
        self.early_head = ByDayModel((180, 270, 365), kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Zpa, T, E)
        return self

    def predict_study(self, te_sub, tabs_sub, study):
        M = self.M
        ctabs = _clean_tabs(tabs_sub)
        Vb = make_features_v10(te_sub, tabs_sub)
        Rb = build_recency_table(te_sub, ctabs).reindex(columns=self.rec_cols)

        Wb = Vb["wide"].reindex(columns=self.wide_cols)
        Pb_full = Vb["physio"]
        Pb = Pb_full.reindex(columns=self.phys_cols)
        L_ph = Vb["landmark_ph"].reindex(columns=self.lm_ph_cols)
        L_2w = Vb["landmark_2w"].reindex(columns=self.lm_2w_cols)
        Db = Vb["dom_pair"].reindex(columns=self.dom_cols)
        Tb = {k: Vb["trio"][k].reindex(columns=self.trio_raw_cols[k]) for k in self.trio_raw_cols}

        # 1. WideClinical
        Zcb = self.sc_core(Wb[M["core"]])
        r_cox = rank01(Zcb @ self.w_cox_core)
        r_et0 = rank01(self.et_core0.predict(Zcb))
        r_et1 = rank01(self.et_core1.predict(Zcb))
        r_xgb0 = rank01(self.xgb_nos0.predict(xgb.DMatrix(Wb[M["nosched"]].to_numpy()), output_margin=True))
        r_xbag = np.mean([rank01(m.predict(xgb.DMatrix(Wb[M[ck]].to_numpy()), output_margin=True)) for ck, m in self.xgb_bag], axis=0)
        r_xclin = rank01(self.xgb_clin.predict(xgb.DMatrix(Wb[M["clinical"]].to_numpy()), output_margin=True))
        fc_base = (r_cox + r_xgb0 + r_et0) / 3.0
        fc_dom = 0.23 * r_cox + 0.47 * (0.25 * r_xgb0 + 0.75 * r_xbag) + 0.30 * (0.55 * r_et0 + 0.45 * r_et1)
        fam_wide = rank01(0.78 * (0.65 * fc_base + 0.35 * fc_dom) + 0.22 * r_xclin)

        # 2. Fixed MultiViewTrio
        tr_r = {}
        for view in ("core", "full", "compact"):
            cols = self.trio_cols[view]
            Xb_v = Tb[view][cols].to_numpy(float)
            tr_r[(view, "line")] = rank01(self.trio_m[(view, "sc")](Tb[view][cols]) @ self.trio_m[(view, "line")])
            tr_r[(view, "cat")] = rank01(np.mean([m.predict(Xb_v) for m in self.trio_m[(view, "cat")]], axis=0))
            tr_r[(view, "days")] = rank01(self.trio_m[(view, "days")].predict(Xb_v))
        mix = (
            {("core", "cat"): 0.36, ("full", "cat"): 0.12, ("core", "line"): 0.12, ("core", "days"): 0.40}
            if study == "trial" else
            {("full", "cat"): 0.325, ("core", "cat"): 0.10, ("full", "line"): 0.075, ("core", "days"): 0.20, ("full", "days"): 0.30}
        )
        trio_panel = 0.65 * sum(w * tr_r[k] for k, w in mix.items()) + (0.35 / 3.0) * sum(
            tr_r[("compact", k)] for k in ("cat", "days", "line")
        )
        r_tree = rank01(self.trio_tree.predict(xgb.DMatrix(Tb["tree"].to_numpy(float)), output_margin=True))
        r_raw = rank01(self.sc_raw(Tb["raw"]) @ self.w_raw)
        fam_trio = rank01(0.63 * trio_panel + 0.22 * r_tree + 0.15 * r_raw)

        # 3. Day100 + Dual-Landmark SurvivalPFN v0.1
        Zclb = self.sc_clin(Wb[M["clinical"]])
        r_cox_cl = rank01(Zclb @ self.w_cox_clin)
        r_opp_cl = rank01(Zclb @ self.w_opp_clin)
        if study == "trial":
            t_cox = rank01(0.65 * r_cox_cl + 0.35 * r_opp_cl)
            if self.spfn_2w is not None:
                c2w = self.spfn_2w.predict_event_distribution(np.ascontiguousarray(L_2w.to_numpy(dtype=np.float32)))
                s_2w = 0.5 * rank01(-c2w.median().detach().cpu().numpy()) + 0.5 * rank01(-c2w.rmst().detach().cpu().numpy())
                s_ph = _spfn_early_risk(self.spfn_zph, self.ps_ph_lm(L_ph))
                r_spfn = rank01(0.75 * rank01(s_2w) + 0.25 * s_ph)
                fam_day100 = rank01(0.65 * (0.65 * fam_wide + 0.35 * t_cox) + 0.35 * r_spfn)
            else:
                fam_day100 = rank01(0.65 * fam_wide + 0.35 * t_cox)
        else:
            r_by_yr = rank01(self.by_year.predict(Wb[M["clinical"]].to_numpy()))
            fam_day100 = rank01(0.65 * fam_wide + 0.35 * r_by_yr)

        # 4. Exact 1.0000-Parity ProbitEnsembleV14 (no omitted-table dilution)
        fam_probit = self.probit_ens.predict(Pb_full)

        # 5. 25-Fold RepeatedBaggedHazard (no omitted-table dilution)
        fam_hazard = rank01(self.hazard.predict(Pb.to_numpy(float)))

        # 6. Exact 43-Col DomainPair
        Zdb = self.sc_dom(Db.fillna(self.med_dom))
        fam_dom = rank01(rank01(Zdb @ self.w_dom_cox) + rank01(self.et_dom.predict(Zdb)))

        # 7. Study-Specific 7th Ranker
        if study == "trial":
            r_pairs_cl = rank01(Zclb @ self.w_pairs_clin)
            r_cb7_cl = rank01(self.cb7_cl.predict(Wb[M["clinical"]].fillna(self.med_cl).to_numpy(float)))
            fam_last = rank01(0.40 * r_opp_cl + 0.30 * r_pairs_cl + 0.30 * r_cb7_cl)
            fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                        hazard=fam_hazard, dom=fam_dom, last=fam_last)
            weights = dict(wide=0.42, trio=0.21, day100=0.21, probit=0.08, hazard=0.04, dom=0.02, last=0.02)
        else:
            Rb_f = Rb.fillna(self.med_rec)
            r_few = rank01(self.rec_few_cb.predict(Rb_f[self.rec_few_cols].to_numpy(float)))
            r_all = rank01(self.rec_all_cb.predict(Rb_f.to_numpy(float)))
            r_fp = rank01(self.sc_rec_few(Rb_f[self.rec_few_cols]) @ self.w_rec_pairs)
            fam_last = rank01(r_few + r_all + r_fp)
            fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                        hazard=fam_hazard, dom=fam_dom, last=fam_last)
            weights = dict(wide=0.39, trio=0.20, day100=0.19, probit=0.10, hazard=0.05, dom=0.03, last=0.04)

        base_pred = rank01(sum(weights[k] * fams[k] for k in weights))
        if not self.use_agreement:
            return base_pred, fams

        # 8. Capped Normal-Score Agreement Refinement (RMST + Early-Progression Risk)
        Zpb = self.ps_agree(Pb)
        p_rmst = self.rmst_head.predict(Zpb)
        p_early = rank01(self.early_head.predict(Zpb))
        if study == "trial":
            final = capped_agreement_trial(base_pred, p_rmst, p_early, alpha=0.22, cap=0.11, min_rows=10)
        else:
            final = capped_agreement_reg(base_pred, p_rmst, alpha=0.12, cap=0.09, min_rows=10)
        return final, {**fams, "rmst": p_rmst, "early": p_early}

    def predict(self, te, etabs, return_parts=False):
        pred = np.zeros(len(te), dtype=float)
        parts = {}
        dom = pd.Series(np.where(te.STUDYTYPE.to_numpy() == 1, "trial", "registry"))
        for study, idx_pos in dom.groupby(dom).indices.items():
            sub_te = te.iloc[idx_pos].reset_index(drop=True)
            ids = set(sub_te.USUBJID)
            sub_tabs = {k: v[v.USUBJID.isin(ids)].reset_index(drop=True) for k, v in etabs.items()}
            p, ex = self.predict_study(sub_te, sub_tabs, study)
            pred[idx_pos] = p
            parts[study] = ex
        return (pred, parts) if return_parts else pred
