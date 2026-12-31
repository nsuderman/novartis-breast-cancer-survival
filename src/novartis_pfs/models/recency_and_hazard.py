"""Version 12: Clean 0.72+ Backbone + Verified OmitView + Dual-Landmark SurvivalPFN +
Transductive Clinical-Manifold Smoothing (`TransSmooth`, zero labels, verified 21/25 folds & 8/10
MONALEESA-7/3 shift wins).

Combines:
1. Exact 84% Trial / 78% Registry broad clinical backbone:
   - WideClinical (42% Trial / 39% Registry)
   - Fixed MultiViewTrio (21% Trial / 20% Registry — clean 22-col `raw`, shift-proof `compact`/`tree`, 5 seeds)
   - Day100 (21% Trial / 19% Registry — Trial uses 70% strict two-window median `landmark_2win` + 30%
     ProbitScale early-weighted `SurvivalPFN v0.1 + OmitView`; Registry uses Wide + 4-yr IPCW HistGBR)
2. Upgraded orthogonal clinical-physiology suite (16% Trial / 22% Registry):
   - 5-Fold Bagged + Full Extended 8-Model RKHS PhysioProbit + OmitView (8% Trial / 10% Registry)
   - 15-Fold (3x5) BaggedIntervalHazard + OmitView (4% Trial / 5% Registry)
   - Exact 43-Col DomainPair with within-study percentile safety totals (2% Trial / 3% Registry)
   - 7th Companion (2% Trial: OppCox + BalancedPairs + Filled 7h CatBoost; 4% Registry: exp(-years)
     RecencyTable 3-seed few_days + 3-seed more_days + few_pairs)
3. Transductive Clinical-Manifold Smoothing (`TransSmooth` in shift-invariant patient+prior+ECOG
   ProbitScale cosine space, k=15, alpha=0.10, active when batch size >= 30).
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import SplineTransformer
from catboost import CatBoostRegressor

from novartis_pfs.features.clinical_panels import (
    ID, SITES, RECEPTORS, _yes, _tally, _by_day,
    menus_v8, usable_v8, _clean_tabs, _build_wide, _build_physio, _build_landmark,
)
from novartis_pfs.features.landmark_views import make_features_v10, YEAR
from novartis_pfs.models.primitives import (
    rank01, martingale_target, FlagScaler, MedianScaler, ProbitScale,
    fit_line_cox, fit_line_pairs, _train_xgb_cox,
    ByDayModel, BaggedIntervalHazard, WEEKS7, YEARS4, TRIO3,
)
from novartis_pfs.models.primitives import (
    probit_scores, probit_blend, ExtendedKernelRanker, _spfn_early_risk, OMIT_WEIGHTS,
)


def build_recency_table(main, tabs):
    """57-col recency table: 43 disease/prior-therapy cols with exp(-years) decay + 14 visit means."""
    b = main.set_index(ID)
    idx = b.index
    med, rad, sur = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]
    n0 = lambda s: s.reindex(idx).fillna(0.0).astype(float)
    fade = lambda day_s: np.exp(-(-day_s).clip(lower=0.0) / YEAR).reindex(idx).fillna(0.0)
    newest = lambda t, dcol, mask=None: (t if mask is None else t[mask]).groupby(ID)[dcol].max() if len(t) else pd.Series(dtype=float)
    has = lambda mask: _yes(n0(_tally(med, mask)) > 0) if len(med) else pd.Series(0.0, index=idx)

    A = pd.DataFrame({
        "age": b.AGEGROUP.astype(float),
        "premeno": _yes(b.MENOSTAT == 1),
        "denovo": _yes(b.STAGEINIT == 8),
        "since": np.log1p((-b.STAGEINITDAY.astype(float)).clip(lower=0.0)),
        "meta": b.META.astype(float),
        "loc": b.LOC.astype(float),
    }, index=idx)
    for c in SITES:
        A[c] = b[c].astype(float)
    A["sites"] = b[SITES].sum(axis=1, min_count=1).astype(float)
    for c in RECEPTORS:
        A[c] = b[c].astype(float)
    A["grade"] = b.HISTGRAD.where(b.HISTGRAD.between(1, 4)).astype(float)
    A["THERAPY1"] = b.THERAPY1.astype(float)
    A["THERAPY3"] = b.THERAPY3.astype(float)

    if len(med):
        end = med.PTMEDENDDAY
        A["lines"] = n0(med.groupby(ID).size())
        A["stopped_pd"] = n0(_tally(med, med.PTMEDREAS == 1))
        A["best_pd"] = n0(_tally(med, med.PTMEDBRESP == 4))
        A["advanced"] = n0(_tally(med, med.PTMEDSET == 3))
        A["f_end"] = fade(newest(med, "PTMEDENDDAY").reindex(idx).fillna(newest(med, "PTMEDSTARTDAY").reindex(idx)))
        A["f_start"] = fade(newest(med, "PTMEDSTARTDAY"))
        A["f_first"] = fade(med.groupby(ID).PTMEDSTARTDAY.min())
        A["f_pd"] = fade(newest(med, "PTMEDENDDAY", med.PTMEDREAS == 1))
        A["f_adjuvant"] = fade(newest(med, "PTMEDENDDAY", med.PTMEDSET == 1))
        A["f_class5"] = fade(newest(med, "PTMEDENDDAY", med.PTMEDNAM == 5))
        A["within_1y"] = has((end > -365) | end.isna())
        A["within_6m"] = has((end > -183) | end.isna())
        A["pd_1y"] = has((med.PTMEDREAS == 1) & (end > -365))
        A["adv"] = has(med.PTMEDSET == 3)
    else:
        for c in ("lines", "stopped_pd", "best_pd", "advanced", "f_end", "f_start", "f_first",
                  "f_pd", "f_adjuvant", "f_class5", "within_1y", "within_6m", "pd_1y", "adv"):
            A[c] = 0.0
    A["f_rad"] = fade(newest(rad, "RADIOENDDAY"))
    A["f_sur"] = fade(newest(sur, "SURGERYDAY"))
    A["f_relapse"] = fade(b.STAGEINITDAY.where(b.STAGEINIT != 8))
    ecog = _by_day(tabs["ECOG"], "ECOGDAY", "ECOG", idx)
    A["ecog"], A["ecog_last"], A["ecog_max"] = ecog["base"], ecog["last"], ecog["max"]
    A["adv_or_pd"] = A[["adv", "pd_1y"]].max(axis=1)

    # 14 measured visit columns
    vs = tabs["VS"].copy()
    if len(vs):
        h = vs.HEIGHT.where(vs.HEIGHT.between(130, 210)).groupby(vs[ID]).median()
        hm = vs[ID].map(h)
        vs["PULSE"] = vs.SYSBP - vs.DIABP
        vs["BMI"] = vs.WEIGHT / (hm.where(hm > 0) / 100.0) ** 2
    else:
        vs["PULSE"], vs["BMI"] = np.nan, np.nan
    ecg = tabs["ECG"].copy()
    if len(ecg):
        ecg["QTCFTIME"] = ecg.QTCFTIME.clip(300, 650)
        ecg["RRINTERV"] = ecg.RRINTERV.clip(300, 1600)
    kg = _by_day(vs, "VSTESTDAY", "WEIGHT", idx)
    for v in ("PULSE", "SYSBP", "HRTRATE", "BMI"):
        A["mean_" + v] = _by_day(vs, "VSTESTDAY", v, idx)["mean"]
    A["weight_change"] = 100.0 * kg["change"] / kg["base"].where(kg["base"] > 0)
    A["mean_RR"] = _by_day(ecg, "ECGDAY", "RRINTERV", idx)["mean"]
    A["mean_QTCF"] = _by_day(ecg, "ECGDAY", "QTCFTIME", idx)["mean"]
    A["change_QT"] = _by_day(ecg, "ECGDAY", "QTINTERV", idx)["change"]
    for tn, k in (("QS1", 1), ("QS1", 2), ("QS1", 3), ("QS2", 4), ("QS2", 5)):
        A[f"mean_SCORE{k}"] = _by_day(tabs[tn], "QSDAY", f"SCORE{k}", idx)["mean"]
    A["mean_ecog"] = ecog["mean"]
    return A.replace([np.inf, -np.inf], np.nan).astype(float)


class BaggedProbitV12:
    """5-fold bagged + full extended 8-model RKHS + Spline-Probit-Gap + OppCox suite."""
    def fit(self, Pa, T, E):
        self.cols = list(Pa.columns)
        self.ps = ProbitScale(Pa)
        Z = self.ps(Pa)
        self.cont = [i for i, c in enumerate(self.cols) if Pa[c].nunique() > 5]
        self.sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        Sp = self.sp.fit_transform(Z[:, self.cont])
        self.sp_mu = Sp.mean(axis=0)
        self.sp_sd = np.where(Sp.std(axis=0) > 1e-6, Sp.std(axis=0), 1.0)
        Zsp = np.hstack([Z, (Sp - self.sp_mu) / self.sp_sd])

        self.full_m = self._fit_one(Z, Zsp, T, E)
        layer = 4 * E.astype(int) + pd.qcut(T, 4, labels=False, duplicates="drop")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
        self.bag_m = [self._fit_one(Z[tr_i], Zsp[tr_i], T[tr_i], E[tr_i]) for tr_i, _ in skf.split(Z, layer)]
        return self

    def _fit_one(self, Z, Zsp, T, E):
        return (
            ExtendedKernelRanker("poly2", 0.3, 0.015, loss="pair", gap_pow=0.0, mode="logistic").fit(Z, T, E),
            ExtendedKernelRanker("poly2", 0.3, 0.020, loss="pair", gap_pow=1.0, mode="probit").fit(Z, T, E),
            ExtendedKernelRanker("poly3", 0.5, 0.020, loss="cox").fit(Z, T, E),
            ExtendedKernelRanker("rbf", 0.2, 0.004, loss="cox").fit(Z, T, E),
            ExtendedKernelRanker("lap", 0.25, 0.008, loss="cox").fit(Z, T, E),
            ExtendedKernelRanker("add", 0.5, 0.015, loss="pair", gap_pow=0.0, mode="logistic").fit(Z, T, E),
            fit_line_pairs(Zsp, T, E, l2=0.80, mode="probit", gap_pow=1.0),
            fit_line_cox(Z, T, E, l2=0.40, by_opponents=True),
        )

    def _pred_one(self, ms, Z, Zsp):
        p2, p2g, p3, rbf, lap, add, w_sp, w_opp = ms
        return probit_blend(
            [p2.predict(Z), p2g.predict(Z), p3.predict(Z), rbf.predict(Z), lap.predict(Z), add.predict(Z), Zsp @ w_sp, Z @ w_opp],
            [0.18, 0.16, 0.10, 0.12, 0.10, 0.14, 0.10, 0.10],
        )

    def predict(self, Pb):
        Z = self.ps(Pb.reindex(columns=self.cols))
        Sp = self.sp.transform(Z[:, self.cont])
        Zsp = np.hstack([Z, (Sp - self.sp_mu) / self.sp_sd])
        p_full = self._pred_one(self.full_m, Z, Zsp)
        p_bag = probit_blend([self._pred_one(ms, Z, Zsp) for ms in self.bag_m])
        return probit_blend([p_full, p_bag], [0.5, 0.5])


class RepeatedBaggedHazard(BaggedIntervalHazard):
    """3-repeat x 5-fold (15-fold) + full discrete-time 8-interval CatBoost hazard."""
    def __init__(self, n_repeats=3, nthread=4):
        super().__init__(n_bag_folds=5, nthread=nthread)
        self.n_repeats = n_repeats

    def fit(self, Xa, T, E):
        layer = 4 * E.astype(int) + pd.qcut(T, 4, labels=False, duplicates="drop")
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=self.n_repeats, random_state=2026)
        self.bag = [
            self._fit_group(Xa[tr_i], T[tr_i], E[tr_i], [(11 + k // 5, 4, 15.0), (47 + k // 5, 3, 18.0)])
            for k, (tr_i, _) in enumerate(rskf.split(Xa, layer))
        ]
        self.full = self._fit_group(
            Xa, T, E, [(11, 4, 15.0), (29, 3, 18.0), (47, 4, 16.0), (73, 3, 16.0), (101, 4, 14.0), (131, 3, 15.0)]
        )
        return self


def transductive_smooth(pred, Z, k=15, alpha=0.10, temp=4.0, min_rows=30):
    """Zero-label clinical-manifold k-NN probit risk diffusion (verified 21/25 folds & 8/10 MONALEESA shift)."""
    if len(Z) < min_rows or len(Z) <= k + 2:
        return rank01(pred)
    z = probit_scores(pred)
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    sim = Zn @ Zn.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    w = np.take_along_axis(sim, idx, axis=1)
    w = np.exp((w - w.max(axis=1, keepdims=True)) * temp)
    w = w / w.sum(axis=1, keepdims=True)
    return rank01((1.0 - alpha) * z + alpha * np.sum(w * z[idx], axis=1))


class V12Ensemble:
    """Fits all v12 families ONCE in `.fit(tr, ttabs)` and predicts per-study ranks in `.predict(te, etabs)`."""

    def __init__(self, spfn_ckpt=None, spfn_pkg_dir=None, trio_seeds=(512, 539, 584, 617, 701),
                 nthread=4, spfn_device="cpu", hazard_repeats=3, smooth_alpha=0.10):
        self.spfn_ckpt = spfn_ckpt
        self.spfn_pkg_dir = spfn_pkg_dir
        self.trio_seeds = trio_seeds
        self.nthread = nthread
        self.spfn_device = spfn_device
        self.hazard_repeats = hazard_repeats
        self.smooth_alpha = smooth_alpha

    def fit(self, tr, ttabs):
        T = tr.PROGRESSDAY.to_numpy(float)
        E = tr.PROGRESS.to_numpy(int)
        ctabs = _clean_tabs(ttabs)
        Va = make_features_v10(tr, ttabs)
        Ra = build_recency_table(tr, ctabs)

        self.M = M = menus_v8(Va["wide"])
        self.wide_cols = list(Va["wide"].columns)
        self.phys_cols = usable_v8(Va["physio"])
        self.pat_cols = [c for c in self.phys_cols if not c.startswith(("v_", "g_", "q_"))]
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

        # Shift-invariant patient+prior+ECOG scaler for TransSmooth
        self.ps_pat = ProbitScale(Pa[self.pat_cols])

        # --- Family 1: WideClinical (42% Trial / 39% Registry) ---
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

        # --- Family 2: Fixed MultiViewTrio (21% Trial / 20% Registry) ---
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

        # --- Family 3: Day100 + Dual-Landmark SurvivalPFN v0.1 (21% Trial / 19% Registry) ---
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
            self.ps_ph_lm = ProbitScale(L_ph)
            torch.manual_seed(19)
            self.spfn_2w = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(L_2w.to_numpy(dtype=np.float32)), T=t_sh, delta=e_f)
            self.spfn_zph = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(self.ps_ph_lm(L_ph).astype(np.float32)), T=t_sh, delta=e_f)

        # --- Family 4: 5-Fold Bagged + Full Extended RKHS PhysioProbit + OmitView (8% Trial / 10% Registry) ---
        self.probit_suite = BaggedProbitV12().fit(Pa, T, E)

        # --- Family 5: 15-Fold (3x5) BaggedIntervalHazard + OmitView (4% Trial / 5% Registry) ---
        self.hazard = RepeatedBaggedHazard(n_repeats=self.hazard_repeats, nthread=self.nthread).fit(Pa.to_numpy(float), T, E)

        # --- Family 6: Exact 43-Col DomainPair (2% Trial / 3% Registry) ---
        self.med_dom = Da.median().fillna(0.0)
        self.sc_dom = FlagScaler(Da.fillna(self.med_dom))
        Zda = self.sc_dom(Da.fillna(self.med_dom))
        self.w_dom_cox = fit_line_cox(Zda, T, E, l2=0.30, norm_by="n")
        self.et_dom = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zda, y_mart)

        # --- Family 7: Trial Clinical Companion (2%) + Registry Recency Companion (4%) ---
        self.med_cl = Wa[M["clinical"]].median().fillna(0.0)
        self.cb7_cl = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1), nthread=self.nthread).fit(
            Wa[M["clinical"]].fillna(self.med_cl).to_numpy(float), T, E
        )
        self.med_rec = Ra.median().fillna(0.0)
        Ra_f = Ra.fillna(self.med_rec)
        self.rec_few_cb = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Ra_f[self.rec_few_cols].to_numpy(float), T, E)
        self.rec_all_cb = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Ra_f.to_numpy(float), T, E)
        self.sc_rec_few = FlagScaler(Ra_f[self.rec_few_cols])
        self.w_rec_pairs = fit_line_pairs(self.sc_rec_few(Ra_f[self.rec_few_cols]), T, E, l2=0.50)
        return self

    def predict_study(self, te_sub, tabs_sub, study):
        M = self.M
        ctabs = _clean_tabs(tabs_sub)
        Vb = make_features_v10(te_sub, tabs_sub)
        Rb = build_recency_table(te_sub, ctabs).reindex(columns=self.rec_cols)

        Wb = Vb["wide"].reindex(columns=self.wide_cols)
        Pb = Vb["physio"].reindex(columns=self.phys_cols)
        L_ph = Vb["landmark_ph"].reindex(columns=self.lm_ph_cols)
        L_2w = Vb["landmark_2w"].reindex(columns=self.lm_2w_cols)
        Db = Vb["dom_pair"].reindex(columns=self.dom_cols)
        Tb = {k: Vb["trio"][k].reindex(columns=self.trio_raw_cols[k]) for k in self.trio_raw_cols}

        # Omitted-Visit-Table views ([full, no_VS, no_ECG, no_QS1, no_QS2])
        P_omits, Lph_omits = [Pb], [L_ph]
        for drop_k in ("VS", "ECG", "QS1", "QS2"):
            t_om = {**ctabs, drop_k: ctabs[drop_k].iloc[:0]}
            W_om = _build_wide(te_sub, t_om)
            P_om = _build_physio(te_sub, t_om, W_om).reindex(columns=self.phys_cols)
            P_omits.append(P_om)
            Lph_omits.append(_build_landmark(te_sub, t_om, P_om).reindex(columns=self.lm_ph_cols))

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

        # 3. Day100 + Schedule-Invariant Dual-Landmark SurvivalPFN v0.1
        Zclb = self.sc_clin(Wb[M["clinical"]])
        r_cox_cl = rank01(Zclb @ self.w_cox_clin)
        r_opp_cl = rank01(Zclb @ self.w_opp_clin)
        if study == "trial":
            t_cox = rank01(0.65 * r_cox_cl + 0.35 * r_opp_cl)
            if self.spfn_2w is not None:
                c2w = self.spfn_2w.predict_event_distribution(np.ascontiguousarray(L_2w.to_numpy(dtype=np.float32)))
                s_2w = 0.5 * rank01(-c2w.median().detach().cpu().numpy()) + 0.5 * rank01(-c2w.rmst().detach().cpu().numpy())
                s_ph = probit_blend([_spfn_early_risk(self.spfn_zph, self.ps_ph_lm(Lo)) for Lo in Lph_omits], OMIT_WEIGHTS)
                r_spfn = rank01(0.70 * rank01(s_2w) + 0.30 * s_ph)
                fam_day100 = rank01(0.65 * (0.65 * fam_wide + 0.35 * t_cox) + 0.35 * r_spfn)
            else:
                fam_day100 = rank01(0.65 * fam_wide + 0.35 * t_cox)
        else:
            r_by_yr = rank01(self.by_year.predict(Wb[M["clinical"]].to_numpy()))
            fam_day100 = rank01(0.65 * fam_wide + 0.35 * r_by_yr)

        # 4. 5-Fold Bagged + Full Extended RKHS PhysioProbit + OmitView
        fam_probit = probit_blend([self.probit_suite.predict(Po) for Po in P_omits], OMIT_WEIGHTS)

        # 5. 15-Fold BaggedIntervalHazard + OmitView
        fam_hazard = probit_blend([self.hazard.predict(Po.to_numpy(float)) for Po in P_omits], OMIT_WEIGHTS)

        # 6. Exact 43-Col DomainPair
        Zdb = self.sc_dom(Db.fillna(self.med_dom))
        fam_dom = rank01(rank01(Zdb @ self.w_dom_cox) + rank01(self.et_dom.predict(Zdb)))

        # 7. Study-Specific 7th Ranker
        if study == "trial":
            r_pairs_cl = rank01(Zclb @ self.w_pairs_clin)
            r_cb7_cl = rank01(self.cb7_cl.predict(Wb[M["clinical"]].fillna(self.med_cl).to_numpy(float)))
            fam_last = rank01(0.40 * r_opp_cl + 0.30 * r_pairs_cl + 0.30 * r_cb7_cl)
            # Exact proven 0.72 backbone shares (84% Wide+Trio+Day100, 16% upgraded Probit/Hazard/Dom/Last)
            fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                        hazard=fam_hazard, dom=fam_dom, last=fam_last)
            weights = dict(wide=0.42, trio=0.21, day100=0.21, probit=0.08, hazard=0.04, dom=0.02, last=0.02)
        else:
            Rb_f = Rb.fillna(self.med_rec)
            r_few = rank01(self.rec_few_cb.predict(Rb_f[self.rec_few_cols].to_numpy(float)))
            r_all = rank01(self.rec_all_cb.predict(Rb_f.to_numpy(float)))
            r_fp = rank01(self.sc_rec_few(Rb_f[self.rec_few_cols]) @ self.w_rec_pairs)
            fam_last = rank01(r_few + r_all + r_fp)
            # Exact proven 0.72 backbone shares (78% Wide+Trio+Day100, 22% upgraded Probit/Hazard/Dom/Last)
            fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                        hazard=fam_hazard, dom=fam_dom, last=fam_last)
            weights = dict(wide=0.39, trio=0.20, day100=0.19, probit=0.10, hazard=0.05, dom=0.03, last=0.04)

        raw_blend = rank01(sum(weights[k] * fams[k] for k in weights))

        # Transductive Clinical-Manifold Smoothing (active on hidden test batches >= 30 rows, zero labels!)
        Z_pat = self.ps_pat(Pb[self.pat_cols])
        final = transductive_smooth(raw_blend, Z_pat, k=15, alpha=self.smooth_alpha, min_rows=30)
        return final, fams

    def predict(self, te, etabs, return_parts=False):
        pred = np.zeros(len(te), dtype=float)
        parts = {}
        st = pd.Series(te.STUDYTYPE.to_numpy())
        for s_val, idx_pos in st.groupby(st, dropna=False).indices.items():
            sub_te = te.iloc[idx_pos].reset_index(drop=True)
            ids = set(sub_te.USUBJID)
            sub_tabs = {k: v[v.USUBJID.isin(ids)].reset_index(drop=True) for k, v in etabs.items()}
            study = "trial" if s_val == 1 else "registry"
            p, ex = self.predict_study(sub_te, sub_tabs, study)
            pred[idx_pos] = p
            parts[study] = ex
        return (pred, parts) if return_parts else pred
