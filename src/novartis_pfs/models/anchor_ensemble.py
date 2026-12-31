"""Version 17: Exact 0.999+-Parity 0.72 PublicBlend Backbone + Strictly Fixed-Window-Median,
max/min-Free Companions (Capped FreeTimeNoTher RMST+SVR + EarlyRiskKM + TimeCourseCox).

Key fixes over v15 (#1,109 LB) & v16 (over-diluted 0.70):
1. Restores exact 0.72 PublicBlend backbone at 68% weight with 5 exact parity fixes:
   - Exact XGBCox params (subsample=0.8, colsample_bynode=0.5, no extra colsample_bytree=0.5)
   - Exact build_features(full=False) wide panel + s_resid_unk + ETMart(clip=False) + rank01(fc_base)
   - Exact landmark_2w (ended_lately=NaN when missing) + pure landmark_2w SurvivalPFN (no landmark_ph)
   - Exact UnclippedProbitScale ProbitEnsemble with repeats=10 (50 bags)
   - Exact 25-fold RepeatedBaggedHazard
2. Replaces v15's physio-based Capped Agreement (RMSTHead + IPCW EarlyRisk on 155-col physio)
   with therapy-free, ECG-free, max/min-free 2-window FreeTimeNoTher (Ridge+ET+HGB+SVR):
   z_base + 0.12 * clip(z_ft - z_base, -0.75, +0.75) (exact romiro74 bounded normal-score pull).
3. Keeps v15's +72-spot LB-winning 68/20/12 normal-score blend with strictly 3-window-median
   EarlyRiskKM (with trial shift alignment) + TimeCourseCox (zero max/min/physio leakage).
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor

from novartis_pfs.features.clinical_panels import ID, menus_v8, usable_v8, _clean_tabs, _tally
from novartis_pfs.features.landmark_views import make_features_v10
from novartis_pfs.models.primitives import (
    rank01, martingale_target, FlagScaler, MedianScaler,
    fit_line_cox, fit_line_pairs, ByDayModel, WEEKS7, YEARS4, TRIO3,
)
from novartis_pfs.models.primitives import probit_scores
from novartis_pfs.models.recency_and_hazard import build_recency_table, RepeatedBaggedHazard
from novartis_pfs.models.probit_rankers import ProbitEnsembleV14
from novartis_pfs.models.temporal_companions import (
    series_block_v15, patient_views_v15, early_risk_km_v15, time_course_cox_v15,
)
from novartis_pfs.models.domain_blocks import FreeTimeNoTherV16


def _train_xgb_cox_v17(Xa, T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, eta=0.02, nthread=4):
    """Exact 0.72 PublicBlend XGBCox parameters (subsample=0.8, colsample_bynode=0.5)."""
    par = dict(
        objective="survival:cox", eta=eta, max_depth=max_depth, min_child_weight=mcw,
        subsample=0.8, colsample_bynode=0.5, reg_lambda=l2,
        seed=seed, verbosity=0, nthread=nthread,
    )
    return xgb.train(par, xgb.DMatrix(Xa, label=np.where(E == 1, T, -T)), rounds)


def _fix_wide_v17(W, main, ctabs):
    """Add s_resid_unk to match 100% of PublicBlend's build_features(full=False) columns."""
    out = W.copy()
    sur = ctabs["PriorSUR"]
    idx = main[ID]
    if len(sur) and "SURGERYRESIDIS" in sur.columns:
        out["s_resid_unk"] = _tally(sur, sur.SURGERYRESIDIS == 99).reindex(idx, fill_value=0.0).to_numpy(float)
    else:
        out["s_resid_unk"] = 0.0
    return out


def _fix_landmark_2w_v17(L2, main, ctabs):
    """Fix ended_lately to NaN when patient has no prior med end day <= 0 (exact PublicBlend parity)."""
    out = L2.copy()
    med = ctabs["PriorMED"]
    if len(med):
        m = med[med.PTMEDSTARTDAY <= 0]
        end = m[m.PTMEDENDDAY <= 0].groupby(ID).PTMEDENDDAY.max().reindex(main[ID])
        out["ended_lately"] = (end >= -365).astype(float).where(end.notna()).to_numpy(float)
    else:
        out["ended_lately"] = np.nan
    return out


def _capped_ft_pull(base_p, ft_p, alpha=0.12, cap_diff=0.75, min_rows=10):
    """Exact romiro74 bounded normal-score pull toward 29-col therapy-free FreeTimeNoTher."""
    if len(base_p) < min_rows:
        return rank01(base_p)
    zb, zf = probit_scores(base_p), probit_scores(ft_p)
    return rank01(zb + alpha * np.clip(zf - zb, -cap_diff, cap_diff))


class V17Ensemble:
    """Exact 0.72 PublicBlend backbone (68%) + Capped FreeTimeNoTher + EarlyRiskKM (20%) + TimeCourseCox (12%)."""

    def __init__(self, spfn_ckpt=None, spfn_pkg_dir=None, trio_seeds=(512, 539, 584, 617, 701),
                 nthread=4, spfn_device="cpu", probit_repeats=10, hazard_repeats=5,
                 use_capped_ft=True, blend_w=(0.68, 0.20, 0.12)):
        self.spfn_ckpt = spfn_ckpt
        self.spfn_pkg_dir = spfn_pkg_dir
        self.trio_seeds = trio_seeds
        self.nthread = nthread
        self.spfn_device = spfn_device
        self.probit_repeats = probit_repeats
        self.hazard_repeats = hazard_repeats
        self.use_capped_ft = use_capped_ft
        self.blend_w = blend_w

    def fit(self, tr, ttabs):
        T = tr.PROGRESSDAY.to_numpy(float)
        E = tr.PROGRESS.to_numpy(int)
        self.T_tr, self.E_tr = T, E
        ctabs = _clean_tabs(ttabs)
        Va = make_features_v10(tr, ttabs)
        Ra = build_recency_table(tr, ctabs)

        Wa = _fix_wide_v17(Va["wide"], tr, ctabs)
        L2a = _fix_landmark_2w_v17(Va["landmark_2w"], tr, ctabs)

        self.M = M = menus_v8(Wa)
        self.wide_cols = list(Wa.columns)
        self.phys_cols = usable_v8(Va["physio"])
        self.lm_2w_cols = [c for c in L2a.columns if L2a[c].nunique() > 1]
        self.dom_cols = list(Va["dom_pair"].columns)
        self.rec_cols = list(Ra.columns)
        self.rec_few_cols = self.rec_cols[:-14]
        self.trio_raw_cols = {k: list(v.columns) for k, v in Va["trio"].items()}

        Pa = Va["physio"][self.phys_cols]
        L_2w = L2a[self.lm_2w_cols]
        Da = Va["dom_pair"]
        Ta = Va["trio"]
        y_mart = martingale_target(T, E)

        # --- 1. Exact 0.72 WideClinical (ForkClinical: full=False, ETMart clip=False, exact XGBCox) ---
        self.sc_core = FlagScaler(Wa[M["core"]], clip=True)
        self.sc_core_et = FlagScaler(Wa[M["core"]], clip=False)
        Zca = self.sc_core(Wa[M["core"]])
        Zea = self.sc_core_et(Wa[M["core"]])
        self.w_cox_core = fit_line_cox(Zca, T, E, l2=1.0, norm_by="n")
        self.et_core0 = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zea, y_mart)
        self.et_core1 = ExtraTreesRegressor(450, min_samples_leaf=12, max_features=0.18, n_jobs=self.nthread, random_state=73).fit(Zea, y_mart)
        self.xgb_nos0 = _train_xgb_cox_v17(Wa[M["nosched"]].to_numpy(), T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, nthread=self.nthread)
        self.xgb_bag = [
            (ck, _train_xgb_cox_v17(Wa[M[ck]].to_numpy(), T, E, seed=sd, max_depth=d, rounds=rd, mcw=8, l2=8.0, nthread=self.nthread))
            for ck, sd, d, rd in (("core", 31, 2, 340), ("nosched", 47, 2, 400), ("nosched", 89, 3, 245), ("core", 97, 1, 540))
        ]
        self.xgb_clin = _train_xgb_cox_v17(Wa[M["clinical"]].to_numpy(), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)

        # --- 2. Exact 0.72 MultiViewTrio (exact XGBCox for tree branch) ---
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
        self.trio_tree = _train_xgb_cox_v17(Ta["tree"].to_numpy(float), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)
        self.sc_raw = MedianScaler(Ta["raw"], centre="mean", ddof=0, floor=None, percentiles=False, limit=5.0)
        self.w_raw = fit_line_cox(self.sc_raw(Ta["raw"]), T, E, l2=0.10, norm_by="events")

        # --- 3. Exact 0.72 Day100 + Pure landmark_2w SurvivalPFN v0.1 ---
        self.sc_clin = FlagScaler(Wa[M["clinical"]])
        Zcla = self.sc_clin(Wa[M["clinical"]])
        self.w_cox_clin = fit_line_cox(Zcla, T, E, l2=0.15, norm_by="n")
        self.w_opp_clin = fit_line_cox(Zcla, T, E, l2=0.25, by_opponents=True)
        self.w_pairs_clin = fit_line_pairs(Zcla, T, E, l2=0.30, balance=True)
        self.by_year = ByDayModel(YEARS4, kind="hist").fit(Wa[M["clinical"]].to_numpy(), T, E)

        self.spfn_2w = None
        if self.spfn_ckpt is not None:
            import torch
            if self.spfn_pkg_dir and str(self.spfn_pkg_dir) not in sys.path:
                sys.path.insert(0, str(self.spfn_pkg_dir))
            from survivalpfn.survival_estimator import SurvivalEstimator
            t_sh = np.maximum(T.astype(np.float32) - 99.0, 0.5)
            e_f = E.astype(np.float32)
            torch.manual_seed(19)
            self.spfn_2w = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(L_2w.to_numpy(dtype=np.float32)), T=t_sh, delta=e_f)

        # --- 4. Exact 0.72 ProbitEnsembleV14 (UnclippedProbitScale, repeats=10 -> 50 bags) ---
        self.probit_ens = ProbitEnsembleV14(repeats=self.probit_repeats, nthread=self.nthread).fit(Va["physio"], T, E)

        # --- 5. Exact 0.72 25-Fold RepeatedBaggedHazard ---
        self.hazard = RepeatedBaggedHazard(n_repeats=self.hazard_repeats, nthread=self.nthread).fit(Pa.to_numpy(float), T, E)

        # --- 6. Exact 0.72 DomainPair ---
        self.med_dom = Da.median().fillna(0.0)
        self.sc_dom = FlagScaler(Da.fillna(self.med_dom))
        Zda = self.sc_dom(Da.fillna(self.med_dom))
        self.w_dom_cox = fit_line_cox(Zda, T, E, l2=0.30, norm_by="n")
        self.et_dom = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zda, y_mart)

        # --- 7. Exact 0.72 Study-Specific 7th Ranker ---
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

        # --- 8. Strictly Fixed-Window-Median, max/min-Free, ECG-Free Companions ---
        self.free_time = FreeTimeNoTherV16(nthread=self.nthread).fit(L2a.reset_index(drop=True), T, E)
        self.sb_tr = series_block_v15(tr, ttabs)
        self.pv_tr = patient_views_v15(tr, ttabs, sb=self.sb_tr)
        return self

    def predict_study(self, te_sub, tabs_sub, study):
        M = self.M
        ctabs = _clean_tabs(tabs_sub)
        Vb = make_features_v10(te_sub, tabs_sub)
        Rb = build_recency_table(te_sub, ctabs).reindex(columns=self.rec_cols)

        Wb = _fix_wide_v17(Vb["wide"], te_sub, ctabs).reindex(columns=self.wide_cols)
        L2b_full = _fix_landmark_2w_v17(Vb["landmark_2w"], te_sub, ctabs)
        L_2w = L2b_full.reindex(columns=self.lm_2w_cols)
        Pb_full = Vb["physio"]
        Pb = Pb_full.reindex(columns=self.phys_cols)
        Db = Vb["dom_pair"].reindex(columns=self.dom_cols)
        Tb = {k: Vb["trio"][k].reindex(columns=self.trio_raw_cols[k]) for k in self.trio_raw_cols}

        # 1. Exact 0.72 WideClinical
        Zcb = self.sc_core(Wb[M["core"]])
        Zeb = self.sc_core_et(Wb[M["core"]])
        r_cox = rank01(Zcb @ self.w_cox_core)
        r_et0 = rank01(self.et_core0.predict(Zeb))
        r_et1 = rank01(self.et_core1.predict(Zeb))
        r_xgb0 = rank01(self.xgb_nos0.predict(xgb.DMatrix(Wb[M["nosched"]].to_numpy()), output_margin=True))
        r_xbag = np.mean([rank01(m.predict(xgb.DMatrix(Wb[M[ck]].to_numpy()), output_margin=True)) for ck, m in self.xgb_bag], axis=0)
        r_xclin = rank01(self.xgb_clin.predict(xgb.DMatrix(Wb[M["clinical"]].to_numpy()), output_margin=True))
        fc_base = rank01((r_cox + r_xgb0 + r_et0) / 3.0)
        fc_dom = 0.23 * r_cox + 0.47 * (0.25 * r_xgb0 + 0.75 * r_xbag) + 0.30 * (0.55 * r_et0 + 0.45 * r_et1)
        fam_wide = rank01(0.78 * (0.65 * fc_base + 0.35 * fc_dom) + 0.22 * r_xclin)

        # 2. Exact 0.72 MultiViewTrio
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

        # 3. Exact 0.72 Day100 + Pure landmark_2w SurvivalPFN
        Zclb = self.sc_clin(Wb[M["clinical"]])
        r_cox_cl = rank01(Zclb @ self.w_cox_clin)
        r_opp_cl = rank01(Zclb @ self.w_opp_clin)
        if study == "trial":
            t_cox = rank01(0.65 * r_cox_cl + 0.35 * r_opp_cl)
            if self.spfn_2w is not None:
                c2w = self.spfn_2w.predict_event_distribution(np.ascontiguousarray(L_2w.to_numpy(dtype=np.float32)))
                r_spfn = rank01(0.5 * rank01(-c2w.median().detach().cpu().numpy()) + 0.5 * rank01(-c2w.rmst().detach().cpu().numpy()))
                fam_day100 = rank01(0.65 * (0.65 * fam_wide + 0.35 * t_cox) + 0.35 * r_spfn)
            else:
                fam_day100 = rank01(0.65 * fam_wide + 0.35 * t_cox)
        else:
            r_by_yr = rank01(self.by_year.predict(Wb[M["clinical"]].to_numpy()))
            fam_day100 = rank01(0.65 * fam_wide + 0.35 * r_by_yr)

        # 4-7. Exact 0.72 ProbitEnsemble (50 bags), RepeatedBaggedHazard, DomainPair, Last
        fam_probit = self.probit_ens.predict(Pb_full)
        fam_hazard = rank01(self.hazard.predict(Pb.to_numpy(float)))
        Zdb = self.sc_dom(Db.fillna(self.med_dom))
        fam_dom = rank01(rank01(Zdb @ self.w_dom_cox) + rank01(self.et_dom.predict(Zdb)))

        if study == "trial":
            r_pairs_cl = rank01(Zclb @ self.w_pairs_clin)
            r_cb7_cl = rank01(self.cb7_cl.predict(Wb[M["clinical"]].fillna(self.med_cl).to_numpy(float)))
            fam_last = rank01(0.40 * r_opp_cl + 0.30 * r_pairs_cl + 0.30 * r_cb7_cl)
            w7 = dict(wide=0.42, trio=0.21, day100=0.21, probit=0.08, hazard=0.04, dom=0.02, last=0.02)
        else:
            Rb_f = Rb.fillna(self.med_rec)
            r_few = rank01(self.rec_few_cb.predict(Rb_f[self.rec_few_cols].to_numpy(float)))
            r_all = rank01(self.rec_all_cb.predict(Rb_f.to_numpy(float)))
            r_fp = rank01(self.sc_rec_few(Rb_f[self.rec_few_cols]) @ self.w_rec_pairs)
            fam_last = rank01(r_few + r_all + r_fp)
            w7 = dict(wide=0.39, trio=0.20, day100=0.19, probit=0.10, hazard=0.05, dom=0.03, last=0.04)

        fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                    hazard=fam_hazard, dom=fam_dom, last=fam_last)
        base_pred = rank01(sum(w7[k] * fams[k] for k in w7))

        # 8. Strictly Fixed-Window-Median Companions (Capped FreeTimeNoTher + EarlyRiskKM + TimeCourseCox)
        p_ft = self.free_time.predict(L2b_full.reset_index(drop=True))
        anchor = _capped_ft_pull(base_pred, p_ft, alpha=0.12, cap_diff=0.75, min_rows=10) if self.use_capped_ft else base_pred

        sb_te = series_block_v15(te_sub, tabs_sub)
        pv_te = patient_views_v15(te_sub, tabs_sub, sb=sb_te)
        p_km = early_risk_km_v15(self.pv_tr, pv_te, self.T_tr, self.E_tr, transform=(study == "trial"))
        p_tc = time_course_cox_v15(self.sb_tr, sb_te, self.T_tr, self.E_tr)

        w_anc, w_km, w_tc = self.blend_w
        if len(te_sub) <= 1:
            final = np.full(len(te_sub), 0.5)
        else:
            final = rank01(w_anc * probit_scores(anchor) + w_km * probit_scores(p_km) + w_tc * probit_scores(p_tc))
        return final, {**fams, "base_072": base_pred, "free_time": p_ft, "anchor": anchor, "early_km": p_km, "time_course": p_tc}

    def predict(self, te, etabs, return_parts=False):
        pred = np.zeros(len(te), dtype=float)
        parts = {}
        dom = pd.Series(np.where(te.STUDYTYPE.to_numpy() == 1, "trial", "registry"))
        for study, idx_pos in dom.groupby(dom).indices.items():
            sub_te = te.iloc[idx_pos].reset_index(drop=True)
            ids = set(sub_te[ID])
            sub_tabs = {k: v[v[ID].isin(ids)].reset_index(drop=True) for k, v in etabs.items()}
            p, ex = self.predict_study(sub_te, sub_tabs, study)
            pred[idx_pos] = p
            parts[study] = ex
        return (pred, parts) if return_parts else pred
