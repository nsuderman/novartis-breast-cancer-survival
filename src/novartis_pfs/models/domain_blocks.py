"""Version 16 Swarm Production Blocks: Clean, leak-free, 100% Kaggle CPU-ready survival paradigms.

Assembled from our 3-agent swarm:
- Agent 1: 6-Block EarlyRiskKM v16 (`early_km_v16_predict`) & Residualized TimeCourseKM v16 (`time_course_km_v16_predict`)
- Agent 2: Multi-View Omit-Invariant SurvivalPFN v0.1 (`MultiViewSurvivalPFNV16`),
           Multi-Task KM Pseudo-Value Trees (`PseudoTreeEnsembleV16`),
           Multi-Distribution Censored Parametric AFT (`CensoredAFTEnsembleV16`)
- Agent 3: 100% ECG/Count/Therapy-Free ReducedKernel + Oncology Composites + 5-Fold Bag + Table Omission (`ReducedKernelOncBagV16`),
           Therapy-Free ProgressionFreeTime RMST+SVR (`FreeTimeNoTherV16`),
           Closed-Form Graph-Laplacian Quadratic Pairwise Ranker (`LaplacianPairQuadV16`)
"""
import re
import sys
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.special import expit, log_ndtr, ndtri
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVR
from catboost import CatBoostRegressor

from novartis_pfs.features.clinical_panels import ID, _clean_tabs, usable_v8
from novartis_pfs.features.landmark_views import YEAR, make_features_v10
from novartis_pfs.models.primitives import rank01
from novartis_pfs.models.primitives import probit_scores, probit_blend
from novartis_pfs.models.probit_rankers import UnclippedProbitScale
from novartis_pfs.models.temporal_companions import add_oncology_composites, series_block_v15

_V16_COMP_COLS = [
    "m_et_n", "m_ch_n", "m_et_last_end", "m_et_resist", "m_et_years",
    "m_adj_et_gap", "m_relapse12_adj", "m_adv_et", "m_adv_ch", "m_line2", "p_fulv_line2",
    "p_dfi_y", "p_recent_dx", "p_late_relapse", "p_bone_only", "p_nonbone_n",
]
_V16_HORIZONS_SH = np.array([180.0, 270.0, 365.0, 550.0, 730.0, 1095.0], dtype=np.float32) - 99.0
_V16_EARLY_W = np.array([0.16, 0.24, 0.25, 0.17, 0.11, 0.07], dtype=float)
_V16_SITES = [f"METALOC{k}" for k in range(1, 7)]
_V16_RECEPTORS = [f"RECSTATUS{k}" for k in (1, 2, 3)]
_V16_VISIT_DAY = {"VS": "VSTESTDAY", "ECG": "ECGDAY", "ECOG": "ECOGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}
_V16_UNDATED_RE = re.compile(r"^(SAE|CTC|MH|CMCOUNT|CMATC|p_ae_rib|p_ther|AEACNRIB)")
_V16_LM99_ECOG = ["ecog_max99", "ecog_last99", "ecog_mean99", "ecog_worse", "ecog_last_worse", "ecog_ge1", "ecog_ge2"]
_V16_LM99_CLEAN10 = _V16_LM99_ECOG + ["weight_min_pct99", "weight_last_pct99", "QOL_RES_last99"]
_V16_BLK_WEIGHTS_6 = {"base": 0.24, "tx": 0.15, "onco": 0.19, "initial": 0.11, "change": 0.13, "lm99": 0.18}
_V16_TIME_COLS_NOTHER = [
    "AGEGROUP", "MENOSTAT", "META", "LOC", "grade_high", "denovo", "sites",
    *_V16_SITES, *_V16_RECEPTORS,
    "since", "prior", "classes", "pd", "free",
    "ECOG_base", "ECOG_last", "burden_base", "burden_last", "burden_change", "weight_change",
]


def _yes_v16(s):
    return s.fillna(False).astype(float) if isinstance(s, pd.Series) else np.asarray(s, float)


def winsor_probit_v16(r, cap=2.5):
    r = np.asarray(r, float)
    if len(r) <= 1:
        return np.zeros_like(r)
    return np.clip(probit_scores(r), -cap, cap)


def _safe_blend_v16(arrs, weights=None):
    w = np.ones(len(arrs), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    n = len(arrs[0])
    if n <= 1:
        return np.full(n, 0.5, dtype=float)
    if n < 5:
        out = np.zeros(n, dtype=float)
        for wi, a in zip(w, arrs):
            a = np.asarray(a, dtype=float)
            sd = float(np.std(a))
            out += wi * ((a - float(np.mean(a))) / sd if sd > 1e-12 else 0.0)
        return rank01(out)
    return probit_blend(arrs, w)


# ==============================================================================
# AGENT 1: 6-Block EarlyRiskKM v16 & Residualized TimeCourseKM v16
# ==============================================================================
def build_clinical_blocks_v16(patients, visits):
    ids_p = patients[ID]
    ctabs = _clean_tabs(visits)
    n_p = len(patients)

    static = {}
    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC", "HISTGRAD",
        *[f"THERAPY{i}" for i in range(1, 6)], *_V16_SITES, *_V16_RECEPTORS,
    ]:
        static[c] = patients[c].replace(99, np.nan).to_numpy(float) if c in patients.columns else np.full(n_p, np.nan)
    sites = patients[_V16_SITES].sum(axis=1)
    static["sites"] = sites.to_numpy(float)
    static["age_band"] = (patients.AGEGROUP <= 2).to_numpy(float)
    static["initial"] = (patients.STAGEINIT == 8).to_numpy(float)
    static["interval"] = np.log1p((-patients.STAGEINITDAY).clip(0.0, 10000.0)).to_numpy(float)

    for k in ("PriorMED", "PriorRAD", "PriorSUR"):
        t_df = ctabs[k]
        ds = {"PriorMED": ["PTMEDSTARTDAY", "PTMEDENDDAY"],
              "PriorRAD": ["RADIOSTARTDAY", "RADIOENDDAY"],
              "PriorSUR": ["SURGERYDAY"]}[k]
        if len(t_df):
            static[k] = np.log1p(ids_p.map(t_df.groupby(ID).size()).fillna(0.0)).to_numpy(float)
            for day in ds:
                delta = -ids_p.map(t_df.loc[t_df[day] <= 99].groupby(ID)[day].max()).clip(upper=0.0)
                for tau in (180.0, 1095.0):
                    static[day + str(tau)] = (1.0 / (1.0 + delta / tau)).fillna(0.0).to_numpy(float)
        else:
            static[k] = np.zeros(n_p, float)
            for day in ds:
                for tau in (180.0, 1095.0):
                    static[day + str(tau)] = np.zeros(n_p, float)

    med = ctabs["PriorMED"]
    if len(med):
        for key, cond in {
            "recent": med.PTMEDSET == 3, "stop": med.PTMEDREAS == 1,
            "pd": med.PTMEDBRESP == 4, "ongoing": med.PTMEDENDDAY.isna() & med.PTMEDSTARTDAY.notna(),
        }.items():
            static[key] = ids_p.isin(med.loc[cond, ID]).to_numpy(float)
    else:
        for key in ("recent", "stop", "pd", "ongoing"):
            static[key] = np.zeros(n_p, float)

    onco_base, onco_tx = {}, {}
    dx_days = -patients.STAGEINITDAY.astype(float)
    denovo = (patients.STAGEINIT == 8).astype(float)
    soft = patients[[f"METALOC{k}" for k in (1, 3, 4, 5, 6)]].fillna(0.0).sum(axis=1)
    liver = patients.METALOC4.fillna(0.0)
    grade = patients.HISTGRAD.replace(99, np.nan)
    pr = patients.RECSTATUS2

    onco_base["p_dfi_y"] = np.log1p((dx_days / YEAR).mask(denovo == 1.0, 0.0).clip(lower=0.0)).to_numpy(float)
    onco_base["p_recent_dx"] = _yes_v16(dx_days < 180.0).to_numpy(float)
    onco_base["p_late_relapse"] = _yes_v16((denovo == 0.0) & (dx_days > 5.0 * YEAR)).to_numpy(float)
    onco_base["p_bone_only"] = _yes_v16((patients.METALOC2 == 1.0) & (soft == 0.0)).to_numpy(float)
    onco_base["p_nonbone_n"] = soft.to_numpy(float)
    onco_base["p_liver_multi"] = _yes_v16((liver == 1) & (sites >= 2)).to_numpy(float)
    onco_base["p_liver_rec"] = _yes_v16((liver == 1) & (denovo == 0)).to_numpy(float)
    onco_base["p_pr_neg"] = (pr == 0).astype(float).where(pr.notna()).to_numpy(float)
    onco_base["p_high_grade"] = (grade >= 3).astype(float).where(grade.notna()).to_numpy(float)
    onco_base["p_liver_x_prneg"] = (liver * (pr == 0).fillna(False).astype(float)).to_numpy(float)
    onco_base["p_liver_x_hgrade"] = (liver * (grade >= 3).fillna(False).astype(float)).to_numpy(float)
    onco_base["p_hgrade_x_prneg"] = ((grade >= 3).fillna(False).astype(float) * (pr == 0).fillna(False).astype(float)).to_numpy(float)

    if len(med):
        endo = med[med.PTMEDNAM.between(1, 4)]
        chemo = med[med.PTMEDNAM.between(5, 6)]
        sz = lambda t_sub: ids_p.map(t_sub.groupby(ID).size()).fillna(0.0) if len(t_sub) else pd.Series(0.0, index=patients.index)
        onco_tx["m_et_n"] = np.log1p(sz(endo)).to_numpy(float)
        onco_tx["m_ch_n"] = np.log1p(sz(chemo)).to_numpy(float)
        et_last_end = -ids_p.map(endo.groupby(ID).PTMEDENDDAY.max()) if len(endo) else pd.Series(np.nan, index=patients.index)
        onco_tx["m_et_last_end_rec"] = (1.0 / (1.0 + et_last_end.clip(lower=0.0) / 365.0)).fillna(0.0).to_numpy(float)
        onco_tx["m_et_resist"] = _yes_v16(et_last_end < 365.0).to_numpy(float)
        et_years = ids_p.map(((endo.PTMEDENDDAY.fillna(0.0) - endo.PTMEDSTARTDAY) / YEAR).clip(lower=0.0).groupby(endo[ID]).sum()).fillna(0.0) if len(endo) else pd.Series(0.0, index=patients.index)
        onco_tx["m_et_years"] = np.log1p(et_years).to_numpy(float)
        adj = endo[endo.PTMEDSET.isin([1, 2])]
        adj_gap = -ids_p.map(adj.PTMEDENDDAY.fillna(1.0).groupby(adj[ID]).max()) if len(adj) else pd.Series(np.nan, index=patients.index)
        onco_tx["m_adj_et_gap_rec"] = (1.0 / (1.0 + adj_gap.clip(lower=0.0) / 365.0)).fillna(0.0).to_numpy(float)
        rel12 = _yes_v16(adj_gap < 365.0)
        onco_tx["m_relapse12_adj"] = rel12.to_numpy(float)
        adv_et = sz(endo[endo.PTMEDSET == 3])
        adv_ch = sz(chemo[chemo.PTMEDSET == 3])
        onco_tx["m_adv_et"] = np.log1p(adv_et).to_numpy(float)
        onco_tx["m_adv_ch"] = np.log1p(adv_ch).to_numpy(float)
        line2 = _yes_v16((rel12 == 1.0) | (adv_et > 0.0))
        onco_tx["m_line2"] = line2.to_numpy(float)
        onco_tx["p_fulv_line2"] = (patients.THERAPY1.fillna(0.0) * line2).to_numpy(float)
    else:
        for c in ("m_et_n", "m_ch_n", "m_et_last_end_rec", "m_et_resist", "m_et_years",
                  "m_adj_et_gap_rec", "m_relapse12_adj", "m_adv_et", "m_adv_ch", "m_line2", "p_fulv_line2"):
            onco_tx[c] = np.zeros(n_p, float)

    state, change, lm99 = {}, {}, {}
    vs, ecg, qs1, qs2, ecog = ctabs["VS"].copy(), ctabs["ECG"].copy(), ctabs["QS1"].copy(), ctabs["QS2"].copy(), ctabs["ECOG"].copy()
    if len(vs):
        for col, (lo, hi) in [("WEIGHT", (30, 180)), ("HRTRATE", (35, 185)), ("SYSBP", (65, 225)), ("DIABP", (32, 130)), ("HEIGHT", (100, 230))]:
            vs[col] = vs[col].where(vs[col].between(lo, hi))
        good = (vs.SYSBP - vs.DIABP).between(10, 140)
        vs["SYSBP"], vs["DIABP"] = vs.SYSBP.where(good), vs.DIABP.where(good)
    if len(ecg):
        ecg["EGHEARTRAT"] = ecg["EGHEARTRAT"].where(ecg["EGHEARTRAT"].between(35, 185))
        ecg["QTCFTIME"] = ecg["QTCFTIME"].where(ecg["QTCFTIME"].between(240, 650))
    if len(qs1):
        for c in ("SCORE1", "SCORE2", "SCORE3"):
            qs1[c] = qs1[c].where(qs1[c].between(0, 100))
    if len(qs2):
        for c in ("SCORE4", "SCORE5"):
            qs2[c] = qs2[c].where(qs2[c].between(0, 100))
    if len(ecog):
        ecog["ECOG"] = ecog["ECOG"].where(ecog["ECOG"].between(0, 4))

    fhr_parts = []
    if len(vs):
        fhr_parts.append(vs[[ID, "VSTESTDAY", "HRTRATE"]].set_axis([ID, "DAY", "FUSED_HR"], axis=1).dropna())
    if len(ecg):
        fhr_parts.append(ecg[[ID, "ECGDAY", "EGHEARTRAT"]].set_axis([ID, "DAY", "FUSED_HR"], axis=1).dropna())
    fhr = pd.concat(fhr_parts, ignore_index=True) if fhr_parts else pd.DataFrame(columns=[ID, "DAY", "FUSED_HR"])

    t_specs = [
        ("VS", vs, "VSTESTDAY", ["WEIGHT", "HRTRATE", "SYSBP", "DIABP"]),
        ("ECOG", ecog, "ECOGDAY", ["ECOG"]),
        ("QS1", qs1, "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        ("QS2", qs2, "QSDAY", ["SCORE4", "SCORE5"]),
        ("ECG", ecg, "ECGDAY", ["EGHEARTRAT", "QTCFTIME"]),
    ]
    for key, t_df, day, cols in t_specs:
        t_sub = t_df[t_df[day].between(-45, 99)] if len(t_df) else t_df
        def _win(a, b):
            if len(t_sub) == 0:
                return pd.DataFrame(np.nan, index=ids_p, columns=cols)
            sub = t_sub[t_sub[day].between(a, b)]
            if len(sub) == 0:
                return pd.DataFrame(np.nan, index=ids_p, columns=cols)
            r = sub.groupby([ID, day])[cols].median().reset_index()
            return r.groupby(ID)[cols].median().reindex(ids_p)

        early, middle, late = _win(-45, 14), _win(15, 55), _win(56, 99)
        for col in cols:
            x, y, z = [r[col].to_numpy(float) for r in (early, middle, late)]
            state[col] = x
            if col == "WEIGHT":
                x_pos = np.where(x > 0, x, np.nan)
                y, z = 100.0 * (y / x_pos - 1.0), 100.0 * (z / x_pos - 1.0)
            else:
                y, z = y - x, z - x
            change[col] = np.where(np.isfinite(z), z, 0.5 * y)
            change["lag_" + col] = z - y

        if len(t_sub):
            per_day = t_sub.groupby([ID, day])[cols].median().reset_index().sort_values([ID, day], kind="stable")
            g = per_day.groupby(ID)
            for col in cols:
                if col == "ECOG":
                    emax = g[col].max().reindex(ids_p).to_numpy(float)
                    elast = g[col].last().reindex(ids_p).to_numpy(float)
                    emean = g[col].mean().reindex(ids_p).to_numpy(float)
                    efirst = g[col].first().reindex(ids_p).to_numpy(float)
                    lm99["ecog_max99"], lm99["ecog_last99"], lm99["ecog_mean99"] = emax, elast, emean
                    lm99["ecog_worse"] = np.where(np.isfinite(emax) & np.isfinite(efirst), (emax > efirst).astype(float), np.nan)
                    lm99["ecog_last_worse"] = np.where(np.isfinite(elast) & np.isfinite(efirst), (elast > efirst).astype(float), np.nan)
                    lm99["ecog_ge1"] = np.where(np.isfinite(emax), (emax >= 1).astype(float), np.nan)
                    lm99["ecog_ge2"] = np.where(np.isfinite(emax), (emax >= 2).astype(float), np.nan)
                elif col == "WEIGHT":
                    wmin = g[col].min().reindex(ids_p).to_numpy(float)
                    wfirst = g[col].first().reindex(ids_p).to_numpy(float)
                    wlast = g[col].last().reindex(ids_p).to_numpy(float)
                    wf_pos = np.where(wfirst > 0, wfirst, np.nan)
                    lm99["weight_min_pct99"] = 100.0 * (wmin / wf_pos - 1.0)
                    lm99["weight_last_pct99"] = 100.0 * (wlast / wf_pos - 1.0)
                elif col == "HRTRATE":
                    lm99["hr_max99"] = g[col].max().reindex(ids_p).to_numpy(float)
                    lm99["hr_last99"] = g[col].last().reindex(ids_p).to_numpy(float)
                elif col == "SYSBP":
                    lm99["sysbp_min99"] = g[col].min().reindex(ids_p).to_numpy(float)
                elif col.startswith("SCORE"):
                    lm99[col + "_last99"] = g[col].last().reindex(ids_p).to_numpy(float)
                    lm99[col + ("_max99" if col in ("SCORE3", "SCORE4") else "_min99")] = (
                        g[col].max() if col in ("SCORE3", "SCORE4") else g[col].min()
                    ).reindex(ids_p).to_numpy(float)
        else:
            if key == "ECOG":
                for c in _V16_LM99_ECOG:
                    lm99[c] = np.full(n_p, np.nan)
            elif key == "VS":
                for c in ("weight_min_pct99", "weight_last_pct99", "hr_max99", "hr_last99", "sysbp_min99"):
                    lm99[c] = np.full(n_p, np.nan)
            elif key in ("QS1", "QS2"):
                for col in cols:
                    lm99[col + "_last99"] = np.full(n_p, np.nan)
                    lm99[col + ("_max99" if col in ("SCORE3", "SCORE4") else "_min99")] = np.full(n_p, np.nan)

    def _qol_win(a, b):
        parts = []
        for t_df, scols, signs in [(qs1, ["SCORE1", "SCORE2", "SCORE3"], [1, 1, -1]),
                                   (qs2, ["SCORE4", "SCORE5"], [-1, 1])]:
            if len(t_df) == 0:
                continue
            sub = t_df[t_df["QSDAY"].between(a, b)]
            if len(sub) == 0:
                continue
            r = sub.groupby([ID, "QSDAY"])[scols].median().reset_index().groupby(ID)[scols].median().reindex(ids_p)
            for c, sgn in zip(scols, signs):
                v = r[c].to_numpy(float)
                parts.append(v if sgn == 1 else (100.0 - v))
        if not parts:
            return np.full(n_p, np.nan)
        M = np.vstack(parts)
        cnt = np.isfinite(M).sum(axis=0)
        return np.where(cnt >= 2, np.nansum(M, axis=0) / np.maximum(cnt, 1), np.nan)

    qe, qm, ql = _qol_win(-45, 14), _qol_win(15, 55), _qol_win(56, 99)
    state["QOL_RES"] = qe
    qy, qz = qm - qe, ql - qe
    change["QOL_RES"] = np.where(np.isfinite(qz), qz, 0.5 * qy)
    change["lag_QOL_RES"] = qz - qy

    Mq = np.vstack([lm99["SCORE1_last99"], lm99["SCORE2_last99"], 100.0 - lm99["SCORE3_last99"],
                    100.0 - lm99["SCORE4_last99"], lm99["SCORE5_last99"]])
    cntq = np.isfinite(Mq).sum(axis=0)
    lm99["QOL_RES_last99"] = np.where(cntq >= 2, np.nansum(Mq, axis=0) / np.maximum(cntq, 1), np.nan)

    if len(fhr):
        fhr_sub = fhr[fhr["DAY"].between(-45, 99)]
        def _fw(a, b):
            sub = fhr_sub[fhr_sub["DAY"].between(a, b)]
            if len(sub) == 0:
                return np.full(n_p, np.nan)
            return sub.groupby([ID, "DAY"])["FUSED_HR"].median().reset_index().groupby(ID)["FUSED_HR"].median().reindex(ids_p).to_numpy(float)
        fe, fm, fl = _fw(-45, 14), _fw(15, 55), _fw(56, 99)
        state["FUSED_HR"] = fe
        fy, fz = fm - fe, fl - fe
        change["FUSED_HR"] = np.where(np.isfinite(fz), fz, 0.5 * fy)
        change["lag_FUSED_HR"] = fz - fy
    else:
        state["FUSED_HR"] = change["FUSED_HR"] = change["lag_FUSED_HR"] = np.full(n_p, np.nan)

    s_df = pd.DataFrame(static)
    x = s_df[[k for k in s_df if not k.startswith("Prior")]].copy()
    for c in ("STAGEINIT", "MENOSTAT", "HISTGRAD", "AGEGROUP", "STAGEBSL"):
        for val in range(1, 9):
            x[f"{c}_{val}"] = (patients[c] == val).to_numpy(float)
    x["site2"] = s_df.sites.ge(2).astype(float)
    x["site3"] = s_df.sites.ge(3).astype(float)
    x["fast"] = np.exp(patients.STAGEINITDAY.clip(upper=0.0).to_numpy(float) / 730.0) * (1.0 - s_df.initial.to_numpy(float))

    tx = pd.DataFrame(index=s_df.index)
    tx["med_count"], tx["surgery_count"], tx["rad_count"] = s_df.PriorMED, s_df.PriorSUR, s_df.PriorRAD
    for setting in (1, 2, 3):
        part = med.loc[med.PTMEDSET.eq(setting) & (med.PTMEDSTARTDAY.le(99) | med.PTMEDSTARTDAY.isna())].copy() if len(med) else pd.DataFrame()
        if len(part):
            part["end"] = part.PTMEDENDDAY.where(part.PTMEDENDDAY <= 99)
            part["days"] = np.log1p((part.end - part.PTMEDSTARTDAY).clip(0.0, 10000.0) / 180.0)
            part["near"] = np.exp(part.end.clip(upper=0.0) / 730.0)
            part["cnt"] = part.PTMEDREAS.eq(1).astype(float)
            part["open"] = part.end.isna().astype(float)
            part["fast"] = np.exp(-part.days) * part.near
            g = part.groupby(ID)
            for key in ("days", "near", "cnt", "open", "fast"):
                tx[f"{setting}{key}"] = patients[ID].map(g[key].max()).fillna(0.0).to_numpy(float)
            tx[f"{setting}num"] = np.log1p(patients[ID].map(g.PTMEDSTARTDAY.nunique()).fillna(0.0)).to_numpy(float)
        else:
            for key in ("days", "near", "cnt", "open", "fast", "num"):
                tx[f"{setting}{key}"] = 0.0

    return dict(
        static=s_df, state=pd.DataFrame(state), change=pd.DataFrame(change),
        base_raw=x, tx_raw=tx,
        onco_base=pd.DataFrame(onco_base), onco_tx=pd.DataFrame(onco_tx),
        lm99=pd.DataFrame(lm99),
    )


def _jackknife_targets_v16(days, events, taus=(180, 270, 365, 550, 730, 912, 1095)):
    days, events = np.asarray(days, float), np.asarray(events, bool)
    n_s = len(days)
    knots, counts = np.unique(days[events], return_counts=True)
    total = np.sum(days[:, None] >= knots, axis=0)
    keep = (total > 20) & (knots <= 1550.0)
    knots, counts, total = knots[keep], counts[keep], total[keep]
    complete = np.cumprod(1.0 - counts / total)
    sub_risk = total - (days[:, None] >= knots)
    sub_events = counts - ((days[:, None] == knots) & events[:, None])
    deleted = np.cumprod(1.0 - sub_events / sub_risk, axis=1)
    failure = 1.0 - n_s * complete + (n_s - 1) * deleted
    xs = {}
    for tau in taus:
        mask = knots < tau
        if mask.any():
            length = np.diff(np.r_[knots[mask], float(tau)])
            xs[f"lost{tau}"] = failure[:, mask] @ length / (tau - 99.0)
        m2 = knots <= tau
        if m2.any():
            xs[f"risk{tau}"] = failure[:, m2][:, -1]
    return pd.DataFrame(xs)


def _affinity_v16(A, B, transform=False):
    n_a = len(A)
    a = A.astype(float).to_numpy()
    q = B.reindex(columns=A.columns).astype(float).to_numpy()
    valid = np.sum(np.isfinite(a), axis=0) >= 50
    a, q = a[:, valid], q[:, valid]
    if a.shape[1] == 0:
        return np.zeros((n_a, n_a)), np.zeros((len(q), n_a))
    lo, md, hi = np.nanpercentile(a, [1, 50, 99], axis=0)
    q_fin_frac = np.isfinite(q).mean(axis=0)
    x = np.clip(np.where(np.isfinite(a), a, md), lo, hi)
    y = np.clip(np.where(np.isfinite(q), q, md), lo, hi)
    sd = x.std(0)
    keep = sd > 1e-7
    if not keep.any():
        return np.zeros((n_a, n_a)), np.zeros((len(q), n_a))
    x, y, q_fin_frac, sd = x[:, keep], y[:, keep], q_fin_frac[keep], sd[keep]
    if transform and len(y) >= 75:
        mean, scale = x.mean(0), sd
        y_sd = y.std(0)
        do_tr = (q_fin_frac >= 0.25) & (y_sd > 1e-6)
        shift = np.clip(y.mean(0) - mean, -scale, scale)
        y_new = y - 0.65 * shift
        y_new = mean + (y_new - mean) / np.clip((y_sd + 1e-7) / (scale + 1e-7), 0.67, 1.5) ** 0.5
        y = np.where(do_tr, y_new, y)
    x_mu = x.mean(0)
    W = np.clip((x - x_mu) / sd, -3.0, 3.0)
    Q = np.clip((y - x_mu) / sd, -3.0, 3.0)
    L = np.vstack((W, Q))
    L -= W.mean(0)
    denom = max(float(np.mean(np.sum(L[:n_a] ** 2, axis=1))), 1e-8)
    gram = L @ L[:n_a].T / denom
    mass = np.einsum("ij,ij->i", L, L) / denom
    distance = (mass[:, None] + mass[None, :n_a] - 2.0 * gram).clip(0.0)
    K = 0.50 * gram + 0.25 * np.mean([np.exp(-g * distance) for g in (0.25, 0.5, 1.0)], axis=0) + 0.25 * np.exp(-0.7 * np.sqrt(distance + 1e-8))
    K -= K[:n_a].mean(0)
    K -= K.mean(1)[:, None]
    return K[:n_a], K[n_a:]


def early_km_v16_predict(fit_blk, query_blk, days, events, lm_subset="ecog",
                         taus=(270, 365, 550), use_cols=("risk270", "lost365", "risk365", "lost550"),
                         penalties=(2.0, 5.0, 12.0, 25.0), transform=False):
    def _views(blk):
        lm = blk["lm99"][_V16_LM99_ECOG] if lm_subset == "ecog" else blk["lm99"][_V16_LM99_CLEAN10]
        return {
            "base": blk["base_raw"], "tx": blk["tx_raw"],
            "onco": pd.concat([blk["onco_base"], blk["onco_tx"]], axis=1),
            "initial": blk["state"], "change": blk["change"], "lm99": lm,
        }
    fv, qv = _views(fit_blk), _views(query_blk)
    K, L = 0.0, 0.0
    for block, w in _V16_BLK_WEIGHTS_6.items():
        fk, qk = _affinity_v16(fv[block], qv[block], transform=transform)
        K = K + w * fk
        L = L + w * qk
    eigvals, U = eigh(0.5 * (K + K.T))
    eigvals = np.maximum(eigvals, 0.0)
    target = _jackknife_targets_v16(days, events, taus=taus)
    cols = list(target.columns) if use_cols is None else [c for c in use_cols if c in target.columns]
    J = target[cols].to_numpy(float)
    J = (J - J.mean(0)) / np.where(J.std(0) > 1e-8, J.std(0), 1.0)
    UtJ, LU = U.T @ J, L @ U
    preds = [probit_scores((LU @ (UtJ / (eigvals[:, None] + float(pen)))).mean(axis=1)) for pen in penalties]
    return rank01(np.mean(preds, axis=0))


def time_course_km_v16_predict(fit_blk, query_blk, T, E,
                               taus=(180, 270, 365, 550, 730, 912, 1095), penalties=(3.0, 8.0, 20.0)):
    def _tcb(blk):
        st = pd.concat([blk["static"], blk["onco_base"], blk["onco_tx"]], axis=1)
        return (st, blk["state"], blk["change"], blk["lm99"][_V16_LM99_ECOG])
    fit_sb, query_sb = _tcb(fit_blk), _tcb(query_blk)

    def _tr(A, B):
        X = A.to_numpy(float)
        U = B.reindex(columns=A.columns).to_numpy(float)
        valid = np.isfinite(X).sum(0) >= 55
        X, U = X[:, valid], U[:, valid]
        if X.shape[1] == 0:
            return np.zeros((len(A), 0)), np.zeros((len(B), 0)), []
        low, med, high = np.nanpercentile(X, [2, 50, 98], axis=0)
        sd = np.nanstd(np.clip(X, low, high), axis=0)
        keep = sd > 1e-8
        scale = np.where(keep, sd, 1.0)
        apply = lambda Z: np.clip((np.clip(Z, low, high) - med) / scale, -3.5, 3.5)[:, keep]
        return apply(X), apply(U), A.columns[valid][keep].tolist()

    a, b, _ = _tr(fit_sb[0], query_sb[0])
    c, d, _ = _tr(fit_sb[1], query_sb[1])
    x, u = [np.nan_to_num(np.c_[z, h]) for z, h in ((a, c), (b, d))]
    x_mu = x.mean(0)
    x, u = x - x_mu, u - x_mu
    y, v, names = _tr(fit_sb[2], query_sb[2])
    lm_tr, lm_te, _ = _tr(fit_sb[3], query_sb[3])
    reg_diag = np.diag([0.0] + [40.0] * x.shape[1])

    def _resid(Y_tr, Y_te):
        Z_tr, Z_te = np.zeros_like(Y_tr), np.zeros_like(Y_te)
        for j in range(Y_tr.shape[1]):
            ok = np.isfinite(Y_tr[:, j])
            other = np.isfinite(Y_te[:, j])
            if ok.sum() < 20:
                continue
            H = np.c_[np.ones(ok.sum()), x[ok]]
            beta = np.linalg.solve(H.T @ H + reg_diag, H.T @ Y_tr[ok, j])
            Z_tr[ok, j] = Y_tr[ok, j] - H @ beta
            if other.any():
                Z_te[other, j] = Y_te[other, j] - beta[0] - u[other] @ beta[1:]
        return Z_tr, Z_te

    z, w = _resid(y, v)
    lm_z, lm_w = _resid(lm_tr, lm_te) if lm_tr.shape[1] > 0 else (np.zeros((len(x), 0)), np.zeros((len(u), 0)))

    def _design(Z, base):
        main = [j for j, k in enumerate(names) if not k.startswith("lag_")]
        lag = [j for j, k in enumerate(names) if k.startswith("lag_")]
        delta = Z[:, main]
        terms = [0.70 * Z[:, lag]] if lag else []
        for k in ("THERAPY1", "THERAPY2", "recent", "initial"):
            if k in base.columns:
                terms.append(0.85 * delta * (base[k].fillna(0.5).to_numpy(float)[:, None] - 0.5))
        return delta, np.column_stack(terms) if terms else np.zeros((len(Z), 0))

    dyn, mod = _design(z, fit_sb[0])
    move, cross = _design(w, query_sb[0])
    X = np.column_stack([x, lm_z, dyn, mod])
    X_mu = X.mean(0)
    A = X - X_mu
    Q = np.column_stack([u, lm_w, move, cross]) - X_mu
    base_lam = np.r_[np.full(x.shape[1], 0.18), np.full(lm_z.shape[1], 0.30), np.full(dyn.shape[1], 0.45), np.full(mod.shape[1], 0.7 / 0.55)]

    target = _jackknife_targets_v16(T, E, taus=taus)
    J = target.to_numpy(float)
    J = (J - J.mean(0)) / np.where(J.std(0) > 1e-8, J.std(0), 1.0)
    w_feat = 1.0 / np.sqrt(base_lam)
    Aw, Qw = A * w_feat[None, :], Q * w_feat[None, :]
    L = np.vstack((Aw, Qw))
    n_a = len(Aw)
    denom = max(float(np.mean(np.sum(Aw ** 2, axis=1))), 1e-8)
    gram = L @ Aw.T / denom
    mass = np.einsum("ij,ij->i", L, L) / denom
    dist = (mass[:, None] + mass[None, :n_a] - 2.0 * gram).clip(0.0)
    K = 0.55 * gram + 0.25 * np.exp(-0.5 * dist) + 0.20 * np.exp(-0.7 * np.sqrt(dist + 1e-8))
    K -= K[:n_a].mean(0)
    K -= K.mean(1)[:, None]
    eigvals, U = eigh(0.5 * (K[:n_a] + K[:n_a].T))
    eigvals = np.maximum(eigvals, 0.0)
    UtJ, LU = U.T @ J, K[n_a:] @ U
    preds = [probit_scores((LU @ (UtJ / (eigvals[:, None] + float(pen)))).mean(axis=1)) for pen in penalties]
    return rank01(np.mean(preds, axis=0))


# ==============================================================================
# AGENT 2: Multi-View SurvivalPFN v0.1, Pseudo-Value Trees, Censored AFT
# ==============================================================================
class MultiViewSurvivalPFNV16:
    """4 orthogonal ECG-free <=94-col views + OmitView + Dual Probit/Raw on shared SurvivalPFN v0.1."""
    def __init__(self, ckpt_path=None, pkg_dir=None, device="cpu", temp=1.4, icl_model=None):
        self.ckpt_path, self.pkg_dir, self.device, self.temp, self.icl_model = ckpt_path, pkg_dir, device, temp, icl_model

    @staticmethod
    def _build_views(feat):
        W, P, Lph, L2, (_, _, sb_chg) = feat["W"], feat["P"], feat["Lph"], feat["L2"], feat["sb"]
        comp_new = W[[c for c in _V16_COMP_COLS if c in W.columns and c not in Lph.columns]].copy()
        v1 = pd.concat([Lph[[c for c in Lph.columns if not c.startswith("g_")]], comp_new], axis=1)
        d99_cols = ["WEIGHT", "HRTRATE", "SYSBP", "ECOG", "SCORE1", "SCORE2", "SCORE3", "SCORE4", "SCORE5"]
        v2 = pd.concat([v1, sb_chg[[c for c in d99_cols if c in sb_chg.columns]].add_prefix("d99_").reset_index(drop=True)], axis=1)
        l2_cols = ["burden_base", "burden_last", "burden_change", "unwell_base", "unwell_last",
                   "ECOG_change", "weight_change", "rate_to_pressure_last", "free", "ended_lately"]
        v3 = pd.concat([v1, L2[[c for c in l2_cols if c in L2.columns]].add_prefix("l2_").reset_index(drop=True)], axis=1)
        p_extra = ["q_ecog_x_symp", "q_ecog_x_res", "p_ecog_x_shock", "p_pp_over_age",
                   "v_MEAN_AP_mean", "v_BSA_mean", "v_FUSED_HR_slope", "e_ECOG_max",
                   "q_QS1_NET_mean", "q_QS2_NET_mean"]
        v4 = pd.concat([v1, P[[c for c in p_extra if c in P.columns and c not in v1.columns]].reset_index(drop=True)], axis=1)
        return dict(v1=v1, v2=v2, v3=v3, v4=v4)

    @staticmethod
    def _omit_filter(cols, omit_tab):
        if omit_tab is None:
            return cols
        if omit_tab == "VS":
            return [c for c in cols if not c.startswith(("v_", "d99_WEIGHT", "d99_HR", "d99_SYS", "l2_weight", "l2_rate"))]
        if omit_tab == "QS1":
            return [c for c in cols if not any(x in c for x in ("SCORE1", "SCORE2", "SCORE3", "QS1", "GLOBAL_RESERVE", "burden"))]
        if omit_tab == "QS2":
            return [c for c in cols if not any(x in c for x in ("SCORE4", "SCORE5", "QS2", "GLOBAL_RESERVE", "burden"))]
        return cols

    def _fit_one(self, Xa_df, t_sh, e_f, scale, SurvivalEstimator, torch):
        keep = [c for c in Xa_df.columns if Xa_df[c].nunique() > 1]
        Xa_d = Xa_df[keep]
        if scale == "probit":
            ps = UnclippedProbitScale(Xa_d)
            Xa = ps(Xa_d).astype(np.float32)
        else:
            ps = None
            Xa = Xa_d.to_numpy(dtype=np.float32)
        torch.manual_seed(19)
        est = SurvivalEstimator(device=self.device, model_path=None, icl_model=self.icl_model).fit(
            X=np.ascontiguousarray(Xa), T=t_sh, delta=e_f
        )
        est.temperature = self.temp
        return (keep, ps, est)

    @staticmethod
    def _pred_one(spec, Xq_df, torch):
        keep, ps, est = spec
        Xq_d = Xq_df.reindex(columns=keep)
        Xq = ps(Xq_d).astype(np.float32) if ps is not None else Xq_d.to_numpy(dtype=np.float32)
        curve = est.predict_event_distribution(np.ascontiguousarray(Xq))
        med = -curve.median().detach().cpu().numpy()
        rmst = -curve.rmst().detach().cpu().numpy()
        n_b = len(Xq)
        dev = curve.probs.device
        fail_mat = np.vstack([
            1.0 - curve.survival_at(torch.full((n_b,), float(tk), dtype=torch.float32, device=dev)).detach().cpu().numpy()
            for tk in _V16_HORIZONS_SH
        ])
        early_w = _V16_EARLY_W @ fail_mat
        return _safe_blend_v16([med, rmst, early_w], [0.20, 0.25, 0.55])

    def fit(self, tr, feat):
        if self.icl_model is None and self.ckpt_path is None:
            self.active = False
            return self
        import torch
        if self.pkg_dir and str(self.pkg_dir) not in sys.path:
            sys.path.insert(0, str(self.pkg_dir))
        from survivalpfn.survival_estimator import SurvivalEstimator
        if self.icl_model is None:
            loader = SurvivalEstimator(device=self.device, model_path=str(self.ckpt_path))
            loader.load_model()
            self.icl_model = loader.icl_model
        self.active = True
        views = self._build_views(feat)
        t_sh = np.maximum(tr.PROGRESSDAY.to_numpy(np.float32) - 99.0, 0.5)
        e_f = tr.PROGRESS.to_numpy(np.float32)
        self.omit_specs, self.raw_specs = {}, {}
        for vk in ("v1", "v2", "v3", "v4"):
            cols = list(views[vk].columns)
            self.omit_specs[vk] = [
                self._fit_one(views[vk][self._omit_filter(cols, om)], t_sh, e_f, "probit", SurvivalEstimator, torch)
                for om in (None, "VS", "QS1", "QS2")
            ]
        for vk in ("v2", "v4"):
            self.raw_specs[vk] = self._fit_one(views[vk], t_sh, e_f, "raw", SurvivalEstimator, torch)
        return self

    def predict(self, feat):
        if not self.active:
            return None
        import torch
        views = self._build_views(feat)
        parts, weights = [], []
        for vk, w_v in (("v1", 0.20), ("v2", 0.22), ("v3", 0.20), ("v4", 0.22)):
            om_preds = [self._pred_one(sp, views[vk], torch) for sp in self.omit_specs[vk]]
            parts.append(_safe_blend_v16(om_preds, [0.46, 0.18, 0.18, 0.18]))
            weights.append(w_v)
        for vk, w_r in (("v2", 0.08), ("v4", 0.08)):
            parts.append(self._pred_one(self.raw_specs[vk], views[vk], torch))
            weights.append(w_r)
        return _safe_blend_v16(parts, weights)


class PseudoTreeEnsembleV16:
    """Multi-Task KM Jackknife Pseudo-Value CatBoost Huber + MultiRMSE + ExtraTrees + ElasticNet (ECG-free)."""
    def __init__(self, nthread=4):
        self.nthread = nthread

    @staticmethod
    def _build_X(feat):
        W, P, L2, (_, sb_early, sb_chg) = feat["W"], feat["P"], feat["L2"], feat["sb"]
        comp_add = W[[c for c in _V16_COMP_COLS if c in W.columns and c not in P.columns]].copy()
        if "p_bone_only" in W.columns:
            comp_add["p_bone_only_v15"] = W["p_bone_only"]
        X = pd.concat([
            P, comp_add,
            sb_early.add_prefix("sb_e_").reset_index(drop=True),
            sb_chg.add_prefix("sb_d_").reset_index(drop=True),
        ], axis=1)
        ecg_drop = [c for c in X.columns if c.startswith("g_") or "EGHEARTRAT" in c or "QTCFTIME" in c]
        X_safe = X.drop(columns=ecg_drop)
        l2_cols = ["burden_base", "burden_last", "burden_change", "unwell_base", "unwell_last", "weight_change", "rate_to_pressure_last"]
        X_safe = pd.concat([X_safe, L2[[c for c in l2_cols if c in L2.columns]].add_prefix("l2_").reset_index(drop=True)], axis=1)
        return X_safe.replace([np.inf, -np.inf], np.nan).astype(float)

    def fit(self, tr, feat):
        T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
        X_raw = self._build_X(feat)
        self.cols = usable_v8(X_raw)
        X_df = X_raw[self.cols]
        X_np = X_df.to_numpy(float)
        self.ps = UnclippedProbitScale(X_df)
        Zp = self.ps(X_df)

        J_df = _jackknife_targets_v16(T, E, taus=(270, 365, 550, 730))
        Y5 = J_df[["risk270", "risk365", "lost365", "lost550", "lost730"]].to_numpy(float)
        Y5 = np.clip((Y5 - Y5.mean(0)) / np.where(Y5.std(0) > 1e-8, Y5.std(0), 1.0), -3.0, 3.0)
        Y4, y5_m = Y5[:, :4], Y5.mean(axis=1)

        self.cb_huber = [
            CatBoostRegressor(
                loss_function="Huber:delta=1.0", iterations=360, depth=dep, learning_rate=0.03,
                l2_leaf_reg=22.0, rsm=0.50, bootstrap_type="Bernoulli", subsample=0.75,
                random_seed=sd, thread_count=self.nthread, verbose=0, allow_writing_files=False,
            ).fit(X_np, y5_m)
            for sd, dep in ((11, 3), (29, 3), (53, 4), (71, 4))
        ]
        self.cb_multi = [
            CatBoostRegressor(
                loss_function="MultiRMSE", iterations=360, depth=dep, learning_rate=0.03,
                l2_leaf_reg=22.0, rsm=0.50, bootstrap_type="Bernoulli", subsample=0.75,
                random_seed=sd, thread_count=self.nthread, verbose=0, allow_writing_files=False,
            ).fit(X_np, Y5)
            for sd, dep in ((13, 3), (37, 4), (67, 4))
        ]
        self.et4 = ExtraTreesRegressor(500, min_samples_leaf=14, max_features=0.22, n_jobs=self.nthread, random_state=31).fit(Zp, Y4)
        self.et5 = ExtraTreesRegressor(500, min_samples_leaf=14, max_features=0.22, n_jobs=self.nthread, random_state=47).fit(Zp, Y5)
        self.enets = []
        for al in (0.04, 0.08):
            self.enets.append(ElasticNet(alpha=al, l1_ratio=0.35, max_iter=3000, random_state=0).fit(Zp, y5_m))
            for h in range(Y5.shape[1]):
                self.enets.append(ElasticNet(alpha=al * 1.2, l1_ratio=0.35, max_iter=3000, random_state=0).fit(Zp, Y5[:, h]))
        return self

    def predict(self, feat):
        X_df = self._build_X(feat).reindex(columns=self.cols)
        X_np, Zp = X_df.to_numpy(float), self.ps(X_df)
        p_huber = np.mean([m.predict(X_np) for m in self.cb_huber], axis=0)
        p_multi = np.mean([m.predict(X_np).mean(axis=1) for m in self.cb_multi], axis=0)
        p_et = 0.5 * self.et4.predict(Zp).mean(axis=1) + 0.5 * self.et5.predict(Zp).mean(axis=1)
        p_enet = np.mean([m.predict(Zp) for m in self.enets], axis=0)
        return _safe_blend_v16([p_huber, p_multi, p_et, p_enet], [0.30, 0.30, 0.20, 0.20])


def _fit_censored_aft_v16(Za, T_tr, E_tr, family="lognormal", l2=3.0, shift_c=0.5):
    y = np.log(np.maximum(T_tr - 99.0, 0.5) + shift_c)
    e = E_tr.astype(float)
    m, p = Za.shape
    y_mu, y_sd = float(y.mean()), max(float(y.std()), 0.1)

    def obj(params):
        b0 = params[0]
        log_sig = np.clip(params[1], -2.5, 2.0)
        sig = np.exp(log_sig)
        beta = params[2:]
        mu = b0 + Za @ beta
        z = np.clip((y - mu) / sig, -12.0, 12.0)
        if family == "loglogistic":
            sp = np.logaddexp(0.0, z)
            nll = np.mean(e * (log_sig - z) + (1.0 + e) * sp)
            dz = ((1.0 + e) * expit(z) - e) / m
        elif family == "lognormal":
            c_nll = -log_ndtr(-z)
            nll = np.mean(e * (log_sig + 0.5 * z * z) + (1.0 - e) * c_nll)
            mills = np.exp(-0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - log_ndtr(-z))
            dz = (e * z + (1.0 - e) * mills) / m
        else:
            ez = np.exp(np.clip(z, -12.0, 8.0))
            nll = np.mean(e * (log_sig - z) + ez)
            dz = (ez - e) / m
        d_log_sig = float(np.mean(e) - np.sum(dz * z))
        d_mu = -dz / sig
        return float(nll + 0.5 * l2 * (beta @ beta)), np.r_[float(d_mu.sum()), d_log_sig, Za.T @ d_mu + l2 * beta]

    init = np.zeros(p + 2)
    init[0], init[1] = y_mu, np.log(y_sd)
    return minimize(obj, init, jac=True, method="L-BFGS-B", options={"maxiter": 400}).x[2:]


class _Poly2RKHSV16:
    def __init__(self, g=0.30):
        self.g = g

    def _k(self, A, B):
        lin = (A @ B.T) / max(A.shape[1], 1)
        return lin + self.g * lin * lin

    def fit_transform(self, Za):
        self.Za = Za
        K = self._k(Za, Za)
        self.m, self.mm = K.mean(axis=0), K.mean()
        Kc = 0.5 * ((K - self.m - self.m[:, None] + self.mm) + (K - self.m - self.m[:, None] + self.mm).T)
        ev, U = np.linalg.eigh(Kc)
        keep = ev > max(ev[-1], 1e-12) * 1e-6
        sq = np.sqrt(ev[keep])
        self.B = U[:, keep] / sq
        return U[:, keep] * sq

    def transform(self, Zq):
        Kt = self._k(Zq, self.Za)
        return (Kt - self.m - Kt.mean(axis=1, keepdims=True) + self.mm) @ self.B


class CensoredAFTEnsembleV16:
    """Parametric right-censored AFT (Log-Normal + Log-Logistic + Weibull) + OmitView + Poly2 RKHS."""
    @staticmethod
    def _build_X(feat):
        W, P, (_, sb_early, sb_chg) = feat["W"], feat["P"], feat["sb"]
        cn = [c for c in _V16_COMP_COLS if c in W.columns and c not in P.columns]
        return pd.concat([
            P, W[cn],
            sb_early.add_prefix("sbe_").reset_index(drop=True),
            sb_chg.add_prefix("sbd_").reset_index(drop=True),
        ], axis=1).replace([np.inf, -np.inf], np.nan).astype(float)

    @staticmethod
    def _omit_cols(cols, tab):
        if tab is None:
            return cols
        if tab == "VS":
            return [c for c in cols if not c.startswith(("v_", "sbe_WEIGHT", "sbe_HR", "sbe_SYS", "sbe_DIA", "sbd_WEIGHT", "sbd_HR", "sbd_SYS", "sbd_DIA", "sbd_lag_WEIGHT", "sbd_lag_HR", "sbd_lag_SYS", "sbd_lag_DIA"))]
        if tab == "ECG":
            return [c for c in cols if not c.startswith("g_") and "EGHEARTRAT" not in c and "QTCFTIME" not in c]
        if tab == "QS1":
            return [c for c in cols if not any(x in c for x in ("SCORE1", "SCORE2", "SCORE3", "QS1", "GLOBAL_RESERVE"))]
        if tab == "QS2":
            return [c for c in cols if not any(x in c for x in ("SCORE4", "SCORE5", "QS2", "GLOBAL_RESERVE"))]
        return cols

    def fit(self, tr, feat):
        T, E = tr.PROGRESSDAY.to_numpy(float), tr.PROGRESS.to_numpy(int)
        X = self._build_X(feat)
        self.cols_f = usable_v8(X)
        self.cols_s = self._omit_cols(self.cols_f, "ECG")
        self.omit_models = []
        for tab in (None, "VS", "ECG", "QS1", "QS2"):
            kc = self._omit_cols(self.cols_f, tab)
            ps = UnclippedProbitScale(X[kc])
            Zo = ps(X[kc])
            self.omit_models.append((
                kc, ps,
                _fit_censored_aft_v16(Zo, T, E, "lognormal", 2.5, 0.5),
                _fit_censored_aft_v16(Zo, T, E, "lognormal", 3.5, 45.0),
                _fit_censored_aft_v16(Zo, T, E, "loglogistic", 3.5, 15.0),
            ))
        self.ps_s = UnclippedProbitScale(X[self.cols_s])
        Zs = self.ps_s(X[self.cols_s])
        self.b_safe_ln = _fit_censored_aft_v16(Zs, T, E, "lognormal", 2.5, 0.5)
        self.b_safe_ll = _fit_censored_aft_v16(Zs, T, E, "loglogistic", 3.0, 0.5)
        self.b_safe_wb = _fit_censored_aft_v16(Zs, T, E, "weibull", 3.0, 0.5)
        self.rk_p2 = _Poly2RKHSV16(g=0.30)
        Phi_p2 = self.rk_p2.fit_transform(Zs)
        self.b_kp2_ln = _fit_censored_aft_v16(Phi_p2, T, E, "lognormal", 0.04, 45.0)
        self.b_kp2_ll = _fit_censored_aft_v16(Phi_p2, T, E, "loglogistic", 0.04, 45.0)
        return self

    def predict(self, feat):
        X = self._build_X(feat)
        om_ln0, om_ln45, om_ll15 = [], [], []
        for kc, ps, b_ln0, b_ln45, b_ll15 in self.omit_models:
            Zo = ps(X.reindex(columns=kc))
            om_ln0.append(-(Zo @ b_ln0))
            om_ln45.append(-(Zo @ b_ln45))
            om_ll15.append(-(Zo @ b_ll15))
        ow = [0.40, 0.15, 0.15, 0.15, 0.15]
        Zs = self.ps_s(X.reindex(columns=self.cols_s))
        Qp2 = self.rk_p2.transform(Zs)
        return _safe_blend_v16(
            [_safe_blend_v16(om_ln0, ow), _safe_blend_v16(om_ln45, ow), _safe_blend_v16(om_ll15, ow),
             -(Zs @ self.b_safe_ln), -(Zs @ self.b_safe_ll), -(Zs @ self.b_safe_wb),
             -(Qp2 @ self.b_kp2_ln), -(Qp2 @ self.b_kp2_ll)],
            [0.16, 0.14, 0.16, 0.12, 0.12, 0.08, 0.12, 0.10],
        )


# ==============================================================================
# AGENT 3: ReducedKernelOncBag, FreeTimeNoTher (RMST+SVR), LaplacianPairQuad
# ==============================================================================
def _tally_v16(df, cond):
    return cond.groupby(df[ID]).sum() if len(df) else pd.Series(dtype=float)


def _traj_v16(table, day, value, prefix):
    if len(table) == 0 or value not in table.columns or day not in table.columns:
        return None
    d = table[[ID, day, value]].dropna().sort_values([ID, day])
    if d.empty:
        return None
    x, y = d[day].astype(float), d[value].astype(float)
    by = d.groupby(ID)[value]
    n = pd.Series(1.0, index=d.index).groupby(d[ID]).sum()
    sx, sy = x.groupby(d[ID]).sum(), y.groupby(d[ID]).sum()
    sxx, sxy = (x * x).groupby(d[ID]).sum(), (x * y).groupby(d[ID]).sum()
    spread = n * sxx - sx ** 2
    out = by.agg(["first", "last", "min", "max", "mean"])
    out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
    dist = d[day].abs() + 1000.0 * (d[day] > 0)
    near = d.assign(dist=dist)[d[day] <= 14].sort_values([ID, "dist"], kind="stable")
    out["base"] = near.groupby(ID)[value].first()
    out["late"] = d[d[day] >= 56].groupby(ID)[value].last()
    out["dlate"] = out["late"] - out["base"]
    return out.add_prefix(prefix)


def _build_reduced_dom_onc_v16(base, tabs):
    b = base.set_index(ID)
    ids = b.index
    cols = dict(
        p_age=b.AGEGROUP, p_meno=b.MENOSTAT, p_eth_cauc=_yes_v16(b.ETHNIC == 1),
        p_stageinit=b.STAGEINIT, p_denovo=_yes_v16(b.STAGEINIT == 8).where(b.STAGEINIT.notna()),
        p_stagebsl=b.STAGEBSL, p_dx_days=-b.STAGEINITDAY,
        p_logdx=np.log1p((-b.STAGEINITDAY).clip(lower=0)), p_meta=b.META, p_loc=b.LOC,
    )
    for k in range(1, 7):
        cols[f"p_metaloc{k}"] = b[f"METALOC{k}"]
    cols["p_nmeta"] = b[_V16_SITES].sum(axis=1, min_count=1)
    for k in (1, 2, 3):
        cols[f"p_rec{k}"] = b[f"RECSTATUS{k}"]
    cols["p_grade"] = b.HISTGRAD.mask(b.HISTGRAD == 99)
    F = pd.DataFrame(cols, index=ids)

    vs = tabs["VS"]
    if len(vs):
        vs = vs.copy()
        h = vs.groupby(ID).HEIGHT.median()
        vs["BMI"] = vs.WEIGHT / (vs[ID].map(h) / 100.0) ** 2
        vs["WEIGHT"] = vs.WEIGHT.astype(float)
    for tname, (pref, dcol, vals) in {
        "VS": ("v_", "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"]),
        "ECOG": ("e_", "ECOGDAY", ["ECOG"]),
        "QS1": ("q_", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        "QS2": ("q_", "QSDAY", ["SCORE4", "SCORE5"]),
    }.items():
        t = vs if tname == "VS" else tabs[tname]
        if len(t) == 0:
            continue
        parts = [_traj_v16(t, dcol, v, f"{pref}{v}_") for v in vals if v in t.columns]
        parts = [p for p in parts if p is not None]
        if parts:
            F = F.join(parts)
    if "v_WEIGHT_first" in F and "v_WEIGHT_last" in F:
        F["v_wpct_last"] = 100.0 * (F.v_WEIGHT_last - F.v_WEIGHT_first) / F.v_WEIGHT_first.replace(0, np.nan)
    if "e_ECOG_first" in F and "e_ECOG_last" in F:
        F["e_worse"] = _yes_v16(F.e_ECOG_last > F.e_ECOG_first).where(F.e_ECOG_last.notna())

    med, rad, sur = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]
    cnts, vals_d = {}, {}
    if len(med):
        g = med.groupby(ID)
        cnts["m_n"] = g.size()
        vals_d["m_nclass"] = g.PTMEDNAM.nunique()
        for k in range(1, 7):
            cnts[f"m_cls{k}"] = _tally_v16(med, med.PTMEDNAM == k)
        for k in (1, 2, 3):
            cnts[f"m_set{k}"] = _tally_v16(med, med.PTMEDSET == k)
        cnts["m_reas_prog"] = _tally_v16(med, med.PTMEDREAS == 1)
        cnts["m_resp_pd"] = _tally_v16(med, med.PTMEDBRESP == 4)
        vals_d["m_resp_best"] = g.PTMEDBRESP.min()
        vals_d["m_last_end"] = -g.PTMEDENDDAY.max()
        vals_d["m_first_start"] = -g.PTMEDSTARTDAY.min()
        vals_d["m_last_start"] = -g.PTMEDSTARTDAY.max()
        cnts["m_ongoing"] = _tally_v16(med, med.PTMEDENDDAY.isna() | (med.PTMEDENDDAY > 0))
        cnts["m_recent_met"] = _tally_v16(med, (med.PTMEDSET == 3) & (med.PTMEDSTARTDAY > -730))
    if len(rad):
        g = rad.groupby(ID)
        cnts["r_n"] = g.size()
        vals_d["r_last_end"] = -g.RADIOENDDAY.max()
        vals_d["r_first_start"] = -g.RADIOSTARTDAY.min()
        for k in (1, 2, 3):
            cnts[f"r_set{k}"] = _tally_v16(rad, rad.RADIOSET == k)
    if len(sur):
        g = sur.groupby(ID)
        cnts["s_n"] = g.size()
        vals_d["s_last"] = -g.SURGERYDAY.max()
        vals_d["s_first"] = -g.SURGERYDAY.min()
        cnts["s_resid"] = _tally_v16(sur, sur.SURGERYRESIDIS == 1)

    for k in ("m_n", "m_reas_prog", "m_resp_pd", "m_ongoing", "m_recent_met",
              *[f"m_cls{i}" for i in range(1, 7)], *[f"m_set{i}" for i in (1, 2, 3)],
              "r_n", *[f"r_set{i}" for i in (1, 2, 3)], "s_n", "s_resid"):
        F[k] = cnts[k].reindex(ids).fillna(0.0) if k in cnts else 0.0
    for k in ("m_nclass", "m_resp_best", "m_last_end", "m_first_start", "m_last_start",
              "r_last_end", "r_first_start", "s_last", "s_first"):
        F[k] = vals_d[k].reindex(ids) if k in vals_d else np.nan
    F = F.astype(float)

    g = lambda c: F[c] if c in F else pd.Series(np.nan, index=ids)
    rec = lambda d, tau: (1.0 / (1.0 + d.clip(lower=0) / tau)).fillna(0.0)
    flag = lambda m, known=None: m.astype(float) if known is None else m.astype(float).where(known.notna())
    Z = pd.DataFrame(index=ids)
    for c in (
        "p_age", "p_meno", "p_eth_cauc", "p_stageinit", "p_denovo", "p_stagebsl", "p_logdx",
        "p_meta", "p_loc", "p_nmeta", "p_grade", *[f"p_metaloc{k}" for k in range(1, 7)],
        *[f"p_rec{k}" for k in (1, 2, 3)], "m_n", "m_nclass", "m_reas_prog", "m_resp_pd",
        "m_resp_best", "m_ongoing", "m_recent_met", *[f"m_cls{k}" for k in range(1, 7)],
        *[f"m_set{k}" for k in (1, 2, 3)], "r_n", *[f"r_set{k}" for k in (1, 2, 3)], "s_n", "s_resid",
    ):
        if c in F:
            Z[c] = F[c]

    liver, prneg = flag(g("p_metaloc4") == 1), flag(g("p_rec2") == 0, g("p_rec2"))
    recurrent, young = flag(g("p_denovo") == 0), flag(g("p_age") <= 2)
    ecog, high = g("e_ECOG_last").fillna(0.5), flag(g("p_grade") >= 3, g("p_grade"))
    met_dx = g("p_dx_days").where(recurrent == 1)

    for c in ("m_last_start", "m_last_end", "r_last_end", "s_last", "m_first_start"):
        Z["p_log_" + c] = np.log1p(g(c).clip(lower=0))
    for tau in (365, 1095):
        Z[f"p_rc_start_{tau}"] = rec(g("m_last_start"), tau)
        Z[f"p_rc_end_{tau}"] = rec(g("m_last_end"), tau)
        Z[f"p_rc_dx_{tau}"] = rec(met_dx, tau)
    Z["p_rc_rad"], Z["p_rc_sur"] = rec(g("r_last_end"), 730), rec(g("s_last"), 730)
    Z["p_rc_max"] = Z[["p_rc_start_365", "p_rc_end_365", "p_rc_rad", "p_rc_sur"]].max(axis=1)
    Z["p_endo_res"] = flag((g("m_reas_prog") > 0) | ((g("m_n") > 0) & (g("m_last_end") <= 365)))
    Z["p_early_relapse"] = flag((recurrent == 1) & (g("p_dx_days") < 1825))
    Z["p_lv_recurrent"], Z["p_lv_ecog"] = liver * recurrent, liver * (ecog + 0.5)
    Z["p_lv_grade"], Z["p_lv_prneg"] = liver * g("p_grade").fillna(2), liver * prneg.fillna(0)
    Z["p_lv_young"], Z["p_lv_recency"] = liver * young, liver * Z["p_rc_start_365"]
    Z["p_lv_multi"] = liver * (g("p_nmeta") >= 2)
    Z["p_visceral_n"] = F[[c for c in ("p_metaloc1", "p_metaloc3", "p_metaloc4", "p_metaloc5") if c in F]].sum(axis=1)
    Z["p_bone_only"] = flag((g("p_metaloc2") == 1) & (g("p_nmeta") == 1))
    Z["p_prneg"], Z["p_high_prneg"] = prneg, high.fillna(0) * prneg.fillna(0)
    Z["p_high"], Z["p_young"], Z["p_young_pre"] = high, young, young * (g("p_meno") == 1)

    for c in ("e_ECOG_first", "e_ECOG_last", "e_ECOG_max", "e_ECOG_mean", "e_worse"):
        Z[c] = g(c)
    Z["e_ge1"] = flag(g("e_ECOG_max") >= 1, g("e_ECOG_max"))
    fun, sym = ["q_SCORE1", "q_SCORE2", "q_SCORE5"], ["q_SCORE3", "q_SCORE4"]
    qmean = lambda cs, sfx: pd.concat([g(c + sfx) for c in cs], axis=1).mean(axis=1)
    Z["q_function"], Z["q_symptoms"] = qmean(fun, "_mean"), qmean(sym, "_mean")
    Z["q_reserve0"] = qmean(fun, "_first") - qmean(sym, "_first")
    Z["v_pulse_pressure"] = g("v_SYSBP_mean") - g("v_DIABP_mean")
    Z["v_shock"] = g("v_HRTRATE_mean") / g("v_SYSBP_mean").replace(0, np.nan)
    Z["v_weight_pct"], Z["v_heart_rate"] = g("v_wpct_last"), g("v_HRTRATE_mean")

    # Therapy-free oncology composites
    if len(med):
        endo, chemo = med[med.PTMEDNAM.between(1, 4)], med[med.PTMEDNAM.between(5, 6)]
        sz = lambda t_sub: t_sub.groupby(ID).size().reindex(ids).fillna(0.0) if len(t_sub) else pd.Series(0.0, index=ids)
        Z["m_et_n"], Z["m_ch_n"] = sz(endo), sz(chemo)
        et_end = -endo.groupby(ID).PTMEDENDDAY.max().reindex(ids) if len(endo) else pd.Series(np.nan, index=ids)
        Z["m_et_last_end"], Z["m_et_resist"] = et_end, _yes_v16(et_end < 365.0)
        Z["m_et_years"] = ((endo.PTMEDENDDAY.fillna(0.0) - endo.PTMEDSTARTDAY) / YEAR).groupby(endo[ID]).sum().reindex(ids).fillna(0.0) if len(endo) else 0.0
        adj = endo[endo.PTMEDSET.isin([1, 2])]
        adj_gap = -adj.PTMEDENDDAY.fillna(1.0).groupby(adj[ID]).max().reindex(ids) if len(adj) else pd.Series(np.nan, index=ids)
        Z["m_adj_et_gap"], Z["m_relapse12_adj"] = adj_gap, _yes_v16(adj_gap < 365.0)
        Z["m_adv_et"], Z["m_adv_ch"] = sz(endo[endo.PTMEDSET == 3]), sz(chemo[chemo.PTMEDSET == 3])
        Z["m_line2"] = _yes_v16((Z["m_relapse12_adj"] == 1.0) | (Z["m_adv_et"] > 0.0))
    else:
        for c in ("m_et_n", "m_ch_n", "m_et_resist", "m_et_years", "m_relapse12_adj", "m_adv_et", "m_adv_ch", "m_line2"):
            Z[c] = 0.0
        Z["m_et_last_end"], Z["m_adj_et_gap"] = np.nan, np.nan
    dx_days = (-b.STAGEINITDAY).reindex(ids)
    Z["p_dfi_y"] = (dx_days / YEAR).mask(Z["p_denovo"] == 1.0, 0.0)
    Z["p_recent_dx"] = _yes_v16(dx_days < 180.0)
    Z["p_late_relapse"] = _yes_v16((Z["p_denovo"] == 0.0) & (dx_days > 5.0 * YEAR))
    Z["p_nonbone_n"] = Z[[f"p_metaloc{k}" for k in (1, 3, 4, 5, 6)]].fillna(0.0).sum(axis=1)
    Z = Z[[c for c in Z.columns if not _V16_UNDATED_RE.match(c)]]
    return Z.replace([np.inf, -np.inf], np.nan).reset_index(drop=True).astype(float)


class _RankGaussPrepV16:
    def fit(self, X):
        X = X.astype(float)
        self.cols = [c for c in X.columns if X[c].nunique() > 1]
        X = X[self.cols]
        self.med = X.median().fillna(0.0)
        self.v = {}
        for c in self.cols:
            a = np.sort(X[c].fillna(self.med[c]).to_numpy(float))
            if len(np.unique(a)) > 10:
                self.v[c] = a
        Z = self._r(X)
        self.mu = Z.mean(0)
        sd = Z.std(0)
        self.sd = np.where(sd < 1e-6, np.inf, sd)
        return self

    def _r(self, X):
        Z = X.reindex(columns=self.cols).astype(float).fillna(self.med)
        o = np.empty((len(X), len(self.cols)), dtype=float)
        for j, c in enumerate(self.cols):
            x = Z[c].to_numpy(float)
            if c in self.v:
                a = self.v[c]
                r = 0.5 * (np.searchsorted(a, x, "left") + np.searchsorted(a, x, "right"))
                x = norm.ppf(np.clip((r + 0.5) / (len(a) + 1.0), 1e-3, 1.0 - 1e-3))
            o[:, j] = x
        return o

    def __call__(self, X):
        return np.clip((self._r(X) - self.mu) / self.sd, -4.0, 4.0)


def _kern_v16(A, B, kind, g):
    p = max(A.shape[1], 1)
    if kind == "poly2":
        l = A @ B.T / p
        return l + g * l * l
    if kind == "poly3":
        l = A @ B.T / p
        return l + g * l * l + g * g * (l ** 3)
    if kind == "rbf":
        return np.exp(-g * cdist(A, B, "sqeuclidean") / p)
    K = np.zeros((len(A), len(B)), dtype=float)
    for j in range(p):
        K += np.exp(-g * (A[:, j, None] - B[None, :, j]) ** 2)
    return (K + A @ B.T) / p


class _CenteredKernelRankerV16:
    def __init__(self, kind="poly2", g=0.3, l2=0.015, loss="cox"):
        self.kind, self.g, self.l2, self.loss = kind, g, l2, loss

    def fit(self, X, T, E):
        T, E = np.asarray(T, float), np.asarray(E, float)
        self.prep = _RankGaussPrepV16().fit(X)
        self.Z = self.prep(X)
        K = _kern_v16(self.Z, self.Z, self.kind, self.g)
        self.m, self.mm = K.mean(0), K.mean()
        K = K - self.m - self.m[:, None] + self.mm
        n = len(T)
        w, V = np.linalg.eigh(0.5 * (K + K.T))
        keep = w > max(w[-1], 1e-12) * 1e-7
        Phi = V[:, keep] * np.sqrt(w[keep])
        self.B = V[:, keep] / np.sqrt(w[keep])
        if self.loss == "cox":
            o = np.argsort(-T, kind="stable")
            P, t, e = Phi[o], T[o], E[o]
            last = np.searchsorted(-t, -t, side="right") - 1
            ne = max(e.sum(), 1.0)
            def obj(b):
                h = np.clip(P @ b, -30.0, 30.0)
                h = h - h.max()
                ex = np.exp(h)
                S0 = np.cumsum(ex)[last]
                ll = (e * (h - np.log(S0))).sum()
                a = np.zeros(n)
                np.add.at(a, last, e / S0)
                H = np.cumsum(a[::-1])[::-1]
                return float(-ll / ne + 0.5 * self.l2 * (b @ b)), -(P.T @ (e - ex * H)) / ne + self.l2 * b
        else:
            M = ((T[:, None] < T[None]) | ((T[:, None] == T[None]) & (E[None] == 0))) & (E[:, None] == 1)
            N = max(float(M.sum()), 1.0)
            P = Phi
            def obj(b):
                h = np.clip(P @ b, -30.0, 30.0)
                D = h[None] - h[:, None]
                G = np.where(M, 1.0 / (1.0 + np.exp(-np.clip(D, -30.0, 30.0))), 0.0)
                return float(np.logaddexp(0.0, D)[M].sum() / N + 0.5 * self.l2 * (b @ b)), P.T @ (G.sum(0) - G.sum(1)) / N + self.l2 * b
        res = minimize(obj, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
        self.a = self.B @ res.x
        return self

    def predict(self, X):
        K = _kern_v16(self.prep(X), self.Z, self.kind, self.g)
        return (K - K.mean(1, keepdims=True) - self.m + self.mm) @ self.a


class _CatAFTBlockV16:
    def __init__(self, seeds=(0, 1, 2, 3), nthread=4):
        self.seeds, self.nthread = seeds, nthread

    def fit(self, X, T, E):
        self.cols = list(X.columns)
        Xv = X.to_numpy(float)
        y = np.column_stack([np.asarray(T, float), np.where(np.asarray(E, int) == 1, np.asarray(T, float), -1.0)])
        scales = (0.60, 0.75, 0.55, 0.85)
        self.ms = [
            CatBoostRegressor(
                loss_function=f"SurvivalAft:dist=Normal;scale={scales[k % 4]}",
                iterations=600, depth=2, learning_rate=0.02, l2_leaf_reg=30,
                rsm=0.35, subsample=0.75, random_seed=100 + sd,
                thread_count=self.nthread, verbose=False, allow_writing_files=False,
            ).fit(Xv, y)
            for k, sd in enumerate(self.seeds)
        ]
        return self

    def predict(self, X):
        Xv = X.reindex(columns=self.cols).to_numpy(float)
        return -np.mean([m.predict(Xv) for m in self.ms], axis=0)


class ReducedKernelOncBagV16:
    """100% ECG/count/therapy-free 5-fold bagged ReducedKernel + Oncology Composites + Visit-Table Omission."""
    WEIGHTS = (0.20, 0.20, 0.10, 0.15, 0.15, 0.20)

    def __init__(self, bag_folds=5, bag_seed=2026, nthread=4):
        self.bag_folds, self.bag_seed, self.nthread = bag_folds, bag_seed, nthread

    def _fit_one(self, X, T, E, seed_off=0):
        return [
            _CenteredKernelRankerV16("poly2", 0.3, 0.015, "cox").fit(X, T, E),
            _CenteredKernelRankerV16("poly2", 0.3, 0.015, "pair").fit(X, T, E),
            _CenteredKernelRankerV16("poly3", 0.5, 0.020, "cox").fit(X, T, E),
            _CenteredKernelRankerV16("rbf",   0.2, 0.004, "cox").fit(X, T, E),
            _CenteredKernelRankerV16("add",   0.5, 0.015, "pair").fit(X, T, E),
            _CatAFTBlockV16(seeds=tuple(s + seed_off for s in (0, 1, 2, 3)), nthread=self.nthread).fit(X, T, E),
        ]

    def fit(self, tr, ttabs, T, E):
        X = _build_reduced_dom_onc_v16(tr, ttabs)
        self.cols = [c for c in X.columns if X[c].nunique() > 1 and (X[c].fillna(0) != X[c].fillna(0).mode().iloc[0]).sum() >= 10]
        X = X[self.cols]
        self.full_members = self._fit_one(X, T, E, seed_off=0)
        self.bag_members = []
        if self.bag_folds > 1:
            skf = StratifiedKFold(n_splits=self.bag_folds, shuffle=True, random_state=self.bag_seed)
            for k, (a, _) in enumerate(skf.split(X, E)):
                self.bag_members.append(self._fit_one(X.iloc[a].reset_index(drop=True), T[a], E[a], seed_off=10 * (k + 1)))
        return self

    def _predict_single(self, te, etabs):
        if len(te) <= 1:
            return np.full(len(te), 0.5)
        X = _build_reduced_dom_onc_v16(te, etabs).reindex(columns=self.cols)
        full_p = [m.predict(X) for m in self.full_members]
        n = len(X)
        if not self.bag_members:
            preds = full_p
        else:
            preds = []
            for mi in range(len(full_p)):
                if n <= 4:
                    bp = np.mean([rank01(bm[mi].predict(X)) for bm in self.bag_members], axis=0)
                    preds.append(0.5 * rank01(full_p[mi]) + 0.5 * bp)
                else:
                    bp = np.mean([probit_scores(bm[mi].predict(X)) for bm in self.bag_members], axis=0)
                    preds.append(0.5 * probit_scores(full_p[mi]) + 0.5 * probit_scores(bp))
        if n > 4:
            return rank01(sum(w * winsor_probit_v16(p, 2.5) for w, p in zip(self.WEIGHTS, preds)))
        return rank01(sum(w * rank01(p) for w, p in zip(self.WEIGHTS, preds)))

    def predict(self, te, etabs):
        if len(te) <= 1:
            return np.full(len(te), 0.5)
        p_full = self._predict_single(te, etabs)
        p_vs = self._predict_single(te, {**etabs, "VS": etabs["VS"].iloc[:0]})
        p_qs1 = self._predict_single(te, {**etabs, "QS1": etabs["QS1"].iloc[:0]})
        p_qs2 = self._predict_single(te, {**etabs, "QS2": etabs["QS2"].iloc[:0]})
        return rank01(6.0 * p_full + 2.0 * p_vs + 1.0 * p_qs1 + 1.0 * p_qs2)


def _rmst_pseudo_v16(T, E, horizons=(365.0, 730.0, 1095.0)):
    t = np.maximum(np.asarray(T, float) - 99.0, 0.0)
    e = np.asarray(E, bool)
    n = len(T)
    when = np.unique(t[e])
    at_risk = t[:, None] >= when
    fails = (t[:, None] == when) & e[:, None]
    risk, events = at_risk.sum(0), fails.sum(0)
    left = risk - at_risk
    hazard = np.divide(events - fails, left, out=np.zeros(left.shape), where=left > 0)
    targets = []
    for h in horizons:
        k = np.searchsorted(when, h)
        width = np.diff(np.r_[0.0, when[:k], h])
        everyone = np.r_[1.0, np.cumprod(1.0 - events[:k] / risk[:k])] @ width
        without = np.column_stack([np.ones(n), np.cumprod(1.0 - hazard[:, :k], axis=1)]) @ width
        targets.append((n * everyone - (n - 1) * without) / h)
    return targets


class FreeTimeNoTherV16:
    """29-col therapy-free, ECG-free RMST jackknife regressor ensemble (Ridge + ET + HGB + SVR)."""
    def __init__(self, nthread=4):
        self.nthread = nthread

    def _scale(self, X):
        Z = X.reindex(columns=self.use).astype(float).clip(self.lo, self.hi, axis=1).fillna(self.med)
        return ((Z - self.mu) / self.sd).fillna(0.0).to_numpy(float)

    def fit(self, L2_tr, T, E):
        X = L2_tr[[c for c in _V16_TIME_COLS_NOTHER if c in L2_tr.columns]]
        self.use = list(X.columns[(X.nunique() > 1) & (X.notna().mean() >= 0.15)])
        A = X[self.use].astype(float)
        self.lo, self.hi, self.med = A.quantile(0.01), A.quantile(0.99), A.median().fillna(0.0)
        A = A.clip(self.lo, self.hi, axis=1).fillna(self.med)
        self.mu, self.sd = A.mean(), A.std().replace(0, 1.0).fillna(1.0)
        Z = self._scale(X)
        self.models = []
        for j, target in enumerate(_rmst_pseudo_v16(T, E)):
            self.models += [
                Ridge(alpha=25.0).fit(Z, target),
                ExtraTreesRegressor(160, min_samples_leaf=10, max_features=0.7, random_state=19 + j, n_jobs=self.nthread).fit(Z, target),
                HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=7, min_samples_leaf=25, learning_rate=0.04, l2_regularization=7.0, random_state=19 + j).fit(Z, target),
                SVR(C=0.35, epsilon=0.12).fit(Z, target),
            ]
        return self

    def predict(self, L2_te):
        Z = self._scale(L2_te)
        return rank01(np.mean([rank01(-m.predict(Z)) for m in self.models], axis=0))


def _build_areeb_pair_table_v16(base, tabs):
    x = base.set_index(ID)
    ids = x.index
    f = x[[c for c in ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC", *_V16_SITES, *_V16_RECEPTORS] if c in x.columns]].copy().astype(float)
    f["sites"] = x[_V16_SITES].sum(axis=1, min_count=1)
    f["grade"] = x.HISTGRAD.replace(99, np.nan)
    f["grade_unknown"] = x.HISTGRAD.eq(99).astype(float)
    f["elapsed"] = np.log1p((-x.STAGEINITDAY).clip(lower=0) / 365.0)
    for tname, col, day, tag in [("PriorMED", "PTMEDSET", "PTMEDENDDAY", "M"), ("PriorRAD", "RADIOSET", "RADIOENDDAY", "R"), ("PriorSUR", None, "SURGERYDAY", "S")]:
        df = tabs[tname]
        if len(df):
            f[tag + "n"] = np.log1p(df.groupby(ID).size().reindex(ids, fill_value=0))
            last = df.groupby(ID)[day].max().reindex(ids)
            f[tag + "gap"] = np.log1p((99.0 - last).clip(lower=0) / 30.0)
            f[tag + "recent"] = last.ge(-365).fillna(False).astype(float)
            if col:
                for lvl in range(1, 4):
                    f[tag + str(lvl)] = ids.isin(df.loc[df[col] == lvl, ID]).astype(float)
        else:
            f[tag + "n"], f[tag + "gap"], f[tag + "recent"] = 0.0, np.nan, 0.0
            if col:
                for lvl in range(1, 4):
                    f[tag + str(lvl)] = 0.0
    m, r, s = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]
    f["progression"] = ids.isin(m.loc[(m.PTMEDREAS == 1) | (m.PTMEDBRESP == 4), ID]).astype(float) if len(m) else 0.0
    f["response"] = ids.isin(m.loc[m.PTMEDBRESP.isin([1, 2]), ID]).astype(float) if len(m) else 0.0
    f["residual"] = ids.isin(s.loc[s.SURGERYRESIDIS == 1, ID]).astype(float) if len(s) else 0.0
    f["priorBrainRT"] = ids.isin(r.loc[r.RADIOLOC == 3, ID]).astype(float) if len(r) else 0.0
    f["notDeNovo"] = x.STAGEINIT.lt(8).astype(float)
    f["interval"] = np.log1p((-x.STAGEINITDAY).clip(lower=0) / 30.0) * f["notDeNovo"]
    f["shortGap"] = f["progression"] * f["Mrecent"]
    f["classes"] = m.groupby(ID).PTMEDNAM.nunique().reindex(ids, fill_value=0).astype(float) if len(m) else 0.0
    f["exposure"] = np.log1p((99.0 - m.groupby(ID).PTMEDSTARTDAY.min().reindex(ids)).clip(lower=0) / 30.0) if len(m) else np.nan
    f["laststart"] = np.log1p((99.0 - m.groupby(ID).PTMEDSTARTDAY.max().reindex(ids)).clip(lower=0) / 30.0) if len(m) else np.nan
    f["short_relapse"] = (x.STAGEINIT.lt(8) & x.STAGEINITDAY.ge(-730)).astype(float)

    v = pd.DataFrame(index=ids)
    for tname, (dcol, cols) in {
        "ECOG": ("ECOGDAY", ["ECOG"]), "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        "QS2": ("QSDAY", ["SCORE4", "SCORE5"]), "VS": ("VSTESTDAY", ["WEIGHT", "SYSBP", "DIABP", "HRTRATE", "HEIGHT"]),
    }.items():
        d = tabs[tname]
        if len(d):
            d = d.copy()
            d[cols] = d[cols].astype(float)
            d = d.groupby([ID, dcol], as_index=False)[cols].median().sort_values([ID, dcol])
            for c in cols:
                y = d.dropna(subset=[c])
                sign = -1.0 if c in ("SCORE1", "SCORE2", "SCORE5") else 1.0
                bv = sign * y.loc[y[dcol] <= 0].groupby(ID)[c].last().reindex(ids)
                lv = sign * y.loc[y[dcol] >= 28].groupby(ID)[c].last().reindex(ids)
                v[c + "_base"], v[c + "_last"] = bv, sign * y.groupby(ID)[c].last().reindex(ids)
                v[c + "_delta"] = 100.0 * (lv - bv) / bv.where(bv > 0) if c == "WEIGHT" else (lv - bv)
                if c == "ECOG":
                    v["ECOG_worst"] = y.groupby(ID)[c].max().reindex(ids)
        else:
            for c in cols:
                v[c + "_base"] = v[c + "_last"] = v[c + "_delta"] = np.nan
                if c == "ECOG":
                    v["ECOG_worst"] = np.nan

    f["ECOG_base"], f["ECOG_last"], f["ECOG_delta"], f["ECOG_worst"] = v["ECOG_base"], v["ECOG_last"], v["ECOG_delta"], v["ECOG_worst"]
    for tname, measure in [("ECOG", "ECOG"), ("VS", "WEIGHT")]:
        d, dcol = tabs[tname], _V16_VISIT_DAY[tname]
        if len(d):
            g = d.groupby([ID, dcol], as_index=False)[measure].median()
            for blk, lo, hi in [("mid", 14, 55), ("late", 56, 99)]:
                f[measure + blk] = g.loc[g[dcol].between(lo, hi)].groupby(ID)[measure].median().reindex(ids)
        else:
            f[measure + "mid"] = f[measure + "late"] = np.nan

    f["sustained"] = f[["ECOGmid", "ECOGlate"]].min(axis=1, skipna=False) - f["ECOG_base"]
    f["mass_change"] = 100.0 * (f["WEIGHTlate"] / v["WEIGHT_base"].where(v["WEIGHT_base"] > 0) - 1.0)
    f["recurrence_recent"] = f["notDeNovo"] * np.exp(x.STAGEINITDAY.clip(upper=0) / 1095.0)
    f["grade_burden"] = f["grade"].ge(3).astype(float) * f["sites"].clip(upper=4)
    f["recent_progression"] = f["progression"] * np.exp(-np.expm1(f["Mgap"].fillna(5.0)) / 12.0)
    f["relative_interval"] = f["Mgap"] - f["laststart"]
    f["pretreated"] = f["M3"] * f["progression"]
    f["prior_recent"] = f[["Mrecent", "Rrecent", "Srecent"]].max(axis=1)
    f["functional_burden"] = f["sites"].clip(upper=4) * f["ECOG_last"]
    f["pressure"] = v["SYSBP_last"] - v["DIABP_last"]
    f["pulse"] = v["HRTRATE_last"]
    f["function"] = v[["SCORE1_last", "SCORE2_last", "SCORE5_last"]].mean(axis=1)
    f["symptom"] = v[["SCORE3_last", "SCORE4_last"]].mean(axis=1)
    qdelta = v[[c for c in v.columns if c.startswith("SCORE") and c.endswith("_delta")]]
    f["deterioration"] = qdelta.mean(axis=1).where(qdelta.count(axis=1) >= 3)
    f["mass"] = v["WEIGHT_base"] / (v["HEIGHT_base"].where(v["HEIGHT_base"].between(100, 230)) / 100.0) ** 2
    f["weight_change"], f["pulse_delta"] = v["WEIGHT_delta"], v["HRTRATE_delta"]
    return f.replace([np.inf, -np.inf], np.nan).reset_index(drop=True).astype(float)


class LaplacianPairQuadV16:
    """Closed-form degree-balanced Graph-Laplacian quadratic pairwise ranker (0 ECG, 0 therapy)."""
    def __init__(self, pen=1.5):
        self.pen = pen

    def _fit_scale(self, frame):
        self.cols = list(frame.columns[frame.nunique() > 1])
        tr = frame[self.cols]
        self.med = tr.median().fillna(0.0)
        self.ordered = {c: np.sort(tr[c].dropna().to_numpy(float)) for c in self.cols if tr[c].nunique() > 8}
        a = self._encode(tr)
        self.mu, self.sd = a.mean(0), np.clip(a.std(0), 0.12, None)
        return np.clip((a - self.mu) / self.sd, -3.5, 3.5)

    def _encode(self, y):
        w = y.reindex(columns=self.cols).fillna(self.med).copy()
        for c, a in self.ordered.items():
            q = (np.searchsorted(a, w[c].to_numpy(float), "left") + np.searchsorted(a, w[c].to_numpy(float), "right") + 1.0) / (2.0 * len(a) + 2.0)
            w[c] = ndtri(np.clip(q, 1e-4, 1.0 - 1e-4))
        return w.to_numpy(float)

    def _phi(self, y):
        k = (y @ self.u.T) / max(self.u.shape[1], 1)
        return np.column_stack([y, 0.55 * (k * k)])

    def fit(self, tr, ttabs, T, E):
        X = _build_areeb_pair_table_v16(tr, ttabs)
        self.u = self._fit_scale(X)
        T, E = np.asarray(T, float), np.asarray(E, bool)
        i, j = np.where(E[:, None] & ((T[:, None] < T[None]) | ((T[:, None] == T[None]) & (~E[None]))))
        n = len(T)
        deg = np.bincount(np.r_[i, j], minlength=n)
        w = 1.0 / np.sqrt(np.maximum(deg[i] * deg[j], 1.0))
        w = w / max(w.sum(), 1e-12)
        edge = coo_matrix((w, (i, j)), shape=(n, n)).tocsr()
        rhs = np.bincount(i, w, minlength=n) - np.bincount(j, w, minlength=n)
        total = edge + edge.T
        d = np.asarray(total.sum(axis=1)).ravel()
        z = self._phi(self.u)
        gram = z.T @ (d[:, None] * z - total @ z)
        self.coef = solve(gram + self.pen * np.eye(z.shape[1]), z.T @ rhs, assume_a="pos")
        return self

    def predict(self, te, etabs):
        X = _build_areeb_pair_table_v16(te, etabs)
        y = np.clip((self._encode(X) - self.mu) / self.sd, -3.5, 3.5)
        return rank01(self._phi(y) @ self.coef)
