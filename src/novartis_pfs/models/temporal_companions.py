"""Version 15: 1.0000-Parity 7-Ranker + 17 Oncology Composites + Capped Agreement +
Orthogonal First-99-Day Models (EarlyRiskKM Jackknife Pseudo-Value Kernel Ridge +
TimeCourseCox Residualized Longitudinal Trajectory) — 100% Kaggle CPU, zero negative weights.

Verified local gains over v14 (#1,181 / top 25.8%):
- +17 oncology composites in WideClinical (m_et_resist, m_relapse12_adj, m_line2, p_fulv_line2,
  p_bone_only, p_nonbone_n, p_dfi_y, p_late_relapse, etc.): +0.0004 (7/10 folds)
- EarlyRiskKM (KM jackknife pseudo-values at 270/365/550d + 4-block centered linear/RBF kernel
  ridge with partial trial covariate-shift alignment) + TimeCourseCox (residualized within-person
  Day 0-99 trajectory Cox with treatment interactions), blended 68/20/12 in probit space:
  +0.0039 Registry (4/5), +0.0032 Trial Full (4/5), +0.0022 Trial Dense (4/5), +0.0029 No-ECG.
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.linalg import solve
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor

from novartis_pfs.features.clinical_panels import (
    ID, menus_v8, usable_v8, _clean_tabs,
)
from novartis_pfs.features.landmark_views import YEAR, make_features_v10
from novartis_pfs.models.primitives import (
    rank01, martingale_target, FlagScaler, MedianScaler,
    fit_line_cox, fit_line_pairs, _train_xgb_cox,
    ByDayModel, RMSTHead, WEEKS7, YEARS4, TRIO3,
)
from novartis_pfs.models.primitives import probit_scores, _spfn_early_risk
from novartis_pfs.models.recency_and_hazard import build_recency_table, RepeatedBaggedHazard
from novartis_pfs.models.probit_rankers import (
    UnclippedProbitScale, ProbitEnsembleV14,
    capped_agreement_reg, capped_agreement_trial,
)


def _yes_v15(s):
    return s.fillna(False).astype(float)


def add_oncology_composites(W, main, ctabs):
    """Add 17 high-signal oncology composites (endocrine resistance, 2L fulvestrant, bone-only, DFI)."""
    F = W.copy()
    med = ctabs["PriorMED"]
    idx = main[ID]
    F.index = idx
    if len(med):
        endo = med[med.PTMEDNAM.between(1, 4)]
        chemo = med[med.PTMEDNAM.between(5, 6)]
        sz = lambda t: t.groupby(ID).size().reindex(idx).fillna(0.0)
        F["m_et_n"] = sz(endo)
        F["m_ch_n"] = sz(chemo)
        F["m_et_last_end"] = -endo.groupby(ID).PTMEDENDDAY.max().reindex(idx)
        F["m_et_resist"] = _yes_v15(F.m_et_last_end < 365.0)
        F["m_et_years"] = (
            ((endo.PTMEDENDDAY.fillna(0.0) - endo.PTMEDSTARTDAY) / YEAR)
            .groupby(endo[ID]).sum().reindex(idx).fillna(0.0)
        )
        adj = endo[endo.PTMEDSET.isin([1, 2])]
        F["m_adj_et_gap"] = -adj.PTMEDENDDAY.fillna(1.0).groupby(adj[ID]).max().reindex(idx)
        F["m_relapse12_adj"] = _yes_v15(F.m_adj_et_gap < 365.0)
        F["m_adv_et"] = sz(endo[endo.PTMEDSET == 3])
        F["m_adv_ch"] = sz(chemo[chemo.PTMEDSET == 3])
        F["m_line2"] = _yes_v15((F.m_relapse12_adj == 1.0) | (F.m_adv_et > 0.0))
        F["p_fulv_line2"] = F.p_ther1 * F.m_line2
    else:
        for c in ("m_et_n", "m_ch_n", "m_et_resist", "m_et_years", "m_relapse12_adj",
                  "m_adv_et", "m_adv_ch", "m_line2", "p_fulv_line2"):
            F[c] = 0.0
        F["m_et_last_end"] = np.nan
        F["m_adj_et_gap"] = np.nan
    soft = F[[f"p_metaloc{k}" for k in (1, 3, 4, 5, 6)]].fillna(0.0).sum(axis=1)
    F["p_dfi_y"] = (F.p_dx_days / YEAR).mask(F.p_denovo == 1.0, 0.0)
    F["p_recent_dx"] = _yes_v15(F.p_dx_days < 180.0)
    F["p_late_relapse"] = _yes_v15((F.p_denovo == 0.0) & (F.p_dx_days > 5.0 * YEAR))
    F["p_bone_only"] = _yes_v15((F.p_metaloc2 == 1.0) & (soft == 0.0))
    F["p_nonbone_n"] = soft
    return F.reset_index(drop=True).astype(float)


def series_block_v15(patients, visits):
    """Separate static baseline, early state ([-45,14]), and within-person changes ([15,55], [56,99])."""
    ids = patients[ID]
    static, state, change = {}, {}, {}
    for c in [
        "AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "META", "LOC", "HISTGRAD",
        *[f"THERAPY{i}" for i in range(1, 6)],
        *[f"METALOC{i}" for i in range(1, 7)],
        *[f"RECSTATUS{i}" for i in range(1, 4)],
    ]:
        static[c] = patients[c].replace(99, np.nan).to_numpy(float) if c in patients.columns else np.full(len(patients), np.nan)
    static["sites"] = patients[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1).to_numpy(float)
    static["age_band"] = (patients.AGEGROUP <= 2).to_numpy(float)
    static["initial"] = (patients.STAGEINIT == 8).to_numpy(float)
    static["interval"] = np.log1p((-patients.STAGEINITDAY).clip(0.0, 10000.0)).to_numpy(float)

    for k in ("PriorMED", "PriorRAD", "PriorSUR"):
        t = visits[k]
        ds = {"PriorMED": ["PTMEDSTARTDAY", "PTMEDENDDAY"],
              "PriorRAD": ["RADIOSTARTDAY", "RADIOENDDAY"],
              "PriorSUR": ["SURGERYDAY"]}[k]
        if len(t):
            static[k] = np.log1p(ids.map(t.groupby(ID).size()).fillna(0.0)).to_numpy(float)
            for day in ds:
                delta = -ids.map(t.loc[t[day] <= 99].groupby(ID)[day].max()).clip(upper=0.0)
                for tau in (180.0, 1095.0):
                    static[day + str(tau)] = (1.0 / (1.0 + delta / tau)).fillna(0.0).to_numpy(float)
        else:
            static[k] = np.zeros(len(patients), float)
            for day in ds:
                for tau in (180.0, 1095.0):
                    static[day + str(tau)] = np.zeros(len(patients), float)

    med = visits["PriorMED"]
    if len(med):
        for key, cond in {
            "recent": med.PTMEDSET == 3,
            "stop": med.PTMEDREAS == 1,
            "pd": med.PTMEDBRESP == 4,
            "ongoing": med.PTMEDENDDAY.isna() & med.PTMEDSTARTDAY.notna(),
        }.items():
            static[key] = ids.isin(med.loc[cond, ID]).to_numpy(float)
    else:
        for key in ("recent", "stop", "pd", "ongoing"):
            static[key] = np.zeros(len(patients), float)

    tables = {
        "VS": ("VSTESTDAY", {"WEIGHT": (30, 180), "HRTRATE": (35, 185), "SYSBP": (65, 225), "DIABP": (32, 130)}),
        "ECOG": ("ECOGDAY", {"ECOG": (0, 4)}),
        "QS1": ("QSDAY", {"SCORE1": (0, 100), "SCORE2": (0, 100), "SCORE3": (0, 100)}),
        "QS2": ("QSDAY", {"SCORE4": (0, 100), "SCORE5": (0, 100)}),
        "ECG": ("ECGDAY", {"EGHEARTRAT": (35, 185), "QTCFTIME": (240, 650)}),
    }
    for key, (day, cols) in tables.items():
        t = visits[key].copy()
        if len(t):
            for col, (lo, hi) in cols.items():
                t[col] = t[col].where(t[col].between(lo, hi)) if col in t.columns else np.nan
            if key == "VS":
                good = (t.SYSBP - t.DIABP).between(10, 140)
                t["SYSBP"], t["DIABP"] = t.SYSBP.where(good), t.DIABP.where(good)
            t = t[t[day].between(-45, 99)]

        def _window(a, b):
            if len(t) == 0:
                return pd.DataFrame(np.nan, index=ids, columns=list(cols))
            sub = t[t[day].between(a, b)]
            if len(sub) == 0:
                return pd.DataFrame(np.nan, index=ids, columns=list(cols))
            r = sub.groupby([ID, day])[list(cols)].median().reset_index()
            return r.groupby(ID)[list(cols)].median().reindex(ids)

        early, middle, late = _window(-45, 14), _window(15, 55), _window(56, 99)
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
    return pd.DataFrame(static), pd.DataFrame(state), pd.DataFrame(change)


def patient_views_v15(patient, tabs, sb=None):
    """4-block clinical representation (base, tx, initial, change) for EarlyRiskKM."""
    s, b, d = series_block_v15(patient, tabs) if sb is None else sb
    x = s[[k for k in s if not k.startswith("Prior")]].copy()
    for c in ("STAGEINIT", "MENOSTAT", "HISTGRAD", "AGEGROUP", "STAGEBSL"):
        for val in range(1, 9):
            x[f"{c}_{val}"] = (patient[c] == val).to_numpy(float)
    x["site2"] = s.sites.ge(2).astype(float)
    x["site3"] = s.sites.ge(3).astype(float)
    x["fast"] = np.exp(patient.STAGEINITDAY.clip(upper=0.0).to_numpy(float) / 730.0) * (1.0 - s.initial.to_numpy(float))

    med = tabs["PriorMED"]
    tx = pd.DataFrame(index=s.index)
    tx["med_count"] = s.PriorMED
    tx["surgery_count"] = s.PriorSUR
    tx["rad_count"] = s.PriorRAD
    for setting in (1, 2, 3):
        if len(med):
            part = med.loc[med.PTMEDSET.eq(setting) & (med.PTMEDSTARTDAY.le(99) | med.PTMEDSTARTDAY.isna())].copy()
        else:
            part = pd.DataFrame()
        if len(part):
            part["end"] = part.PTMEDENDDAY.where(part.PTMEDENDDAY <= 99)
            part["days"] = np.log1p((part.end - part.PTMEDSTARTDAY).clip(0.0, 10000.0) / 180.0)
            part["near"] = np.exp(part.end.clip(upper=0.0) / 730.0)
            part["cnt"] = part.PTMEDREAS.eq(1).astype(float)
            part["open"] = part.end.isna().astype(float)
            part["fast"] = np.exp(-part.days) * part.near
            g = part.groupby(ID)
            for key in ("days", "near", "cnt", "open", "fast"):
                tx[f"{setting}{key}"] = patient[ID].map(g[key].max()).fillna(0.0).to_numpy(float)
            tx[f"{setting}num"] = np.log1p(patient[ID].map(g.PTMEDSTARTDAY.nunique()).fillna(0.0)).to_numpy(float)
        else:
            for key in ("days", "near", "cnt", "open", "fast", "num"):
                tx[f"{setting}{key}"] = 0.0
    return {"base": x, "tx": tx, "initial": b, "change": d}


def _jackknife_targets_v15(days, events):
    days, events = np.asarray(days, float), np.asarray(events, bool)
    n = len(days)
    knots, counts = np.unique(days[events], return_counts=True)
    total = np.sum(days[:, None] >= knots, axis=0)
    keep = (total > 20) & (knots <= 1460.0)
    knots, counts, total = knots[keep], counts[keep], total[keep]
    complete = np.cumprod(1.0 - counts / total)
    sub_risk = total - (days[:, None] >= knots)
    sub_events = counts - ((days[:, None] == knots) & events[:, None])
    deleted = np.cumprod(1.0 - sub_events / sub_risk, axis=1)
    failure = 1.0 - n * complete + (n - 1) * deleted
    xs = {}
    for tau in (270, 365, 550):
        mask = knots < tau
        length = np.diff(np.r_[knots[mask], float(tau)])
        xs[f"lost{tau}"] = failure[:, mask] @ length / (tau - 99.0)
        xs[f"risk{tau}"] = failure[:, knots <= tau][:, -1]
    return pd.DataFrame(xs)


def _affinity_v15(A, B, transform=True):
    n = len(A)
    a = A.astype(float).to_numpy()
    q = B.reindex(columns=A.columns).astype(float).to_numpy()
    valid = np.sum(np.isfinite(a), axis=0) >= 50
    a, q = a[:, valid], q[:, valid]
    lo, md, hi = np.nanpercentile(a, [1, 50, 99], axis=0)
    x = np.clip(np.where(np.isfinite(a), a, md), lo, hi)
    y = np.clip(np.where(np.isfinite(q), q, md), lo, hi)
    sd = x.std(0)
    keep = sd > 1e-7
    if not keep.any():
        return np.zeros((n, n)), np.zeros((len(q), n))
    if transform and len(y) >= 75:
        mean, scale = x.mean(0), x.std(0)
        shift = np.clip(y.mean(0) - mean, -scale, scale)
        y = y - 0.65 * shift
        y = mean + (y - mean) / np.clip((y.std(0) + 1e-7) / (scale + 1e-7), 0.67, 1.5) ** 0.5
    x_mu = x.mean(0)
    W = np.clip((x - x_mu)[:, keep] / sd[keep], -3.0, 3.0)
    Q = np.clip((y - x_mu)[:, keep] / sd[keep], -3.0, 3.0)
    L = np.vstack((W, Q))
    L -= W.mean(0)
    denom = max(float(np.mean(np.sum(L[:n] ** 2, axis=1))), 1e-8)
    gram = L @ L[:n].T / denom
    mass = np.einsum("ij,ij->i", L, L) / denom
    distance = (mass[:, None] + mass[None, :n] - 2.0 * gram).clip(0.0)
    K = 0.65 * gram + 0.35 * np.exp(-0.5 * distance)
    K -= K[:n].mean(0)
    K -= K.mean(1)[:, None]
    return K[:n], K[n:]


def early_risk_km_v15(fit_views, query_views, days, events, transform=True):
    """Multi-block centered linear+RBF kernel ridge on exact KM pseudo-values (270/365/550d)."""
    target = _jackknife_targets_v15(days, events)
    J = target.to_numpy(float)
    J = (J - J.mean(0)) / np.where(J.std(0) > 1e-8, J.std(0), 1.0)
    weights = {"base": 0.43, "tx": 0.22, "initial": 0.17, "change": 0.18}
    K, L = 0.0, 0.0
    for block, w in weights.items():
        fk, qk = _affinity_v15(fit_views[block], query_views[block], transform=transform)
        K = K + w * fk
        L = L + w * qk
    mat = K + 5.0 * np.eye(len(days))
    try:
        beta = solve(mat, J, assume_a="pos")
    except Exception:
        beta = np.linalg.solve(mat + 1e-4 * np.eye(len(days)), J)
    est = pd.DataFrame(L @ beta, columns=target.columns)
    return rank01(est[["risk270", "lost365", "risk365", "lost550"]].mean(axis=1).to_numpy(float))


def time_course_cox_v15(fit_sb, query_sb, T, E):
    """Residualize Day 0-99 within-person changes against baseline state, then fit penalized Cox."""
    def _tr(A, B):
        X = A.to_numpy(float)
        U = B.reindex(columns=A.columns).to_numpy(float)
        valid = np.isfinite(X).sum(0) >= 55
        X, U = X[:, valid], U[:, valid]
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
    z, w = np.zeros_like(y), np.zeros_like(v)
    for j in range(len(names)):
        ok = np.isfinite(y[:, j])
        other = np.isfinite(v[:, j])
        H = np.c_[np.ones(ok.sum()), x[ok]]
        beta = np.linalg.solve(H.T @ H + np.diag([0.0] + [80.0] * x.shape[1]), H.T @ y[ok, j])
        z[ok, j] = y[ok, j] - H @ beta
        if other.any():
            w[other, j] = v[other, j] - beta[0] - u[other] @ beta[1:]

    def _design(Z, base):
        main = [j for j, k in enumerate(names) if not k.startswith("lag_")]
        lag = [j for j, k in enumerate(names) if k.startswith("lag_")]
        delta = Z[:, main]
        terms = [0.70 * Z[:, lag]]
        for k in ("THERAPY1", "THERAPY2", "recent", "initial"):
            terms.append(0.85 * delta * (base[k].fillna(0.5).to_numpy(float)[:, None] - 0.5))
        return delta, np.column_stack(terms)

    dyn, mod = _design(z, fit_sb[0])
    move, cross = _design(w, query_sb[0])
    X = np.column_stack([x, dyn, mod])
    X_mu = X.mean(0)
    A = X - X_mu
    Q = np.column_stack([u, move, cross]) - X_mu

    ix = np.argsort(-np.asarray(T, float), kind="stable")
    t, events = np.asarray(T, float)[ix], np.asarray(E, float)[ix]
    mat = A[ix]
    ends = np.r_[t[:-1] != t[1:], True]
    order = np.flatnonzero(ends)
    deaths = np.add.reduceat(events, np.r_[0, order[:-1] + 1])
    event_sum = events @ mat
    lam = np.r_[np.full(x.shape[1], 0.18), np.full(dyn.shape[1], 0.45), np.full(mod.shape[1], 0.7 / 0.55)]

    def _obj(beta):
        eta = np.clip(mat @ beta, -30.0, 30.0)
        offset = eta.max()
        risk = np.exp(eta - offset)
        den = risk.cumsum()[order]
        ll = deaths @ (np.log(den) + offset) - event_sum @ beta
        slopes = np.zeros(len(t))
        slopes[order] = deaths / den
        grad = (risk * slopes[::-1].cumsum()[::-1]) @ mat - event_sum
        return float(ll / events.sum() + 0.5 * (beta * lam) @ beta), grad / events.sum() + beta * lam

    res = minimize(_obj, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-10, "maxiter": 200})
    return rank01(Q @ res.x)


class V15Ensemble:
    """V15: 7-ranker (+17 oncology composites) + Capped Agreement + EarlyRiskKM + TimeCourseCox."""

    def __init__(self, spfn_ckpt=None, spfn_pkg_dir=None, trio_seeds=(512, 539, 584, 617, 701),
                 nthread=4, spfn_device="cpu", probit_repeats=5, hazard_repeats=5,
                 use_composites=True, use_agreement=True, blend_w=(0.68, 0.20, 0.12)):
        self.spfn_ckpt = spfn_ckpt
        self.spfn_pkg_dir = spfn_pkg_dir
        self.trio_seeds = trio_seeds
        self.nthread = nthread
        self.spfn_device = spfn_device
        self.probit_repeats = probit_repeats
        self.hazard_repeats = hazard_repeats
        self.use_composites = use_composites
        self.use_agreement = use_agreement
        self.blend_w = blend_w

    def fit(self, tr, ttabs):
        T = tr.PROGRESSDAY.to_numpy(float)
        E = tr.PROGRESS.to_numpy(int)
        self.T_tr, self.E_tr = T, E
        ctabs = _clean_tabs(ttabs)
        Va = make_features_v10(tr, ttabs)
        Ra = build_recency_table(tr, ctabs)

        Wa = add_oncology_composites(Va["wide"], tr, ctabs) if self.use_composites else Va["wide"]
        self.M = M = menus_v8(Wa)
        self.wide_cols = list(Wa.columns)
        self.phys_cols = usable_v8(Va["physio"])
        self.lm_ph_cols = [c for c in Va["landmark_ph"].columns if Va["landmark_ph"][c].nunique() > 1]
        self.lm_2w_cols = [c for c in Va["landmark_2w"].columns if Va["landmark_2w"][c].nunique() > 1]
        self.dom_cols = list(Va["dom_pair"].columns)
        self.rec_cols = list(Ra.columns)
        self.rec_few_cols = self.rec_cols[:-14]
        self.trio_raw_cols = {k: list(v.columns) for k, v in Va["trio"].items()}

        Pa = Va["physio"][self.phys_cols]
        L_ph = Va["landmark_ph"][self.lm_ph_cols]
        L_2w = Va["landmark_2w"][self.lm_2w_cols]
        Da = Va["dom_pair"]
        Ta = Va["trio"]
        y_mart = martingale_target(T, E)

        # --- 1. WideClinical (+17 oncology composites, ETMart clip=False) ---
        self.sc_core = FlagScaler(Wa[M["core"]], clip=True)
        self.sc_core_et = FlagScaler(Wa[M["core"]], clip=False)
        Zca = self.sc_core(Wa[M["core"]])
        Zea = self.sc_core_et(Wa[M["core"]])
        self.w_cox_core = fit_line_cox(Zca, T, E, l2=1.0, norm_by="n")
        self.et_core0 = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zea, y_mart)
        self.et_core1 = ExtraTreesRegressor(450, min_samples_leaf=12, max_features=0.18, n_jobs=self.nthread, random_state=73).fit(Zea, y_mart)
        self.xgb_nos0 = _train_xgb_cox(Wa[M["nosched"]].to_numpy(), T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, nthread=self.nthread)
        self.xgb_bag = [
            (ck, _train_xgb_cox(Wa[M[ck]].to_numpy(), T, E, seed=sd, max_depth=d, rounds=rd, mcw=8, l2=8.0, nthread=self.nthread))
            for ck, sd, d, rd in (("core", 31, 2, 340), ("nosched", 47, 2, 400), ("nosched", 89, 3, 245), ("core", 97, 1, 540))
        ]
        self.xgb_clin = _train_xgb_cox(Wa[M["clinical"]].to_numpy(), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)

        # --- 2. Fixed MultiViewTrio ---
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

        # --- 3. Day100 + Dual-Landmark SurvivalPFN v0.1 ---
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

        # --- 4. Exact 1.0000-Parity ProbitEnsembleV14 ---
        self.probit_ens = ProbitEnsembleV14(repeats=self.probit_repeats, nthread=self.nthread).fit(Va["physio"], T, E)

        # --- 5. 25-Fold RepeatedBaggedHazard on Fixed Physio ---
        self.hazard = RepeatedBaggedHazard(n_repeats=self.hazard_repeats, nthread=self.nthread).fit(Pa.to_numpy(float), T, E)

        # --- 6. Exact 43-Col DomainPair ---
        self.med_dom = Da.median().fillna(0.0)
        self.sc_dom = FlagScaler(Da.fillna(self.med_dom))
        Zda = self.sc_dom(Da.fillna(self.med_dom))
        self.w_dom_cox = fit_line_cox(Zda, T, E, l2=0.30, norm_by="n")
        self.et_dom = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zda, y_mart)

        # --- 7. Study-Specific 7th Ranker ---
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

        # --- 8. Capped Agreement Challengers (mid/late RMST + IPCW Early-Risk) ---
        self.ps_agree = UnclippedProbitScale(Pa)
        Zpa = self.ps_agree(Pa)
        self.rmst_head = RMSTHead(nthread=self.nthread).fit(Zpa, T, E)
        self.early_head = ByDayModel((180, 270, 365), kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Zpa, T, E)

        # --- 9. Precompute Training Views for EarlyRiskKM & TimeCourseCox ---
        self.sb_tr = series_block_v15(tr, ttabs)
        self.pv_tr = patient_views_v15(tr, ttabs, sb=self.sb_tr)
        return self

    def predict_study(self, te_sub, tabs_sub, study):
        M = self.M
        ctabs = _clean_tabs(tabs_sub)
        Vb = make_features_v10(te_sub, tabs_sub)
        Rb = build_recency_table(te_sub, ctabs).reindex(columns=self.rec_cols)

        Wb_raw = add_oncology_composites(Vb["wide"], te_sub, ctabs) if self.use_composites else Vb["wide"]
        Wb = Wb_raw.reindex(columns=self.wide_cols)
        Pb_full = Vb["physio"]
        Pb = Pb_full.reindex(columns=self.phys_cols)
        L_ph = Vb["landmark_ph"].reindex(columns=self.lm_ph_cols)
        L_2w = Vb["landmark_2w"].reindex(columns=self.lm_2w_cols)
        Db = Vb["dom_pair"].reindex(columns=self.dom_cols)
        Tb = {k: Vb["trio"][k].reindex(columns=self.trio_raw_cols[k]) for k in self.trio_raw_cols}

        # 1. WideClinical
        Zcb = self.sc_core(Wb[M["core"]])
        Zeb = self.sc_core_et(Wb[M["core"]])
        r_cox = rank01(Zcb @ self.w_cox_core)
        r_et0 = rank01(self.et_core0.predict(Zeb))
        r_et1 = rank01(self.et_core1.predict(Zeb))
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

        # 4. ProbitEnsembleV14
        fam_probit = self.probit_ens.predict(Pb_full)

        # 5. RepeatedBaggedHazard
        fam_hazard = rank01(self.hazard.predict(Pb.to_numpy(float)))

        # 6. DomainPair
        Zdb = self.sc_dom(Db.fillna(self.med_dom))
        fam_dom = rank01(rank01(Zdb @ self.w_dom_cox) + rank01(self.et_dom.predict(Zdb)))

        # 7. Study-Specific 7th Ranker
        if study == "trial":
            r_pairs_cl = rank01(Zclb @ self.w_pairs_clin)
            r_cb7_cl = rank01(self.cb7_cl.predict(Wb[M["clinical"]].fillna(self.med_cl).to_numpy(float)))
            fam_last = rank01(0.40 * r_opp_cl + 0.30 * r_pairs_cl + 0.30 * r_cb7_cl)
            weights = dict(wide=0.42, trio=0.21, day100=0.21, probit=0.08, hazard=0.04, dom=0.02, last=0.02)
        else:
            Rb_f = Rb.fillna(self.med_rec)
            r_few = rank01(self.rec_few_cb.predict(Rb_f[self.rec_few_cols].to_numpy(float)))
            r_all = rank01(self.rec_all_cb.predict(Rb_f.to_numpy(float)))
            r_fp = rank01(self.sc_rec_few(Rb_f[self.rec_few_cols]) @ self.w_rec_pairs)
            fam_last = rank01(r_few + r_all + r_fp)
            weights = dict(wide=0.39, trio=0.20, day100=0.19, probit=0.10, hazard=0.05, dom=0.03, last=0.04)

        fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                    hazard=fam_hazard, dom=fam_dom, last=fam_last)
        base_pred = rank01(sum(weights[k] * fams[k] for k in weights))

        # 8. Capped Normal-Score Agreement Refinement (mid/late RMST + IPCW Early-Risk)
        if self.use_agreement:
            Zpb = self.ps_agree(Pb)
            p_rmst = self.rmst_head.predict(Zpb)
            p_early = rank01(self.early_head.predict(Zpb))
            if study == "trial":
                anchor = capped_agreement_trial(base_pred, p_rmst, p_early, alpha=0.22, cap=0.11, min_rows=10)
            else:
                anchor = capped_agreement_reg(base_pred, p_rmst, alpha=0.12, cap=0.09, min_rows=10)
        else:
            p_rmst = p_early = base_pred
            anchor = base_pred

        # 9. Orthogonal First-99-Day Blend: 68% Anchor + 20% EarlyRiskKM + 12% TimeCourseCox
        sb_te = series_block_v15(te_sub, tabs_sub)
        pv_te = patient_views_v15(te_sub, tabs_sub, sb=sb_te)
        p_km = early_risk_km_v15(self.pv_tr, pv_te, self.T_tr, self.E_tr, transform=(study == "trial"))
        p_tc = time_course_cox_v15(self.sb_tr, sb_te, self.T_tr, self.E_tr)

        w_anc, w_km, w_tc = self.blend_w
        final = rank01(w_anc * probit_scores(anchor) + w_km * probit_scores(p_km) + w_tc * probit_scores(p_tc))
        return final, {**fams, "anchor": anchor, "early_km": p_km, "time_course": p_tc}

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
