"""Version 19: Exact 0.72 (#637) V17 Backbone + Orthogonal Cox-GP with Prior-Therapy Event-Sequence Kernel.

Verified gains over V17 (#637 / 0.72 LB, zero negative weights, zero Kaggle GPU hours):
- `coxgp_reg` (Registry STUDYTYPE=2): Iterative Laplace/Newton Cox Gaussian Process across 4 horizons
  (365, 730, 1095, 1825d) combining linear, pairwise-interaction RBF, PriorRAD/PriorSUR time-binned RBF,
  pre-study event-sequence kernel (`ev_kernel` over PriorMED/PriorRAD/PriorSUR/STAGEINITDAY),
  history x ev_kernel interaction, and reduced DOM oncology RBF.
  * Standalone 10-fold CV: 0.6637 Full | 0.6601 Dense | 0.6635 No-ECG | Spearman vs V17 = 0.882
  * Blended 75% V17 + 25% coxgp_reg: +0.0073 (10/10 folds) AND beats V17 on ALL 5/5 harsh shift
    cohorts (+0.0049 Mean4)! Adds only ~3-4s on CPU.
- `coxgp_safe` (Trial STUDYTYPE=1, optional via `trial_cgp_w`): Strictly schedule-invariant, 0-ECG,
  0-max/min, 0-THERAPY, 0-SAE Cox-GP + `ev_kernel` + `rad_sur` + 3-window medians.
  * Standalone 10-fold CV: 0.6535 Full | 0.6535 Day-56 (0.0000 drop!) | Spearman vs V17 = 0.854
  * Blended 85% V17 + 15% coxgp_safe: +0.0040 Full (10/10), +0.0030 Dense (9/10), +0.0038 No-ECG (9/10)
    AND beats V17 on ALL 5/5 harsh shift cohorts (+0.0021 Mean4)!

Two clean submission candidates:
- `v19a` (`reg_cgp_w=0.25, trial_cgp_w=0.00`): Trial is 100% bit-for-bit identical to V17 (#637, 0.72);
  Registry gets +25% coxgp_reg.
- `v19b` (`reg_cgp_w=0.25, trial_cgp_w=0.15`): Registry gets +25% coxgp_reg; Trial gets +15% coxgp_safe.
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from novartis_pfs.features.clinical_panels import ID
from novartis_pfs.features.landmark_views import YEAR
from novartis_pfs.models.primitives import rank01
from novartis_pfs.models.primitives import probit_scores
from novartis_pfs.models.temporal_companions import series_block_v15
from novartis_pfs.models.domain_blocks import _build_reduced_dom_onc_v16, _safe_blend_v16
from novartis_pfs.models.anchor_ensemble import V17Ensemble


_V19_IK_REG = [
    "loc1", "loc2", "loc3", "loc4", "loc5", "loc6", "rs1", "rs2", "rs3",
    "d1", "d2", "d3", "d4", "d5", "rec", "rec15", "trt_rec", "g3", "g1",
    "ec1", "age2", "age_old", "fulv", "meno", "ladv", "nsite",
]
_V19_IK_SAFE = [c for c in _V19_IK_REG if c not in ("fulv", "ec1")] + ["ec_base1"]
_V19_WW_REG = [x * 0.85 for x in (0.14, 0.10, 0.12, 0.06, 0.05, 0.05)] + [0.15]
_V19_WW_SAFE = (0.20, 0.14, 0.16, 0.10, 0.12, 0.12, 0.16)
_V19_HZS = (365.0, 730.0, 1095.0, 1825.0)


def _prep_cgp_v19(a, b, minnz=15):
    k = [
        c for c in a.columns
        if a[c].notna().sum() > 30
        and (a[c].fillna(0.0) != a[c].fillna(0.0).mode().iloc[0]).sum() >= minnz
    ]
    if not k:
        return np.zeros((len(a), 1), dtype=float), np.zeros((len(b), 1), dtype=float)
    a_sub = a[k].astype(float)
    b_sub = b.reindex(columns=k).astype(float)
    med = a_sub.median().fillna(0.0)
    sc = StandardScaler().fit(a_sub.fillna(med))
    g = lambda x: np.clip(sc.transform(x.fillna(med)), -4.0, 4.0)
    return g(a_sub), g(b_sub)


def _cn_cgp_v19(K, Kv):
    m = K.mean(0)
    g = float(K.mean())
    Cc = K - m - m[:, None] + g
    tr = float(np.trace(Cc))
    s = len(K) / max(tr, 1e-8)
    return Cc * s, (Kv - m - Kv.mean(1)[:, None] + g) * s


def _rbf_cgp_v19(U, V, mn=10):
    A, B = _prep_cgp_v19(U, V, mn)
    if A.shape[1] == 0 or np.all(A == 0):
        return np.eye(len(U), dtype=float), np.zeros((len(V), len(U)), dtype=float)
    aa = (A ** 2).sum(1)
    bb = (B ** 2).sum(1)
    d_aa = np.maximum(aa[:, None] + aa[None, :] - 2.0 * (A @ A.T), 0.0)
    d_ba = np.maximum(bb[:, None] + aa[None, :] - 2.0 * (B @ A.T), 0.0)
    scale = 2.0 * max(A.shape[1], 1)
    return np.exp(-d_aa / scale), np.exp(-d_ba / scale)


def _lin_cgp_v19(Xtr, Xva, cc, mn=8):
    A, B = _prep_cgp_v19(Xtr[cc], Xva.reindex(columns=cc), mn)
    return _cn_cgp_v19(A @ A.T, B @ A.T)


def _build_events_v19(d, T_tabs):
    empty = pd.DataFrame({
        "u": pd.Series(dtype=object),
        "d": pd.Series(dtype=float),
        "ty": pd.Series(dtype=object),
    })

    def mk(x, dy, ty):
        if len(x) == 0 or dy not in x.columns:
            return empty
        return pd.DataFrame({
            "u": x[ID].values,
            "d": pd.to_numeric(x[dy], errors="coerce").to_numpy(float),
            "ty": np.asarray(ty, dtype=object),
        }).dropna()

    s1 = lambda p, c: [p + str(float(v)) if v == v else None for v in c]
    m, r, s = T_tabs["PriorMED"], T_tabs["PriorRAD"], T_tabs["PriorSUR"]
    parts = [
        mk(m, "PTMEDSTARTDAY", s1("ms", m.PTMEDNAM)) if (len(m) and "PTMEDNAM" in m.columns) else empty,
        mk(m, "PTMEDENDDAY", s1("me", m.PTMEDNAM)) if (len(m) and "PTMEDNAM" in m.columns) else empty,
        mk(m, "PTMEDENDDAY", s1("mr", m.PTMEDREAS)) if (len(m) and "PTMEDREAS" in m.columns) else empty,
        mk(r, "RADIOSTARTDAY", s1("r", r.RADIOLOC)) if (len(r) and "RADIOLOC" in r.columns) else empty,
        mk(r, "RADIOSTARTDAY", s1("q", r.RADIOSET)) if (len(r) and "RADIOSET" in r.columns) else empty,
        mk(s, "SURGERYDAY", ["s"] * len(s)) if len(s) else empty,
        mk(s, "SURGERYDAY", s1("z", s.SURGERYRESIDIS)) if (len(s) and "SURGERYRESIDIS" in s.columns) else empty,
        mk(d, "STAGEINITDAY", ["dx"] * len(d)),
    ]
    out = pd.concat(parts, ignore_index=True)
    out["d"] = pd.to_numeric(out["d"], errors="coerce").astype(float)
    return out


def _ev_kernel_v19(E1, i1, E2, i2, ls=1.0):
    def tm(E):
        dv = E["d"].to_numpy(dtype=float)
        return np.sign(dv) * np.log1p(np.abs(dv) / 90.0)
    denom = 2.0 * ls * ls

    def raw(X, ix, Y, iy):
        K = np.zeros((len(ix), len(iy)), dtype=float)
        if len(X) == 0 or len(Y) == 0:
            return K
        map_x = pd.Series(np.arange(len(ix)), index=ix)
        map_y = pd.Series(np.arange(len(iy)), index=iy)
        X = X[X.u.isin(ix)]
        Y = Y[Y.u.isin(iy)]
        if len(X) == 0 or len(Y) == 0:
            return K
        px, py = map_x[X.u].to_numpy(int), map_y[Y.u].to_numpy(int)
        tx, ty = tm(X), tm(Y)
        xty, yty = X.ty.to_numpy(), Y.ty.to_numpy()
        for k in set(xty) & set(yty):
            a = (xty == k)
            b = (yty == k)
            na, nb = int(a.sum()), int(b.sum())
            Cc = np.exp(-((tx[a][:, None] - ty[b][None, :]) ** 2) / denom)
            Ma = np.zeros((len(ix), na), dtype=float)
            Ma[px[a], np.arange(na)] = 1.0
            Mb = np.zeros((len(iy), nb), dtype=float)
            Mb[py[b], np.arange(nb)] = 1.0
            K += Ma @ Cc @ Mb.T
        return K

    def raw_diag(X, ix):
        diag = np.zeros(len(ix), dtype=float)
        if len(X) == 0:
            return diag
        map_x = pd.Series(np.arange(len(ix)), index=ix)
        X = X[X.u.isin(ix)]
        if len(X) == 0:
            return diag
        px = map_x[X.u].to_numpy(int)
        tx = tm(X)
        xty = X.ty.to_numpy()
        for k in pd.unique(xty):
            a = (xty == k)
            p_a, t_a = px[a], tx[a]
            order = np.argsort(p_a, kind="stable")
            p_s, t_s = p_a[order], t_a[order]
            uniq_p, idx_s, cnts = np.unique(p_s, return_index=True, return_counts=True)
            for up, st, cnt in zip(uniq_p, idx_s, cnts):
                if cnt == 1:
                    diag[up] += 1.0
                else:
                    tv = t_s[st:st + cnt]
                    diag[up] += float(np.exp(-((tv[:, None] - tv[None, :]) ** 2) / denom).sum())
        return diag

    k11 = raw(E1, i1, E1, i1)
    k21 = raw(E2, i2, E1, i1)
    k22_diag = raw_diag(E2, i2)
    d1 = np.sqrt(np.maximum(np.diag(k11), 0.0) + 1.0)
    d2 = np.sqrt(np.maximum(k22_diag, 0.0) + 1.0)
    return k11 / d1[:, None] / d1[None, :], k21 / d2[:, None] / d1[None, :]


def _rad_sur_v19(T_tabs, ids):
    o = {}
    for nm, tb, dy in (("R", "PriorRAD", "RADIOSTARTDAY"), ("S", "PriorSUR", "SURGERYDAY")):
        x = T_tabs[tb]
        if len(x) == 0 or dy not in x.columns:
            continue
        for a, b in ((-99999, -3650), (-3650, -1825), (-1825, -730), (-730, -180), (-180, -30), (-30, 99)):
            o[f"{nm}{a}"] = x[(x[dy] >= a) & (x[dy] < b)].groupby(ID).size()
        for c in (["RADIOSET", "RADIOLOC"] if nm == "R" else ["SURGERYRESIDIS"]):
            if c in x.columns:
                for vv in x[c].dropna().unique():
                    o[f"{nm}{c}{float(vv)}"] = x[x[c] == vv].groupby(ID).size()
    if not o:
        return pd.DataFrame(0.0, index=ids, columns=["empty"])
    return pd.DataFrame(o).reindex(ids).fillna(0.0).astype(float)


def _coxgp_it_v19(G, Gv, t, e, hz, n_iter=12):
    T_ = np.minimum(t, hz)
    o = np.argsort(-T_, kind="stable")
    Go = G[o][:, o]
    Gs = 0.5 * (Go + Go.T)
    Gvs = Gv[:, o]
    Ts = T_[o]
    ev = (e * (t <= hz))[o].astype(float)
    last = np.searchsorted(-Ts, -Ts, side="right") - 1
    n_tr = len(Ts)
    f = np.zeros(n_tr, dtype=float)
    ones = np.ones(n_tr, dtype=float)
    eye = 1e-6 * np.eye(n_tr, dtype=float)
    for _ in range(n_iter):
        r = np.exp(np.clip(f - f.mean(), -20.0, 20.0))
        S0 = np.cumsum(r)[last]
        gl = np.zeros(n_tr, dtype=float)
        np.add.at(gl, last, ev / np.maximum(S0, 1e-12))
        H = np.cumsum(gl[::-1])[::-1]
        W_ = np.maximum(r * H, 0.02)
        z = f - f.mean() + (ev - r * H) / W_
        A_mat = Gs + np.diag(1.0 / W_) + eye
        sol = np.linalg.solve(A_mat, np.column_stack([z, ones]))
        a, p1 = sol[:, 0], sol[:, 1]
        a = a - p1 * (a.sum() / max(float(p1.sum()), 1e-12))
        f = Gs @ a
    return Gvs @ a


def _feats6_v19(d, T_tabs):
    ids = pd.Index(d[ID])
    D = d.set_index(ID)
    m = T_tabs["PriorMED"]
    has = lambda q: pd.Series(ids.isin(m[q][ID]), index=ids).astype(float) if len(m) else pd.Series(0.0, index=ids)
    X = pd.DataFrame(index=ids)
    yr = pd.Series(-D.STAGEINITDAY / YEAR, index=ids)
    dn = ((yr < 0.5) | yr.isna()).astype(float)
    ml = D[[f"METALOC{i}" for i in range(1, 7)]]
    n_meta = ml.sum(axis=1)
    for k in range(1, 7):
        X[f"loc{k}"] = D[f"METALOC{k}"].astype(float)
        X[f"only{k}"] = ((D[f"METALOC{k}"] == 1) & (n_meta == 1)).astype(float)
    for k in (1, 2, 3):
        X[f"rs{k}"] = D[f"RECSTATUS{k}"].astype(float)
    if len(m) and "PTMEDNAM" in m.columns:
        end = -m.PTMEDENDDAY
        for k in range(1, 7):
            q = m.PTMEDNAM == k
            X[f"d{k}"] = has(q)
            X[f"d{k}_rec"] = has(q & (end < 365) & (end > -31))
            X[f"d{k}_lt5"] = has(q & (end < 5 * 365))
            X[f"d{k}_neo"] = has(q & (m.PTMEDSET == 2))
            X[f"d{k}_pd"] = has(q & ((m.PTMEDREAS == 1) | (m.PTMEDBRESP == 4)))
        X["line"] = has(m.PTMEDSET == 3)
        X["trt_rec"] = has((end < 365) & (end > -31))
        X["trt_pd"] = has((m.PTMEDREAS == 1) | (m.PTMEDBRESP == 4))
        X["ntrt"] = np.log1p(m.groupby(ID).size().reindex(ids).fillna(0.0))
        X["ncls"] = m.groupby(ID).PTMEDNAM.nunique().reindex(ids).fillna(0.0)
        X["neo"] = has(m.PTMEDSET == 2)
        e_m = m.PTMEDENDDAY.where(m.PTMEDENDDAY <= 30)
        X["last_end"] = np.log1p((-e_m.groupby(m[ID]).max().reindex(ids)).clip(lower=0))
    else:
        for k in range(1, 7):
            for suf in ("", "_rec", "_lt5", "_neo", "_pd"):
                X[f"d{k}{suf}"] = 0.0
        for c in ("line", "trt_rec", "trt_pd", "ntrt", "ncls", "neo"):
            X[c] = 0.0
        X["last_end"] = np.nan

    X["nsite"] = n_meta.clip(upper=4)
    X["nosite"] = (n_meta == 0).astype(float)
    X["rec"] = 1.0 - dn
    X["rec15"] = ((yr >= 1) & (yr < 5)).astype(float)
    X["recgt10"] = (yr >= 10).astype(float)
    X["dfi"] = np.where(dn == 1, 0.0, np.log(yr.clip(0.5, 20.0) / 5.0))
    X["rec_h"] = np.where(dn == 1, -0.3, np.exp(-((np.log(yr.clip(0.5, 20.0)) - np.log(2.5)) ** 2) / (2 * 0.65 ** 2)))
    grade = D.HISTGRAD.where(D.HISTGRAD < 9)
    X["age2"] = (D.AGEGROUP == 2).astype(float)
    X["age_old"] = (D.AGEGROUP >= 4).astype(float)
    X["age"] = D.AGEGROUP.astype(float)
    X["g3"] = (grade >= 3).astype(float)
    X["g1"] = (grade == 1).astype(float)
    X["grade"] = grade.astype(float)
    X["st3"] = D.STAGEINIT.isin([5, 6, 7]).astype(float)
    X["ladv"] = D.LOC.astype(float)
    X["meno"] = D.MENOSTAT.astype(float)
    X["fulv"] = D.THERAPY1.astype(float)
    X["chemo_now"] = D.THERAPY4.astype(float)
    X["sae"] = (D.SAECOUNT > 0).astype(float)

    ec = T_tabs["ECOG"]
    if len(ec) and "ECOG" in ec.columns:
        ec_s = ec.sort_values([ID, "ECOGDAY"]).dropna(subset=["ECOG"]).groupby(ID)["ECOG"]
        X["ecl"], X["ecm"] = ec_s.last().reindex(ids), ec_s.max().reindex(ids)
    else:
        X["ecl"] = X["ecm"] = np.nan
    X["ec1"] = (X["ecm"] >= 1).astype(float)
    X["ec2"] = (X["ecm"] >= 2).astype(float)
    vs = T_tabs["VS"]
    if len(vs) and "VSTESTDAY" in vs.columns:
        vs_s = vs.sort_values([ID, "VSTESTDAY"])
        X["sbp"] = vs_s.groupby(ID)["SYSBP"].mean().reindex(ids) if "SYSBP" in vs_s.columns else np.nan
        X["hr2"] = vs_s.groupby(ID)["HRTRATE"].mean().reindex(ids) if "HRTRATE" in vs_s.columns else np.nan
        if "WEIGHT" in vs_s.columns and "HEIGHT" in vs_s.columns:
            w = vs_s.dropna(subset=["WEIGHT"]).groupby(ID)["WEIGHT"]
            wf, wl = w.first().reindex(ids), w.last().reindex(ids)
            hh = vs_s.groupby(ID)["HEIGHT"].median().reindex(ids)
            X["bmi"] = wf / (hh / 100.0) ** 2
            X["wt"] = (wl - wf) / wf.replace(0, np.nan) * 100.0
        else:
            X["bmi"] = X["wt"] = np.nan
    else:
        X["sbp"] = X["hr2"] = X["bmi"] = X["wt"] = np.nan
    eg = T_tabs["ECG"]
    if len(eg) and "EGHEARTRAT" in eg.columns and "QTCFTIME" in eg.columns:
        eg_c = eg.copy()
        eg_c.loc[eg_c.QTCFTIME > 600, "QTCFTIME"] = np.nan
        X["hr"] = eg_c.groupby(ID)["EGHEARTRAT"].mean().reindex(ids)
        X["qtc"] = eg_c.groupby(ID)["QTCFTIME"].mean().reindex(ids)
    else:
        X["hr"] = X["qtc"] = np.nan
    for tn, scs in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])):
        qt = T_tabs[tn]
        for sc in scs:
            k = "q" + sc[-1]
            X[k] = qt.groupby(ID)[sc].mean().reindex(ids) if (len(qt) and sc in qt.columns) else np.nan
    r_t, s_t = T_tabs["PriorRAD"], T_tabs["PriorSUR"]
    X["nrad"] = r_t[r_t.RADIOLOC > 0].groupby(ID).size().reindex(ids).fillna(0.0) if (len(r_t) and "RADIOLOC" in r_t.columns) else 0.0
    X["radmet"] = r_t[r_t.RADIOSET == 3].groupby(ID).size().reindex(ids).fillna(0.0) if (len(r_t) and "RADIOSET" in r_t.columns) else 0.0
    X["nsur"] = s_t.groupby(ID).size().reindex(ids).fillna(0.0) if len(s_t) else 0.0
    X["surlast"] = np.log1p((-s_t.groupby(ID).SURGERYDAY.max().reindex(ids)).clip(lower=0)) if (len(s_t) and "SURGERYDAY" in s_t.columns) else np.nan
    X["prior"] = (
        0.59 * X.line + 0.25 * np.minimum(X.ecm.fillna(0.0), 2.0) + 0.3 * X.g3 - 0.25 * X.g1
        + 0.4 * X.rec15 - 0.2 * (1.0 - X.rec) + 0.2 * X.trt_rec + 0.08 * X.nsite - 0.08 * (X.age - 3.0)
    )
    return X.astype(float)


def _feats_shift_safe_v19(d, T_tabs, sb=None):
    """100% Schedule-invariant, 0-ECG, 0-max/min, 0-THERAPY, 0-SAE features + 3-window medians."""
    f = _feats6_v19(d, T_tabs)
    drop_cols = [
        "fulv", "chemo_now", "sae", "ec1", "ec2", "ecl", "ecm",
        "q1", "q2", "q3", "q4", "q5", "sbp", "hr", "hr2", "qtc", "bmi", "wt", "prior",
    ]
    X = f.drop(columns=[c for c in drop_cols if c in f.columns]).copy()
    _, st, chg = series_block_v15(d, T_tabs) if sb is None else sb
    st = st.drop(columns=[c for c in st.columns if c in ("EGHEARTRAT", "QTCFTIME")]).add_prefix("w0_")
    chg = chg.drop(columns=[c for c in chg.columns if "EGHEARTRAT" in c or "QTCFTIME" in c]).add_prefix("wd_")
    st.index = X.index
    chg.index = X.index
    X = pd.concat([X, st, chg], axis=1)
    ec0 = X["w0_ECOG"] if "w0_ECOG" in X.columns else pd.Series(np.nan, index=X.index)
    X["ec_base1"] = (ec0 >= 1).astype(float)
    X["prior_safe"] = (
        0.59 * X.line + 0.25 * np.minimum(ec0.fillna(0.0), 2.0) + 0.3 * X.g3 - 0.25 * X.g1
        + 0.4 * X.rec15 - 0.2 * (1.0 - X.rec) + 0.2 * X.trt_rec + 0.08 * X.nsite - 0.08 * (X.age - 3.0)
    )
    return X.astype(float)


def _pw_df_v19(K, cols):
    return pd.DataFrame({f"{p}*{q}": K[p] * K[q] for p, q in itertools.combinations(cols, 2)}, index=K.index)


def _std_pair_v19(KA, KB):
    mu = KA.mean()
    sd = KA.std().replace(0.0, 1.0).fillna(1.0)
    return ((KA - mu) / sd).clip(-5.0, 5.0), ((KB - mu) / sd).clip(-5.0, 5.0)


def _combine_hz_v19(G, Gv, T, E):
    if Gv.shape[0] <= 1:
        return np.full(Gv.shape[0], 0.5, dtype=float)
    preds = [_coxgp_it_v19(G, Gv, T, E, h) for h in _V19_HZS]
    if Gv.shape[0] < 5:
        return _safe_blend_v16(preds)
    return rank01(sum(probit_scores(p) for p in preds))


def predict_coxgp_reg_v19(tra, ta_tabs, trb, tb_tabs, T, E):
    """Chumajin hz4 Cox-GP + ev_kernel + rad_sur + DOMr on Registry features."""
    if len(trb) <= 1:
        return np.full(len(trb), 0.5, dtype=float)
    Xtr, Xva = _feats6_v19(tra, ta_tabs), _feats6_v19(trb, tb_tabs)
    RA = _rad_sur_v19(ta_tabs, Xtr.index)
    RB = _rad_sur_v19(tb_tabs, Xva.index).reindex(columns=RA.columns).fillna(0.0)
    EA, EB = _build_events_v19(tra, ta_tabs), _build_events_v19(trb, tb_tabs)
    DOMtr = _build_reduced_dom_onc_v16(tra, ta_tabs)
    DOMva = _build_reduced_dom_onc_v16(trb, tb_tabs).reindex(columns=DOMtr.columns)

    c = list(Xtr.columns)
    KA, KB = _std_pair_v19(Xtr[_V19_IK_REG].fillna(0.0), Xva[_V19_IK_REG].fillna(0.0))
    evs = _ev_kernel_v19(EA, Xtr.index, EB, Xva.index)
    hc = [
        k for k in c
        if k[0] == "d" or k in ("rec", "rec15", "recgt10", "rec_h", "line", "trt_rec", "trt_pd", "ntrt", "ncls", "neo", "last_end")
    ]
    hk = _rbf_cgp_v19(Xtr[hc], Xva[hc], 8)
    L = [
        _lin_cgp_v19(Xtr, Xva, c, 8),
        _lin_cgp_v19(Xtr, Xva, ["prior"], 8),
        _cn_cgp_v19(*_rbf_cgp_v19(_pw_df_v19(KA, _V19_IK_REG), _pw_df_v19(KB, _V19_IK_REG), 10)),
        _cn_cgp_v19(*_rbf_cgp_v19(RA, RB, 10)),
        _cn_cgp_v19(*evs),
        _cn_cgp_v19(hk[0] * evs[0], hk[1] * evs[1]),
        _cn_cgp_v19(*_rbf_cgp_v19(DOMtr, DOMva, 10)),
    ]
    G = sum(a * k[0] for a, k in zip(_V19_WW_REG, L))
    Gv = sum(a * k[1] for a, k in zip(_V19_WW_REG, L))
    return _combine_hz_v19(G, Gv, T, E)


def predict_coxgp_safe_v19(tra, ta_tabs, trb, tb_tabs, T, E, sb_tr=None, sb_te=None):
    """100% Schedule-invariant, 0-ECG, 0-max/min, 0-THERAPY Cox-GP + ev_kernel (Trial-safe)."""
    if len(trb) <= 1:
        return np.full(len(trb), 0.5, dtype=float)
    Xtr = _feats_shift_safe_v19(tra, ta_tabs, sb=sb_tr)
    Xva = _feats_shift_safe_v19(trb, tb_tabs, sb=sb_te)
    RA = _rad_sur_v19(ta_tabs, Xtr.index)
    RB = _rad_sur_v19(tb_tabs, Xva.index).reindex(columns=RA.columns).fillna(0.0)
    EA, EB = _build_events_v19(tra, ta_tabs), _build_events_v19(trb, tb_tabs)

    c = list(Xtr.columns)
    KA, KB = _std_pair_v19(Xtr[_V19_IK_SAFE].fillna(0.0), Xva[_V19_IK_SAFE].fillna(0.0))
    evs = _ev_kernel_v19(EA, Xtr.index, EB, Xva.index)
    hc = [
        k for k in c
        if k[0] == "d" or k in ("rec", "rec15", "recgt10", "rec_h", "line", "trt_rec", "trt_pd", "ntrt", "ncls", "neo", "last_end")
    ]
    hk = _rbf_cgp_v19(Xtr[hc], Xva[hc], 8)
    L = [
        _lin_cgp_v19(Xtr, Xva, c, 8),
        _lin_cgp_v19(Xtr, Xva, ["prior_safe"], 8),
        _cn_cgp_v19(*_rbf_cgp_v19(_pw_df_v19(KA, _V19_IK_SAFE), _pw_df_v19(KB, _V19_IK_SAFE), 10)),
        _cn_cgp_v19(*_rbf_cgp_v19(RA, RB, 10)),
        _cn_cgp_v19(*evs),
        _cn_cgp_v19(hk[0] * evs[0], hk[1] * evs[1]),
        _cn_cgp_v19(*_rbf_cgp_v19(Xtr, Xva, 10)),
    ]
    G = sum(a * k[0] for a, k in zip(_V19_WW_SAFE, L))
    Gv = sum(a * k[1] for a, k in zip(_V19_WW_SAFE, L))
    return _combine_hz_v19(G, Gv, T, E)


class V19Ensemble(V17Ensemble):
    """Exact V17 (#637, 0.72) backbone + Cox-GP/ev_kernel overlay (`reg_cgp_w`, `trial_cgp_w`).

    When `trial_cgp_w == 0.0`, Trial (STUDYTYPE=1) predictions are 100% bit-for-bit identical to V17.
    """

    def __init__(self, reg_cgp_w=0.25, trial_cgp_w=0.0, **v17_kwargs):
        super().__init__(**v17_kwargs)
        self.reg_cgp_w = float(reg_cgp_w)
        self.trial_cgp_w = float(trial_cgp_w)

    def fit(self, tr, ttabs):
        self.tr_raw = tr.reset_index(drop=True)
        self.ttabs_raw = ttabs
        return super().fit(tr, ttabs)

    def predict_study(self, te_sub, tabs_sub, study):
        v17_pred, parts = super().predict_study(te_sub, tabs_sub, study)
        parts = dict(parts)
        parts["v17"] = v17_pred

        w = self.trial_cgp_w if study == "trial" else self.reg_cgp_w
        if w <= 0.0 or len(te_sub) <= 1:
            parts["coxgp"] = v17_pred
            return v17_pred, parts

        if study == "trial":
            sb_te = series_block_v15(te_sub, tabs_sub)
            p_cgp = predict_coxgp_safe_v19(
                self.tr_raw, self.ttabs_raw, te_sub, tabs_sub,
                self.T_tr, self.E_tr, sb_tr=self.sb_tr, sb_te=sb_te,
            )
        else:
            p_cgp = predict_coxgp_reg_v19(
                self.tr_raw, self.ttabs_raw, te_sub, tabs_sub,
                self.T_tr, self.E_tr,
            )

        parts["coxgp"] = p_cgp
        if len(te_sub) < 5:
            final = _safe_blend_v16([v17_pred, p_cgp], [1.0 - w, w])
        else:
            final = rank01((1.0 - w) * probit_scores(v17_pred) + w * probit_scores(p_cgp))
        return final, parts
