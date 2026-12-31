"""Version 8: Clean, CPU-fast, positive-weight 6-family survival ensemble with domain-specific
routing for STUDYTYPE=1 (interventional clinical trial) and STUDYTYPE=2 (observational registry).

All training models fit ONCE in `.fit(tr, ttabs)` and predict per STUDYTYPE stratum in `.predict(te, etabs)`.

Families:
1. WideClinical: 9-stat schedule-free trajectories across all 5 visit tables (VS, ECOG, ECG, QS1, QS2)
   with FlagScaler CoxRidge + depth 1/2/3 bagged XGBCox + Martingale ExtraTrees (zero XGBAFT).
2. MultiViewTrio: Per-day median visit summaries across 5 nested views (core, full, compact, tree, raw)
   with CatBoost Cox + 3-horizon IPCW CatBoost ByDay (249/399/639d) + Median-Scaled LineCox + XGBCox.
3. Day100_PFN: SurvivalPFN v0.1 (landmark-shifted T - 99) + clinical TrialCox + WideClinical on Trial;
   WideClinical + 4-horizon IPCW HistGBR (182/365/548/730d) on Registry.
4. PhysioProbit: Rank-Gauss (ProbitScale) Poly2/Gap/Spline Pairwise + RBF Kernel Cox + OppCox on the
   clinical-physiology table (decaying recency, liver interactions, fused HR, QTcF_R, QoL reserve).
5. IntervalHazard: Discrete-time conditional CatBoost hazard across 8 post-landmark intervals.
6. v8_Originals: Jackknife RMST pseudo-observation head (365/730/1095d Ridge + ET + HistGBR) +
   balanced comparable pairs + median-filled 7-horizon IPCW CatBoost ByDay.

Attributions: Open Apache-2.0 domain patterns (SurvivalPFN v0.1, Fridericia QTcF, QoL reserve polarity,
decaying prior recency, discrete interval hazard, RMST jackknife pseudo-observations).
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, ndtr
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer
from catboost import CatBoostClassifier, CatBoostRegressor

from novartis_pfs.features.clinical_panels import make_features_v8, menus_v8, usable_v8

WEEKS7 = (180, 250, 350, 450, 600, 800, 1100)
YEARS4 = (182, 365, 548, 730)
TRIO3 = (249, 399, 639)


def rank01(x):
    x = np.asarray(x, dtype=float)
    if len(x) <= 1:
        return np.full(len(x), 0.5)
    return rankdata(x, method="average") / len(x)


def martingale_target(T, E):
    """Nelson-Aalen martingale residual: e_i - H_NA(t_i). Higher = progressed earlier."""
    T, E = np.asarray(T, float), np.asarray(E, float)
    u, inv, cnt = np.unique(T, return_inverse=True, return_counts=True)
    at_risk = cnt[::-1].cumsum()[::-1]
    ev = np.bincount(inv, weights=E, minlength=len(u))
    H = np.cumsum(ev / np.maximum(at_risk, 1.0))
    return E - H[inv]


def still_watched(T, E, day):
    """KM censoring survival G(day-) for IPCW horizon weighting."""
    T, E = np.asarray(T, float), np.asarray(E, float)
    u, inv, cnt = np.unique(T, return_inverse=True, return_counts=True)
    left = cnt[::-1].cumsum()[::-1]
    G = np.r_[1.0, np.cumprod(1.0 - np.bincount(inv, weights=1.0 - E, minlength=len(u)) / np.maximum(left, 1.0))]
    return G[np.searchsorted(u, day, side="left")]


def rmst_pseudo(T, E, tau):
    """Jackknife pseudo-observations of RMST up to `tau` days after Day 99, negated (higher = riskier)."""
    t = np.maximum(np.asarray(T, float) - 99.0, 0.0)
    e = np.asarray(E, float)
    n = len(t)

    def _rmst(ts, es):
        u, inv, cnt = np.unique(ts, return_inverse=True, return_counts=True)
        n_risk = cnt[::-1].cumsum()[::-1]
        d = np.bincount(inv, weights=es, minlength=len(u))
        S = np.cumprod(1.0 - d / np.maximum(n_risk, 1.0))
        k = u < tau
        grid = np.r_[0.0, u[k], tau]
        return float(np.sum(np.r_[1.0, S[k]] * np.diff(grid)))

    full = _rmst(t, e)
    keys = np.column_stack([t, e])
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    out_u = np.empty(len(uniq), dtype=float)
    for k in range(len(uniq)):
        idx_one = int(np.flatnonzero(inv == k)[0])
        mask = np.ones(n, dtype=bool)
        mask[idx_one] = False
        out_u[k] = -(n * full - (n - 1) * _rmst(t[mask], e[mask]))
    return out_u[inv]


class FlagScaler:
    """Median fill + 1-99% clip + missingness indicators (>5% missing) + z-score."""
    def __init__(self, X, clip=True):
        X = X.astype(float)
        self.cols = list(X.columns)
        blank = X.isna().mean()
        self.med = X.median().fillna(0.0)
        self.flags = list(blank.index[blank > 0.05])
        self.band = (X.quantile(0.01), X.quantile(0.99)) if clip else None
        Z = self._fill(X)
        self.mu = Z.mean()
        self.sd = Z.std().replace(0.0, 1.0).fillna(1.0)

    def _fill(self, X):
        X = X.reindex(columns=self.cols).astype(float)
        Z = X.fillna(self.med)
        if self.band is not None:
            Z = Z.clip(self.band[0], self.band[1], axis=1)
        if self.flags:
            fl = X[self.flags].isna().astype(float).add_prefix("isna_")
            Z = pd.concat([Z, fl], axis=1)
        return Z

    def __call__(self, X):
        return ((self._fill(X) - self.mu) / self.sd).fillna(0.0).to_numpy(dtype=float)


class MedianScaler:
    """Median-centered z-score with optional std floor & z-clip (no missingness flags)."""
    def __init__(self, X, centre="median", ddof=1, floor=0.25, percentiles=True, limit=None):
        X = X.astype(float)
        if limit is not None:
            X = X.loc[:, X.nunique() > 1]
        self.cols = list(X.columns)
        self.med = X.median().fillna(0.0)
        self.band = (X.quantile(0.01), X.quantile(0.99)) if percentiles else None
        self.limit = limit
        Z = self._fill(X)
        self.mid = Z.mean() if centre == "mean" else self.med
        sd = Z.std(ddof=ddof).fillna(1.0)
        self.sd = sd.clip(lower=floor) if floor is not None else sd.replace(0.0, 1.0)

    def _fill(self, X):
        Z = X.reindex(columns=self.cols).astype(float)
        if self.band is not None:
            Z = Z.clip(self.band[0], self.band[1], axis=1)
        return Z.fillna(self.med)

    def __call__(self, X):
        out = ((self._fill(X) - self.mid) / self.sd).fillna(0.0).to_numpy(dtype=float)
        return np.clip(out, -self.limit, self.limit) if self.limit is not None else out


class ProbitScale:
    """Median fill + 1-99% clip + Rank-Gauss (normal scores for >10 unique levels) + z-score."""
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
        return np.clip(np.nan_to_num((G - self.mu) / self.sd, nan=0.0), -4.0, 4.0)


def fit_line_cox(Za, T, E, l2=1.0, by_opponents=False, norm_by="n"):
    """Breslow ridge Cox with optional opponent weighting."""
    o = np.argsort(-T, kind="stable")
    Z, t, e = Za[o], T[o].astype(float), E[o].astype(float)
    n = len(t)
    end = np.searchsorted(-t, -t, side="right") - 1
    if by_opponents:
        later = np.searchsorted(-t, -t, side="left")
        same = pd.Series(1.0 - e).groupby(t).transform("sum").to_numpy(float)
        ew = e * (later + same)
        ew = ew / max(ew.sum(), 1.0)
    elif norm_by == "events":
        ew = e / max(e.sum(), 1.0)
    else:
        ew = e / max(n, 1.0)

    def loss(beta):
        eta = Z @ beta
        eta = eta - eta.max()
        w = np.exp(eta)
        at_risk = np.cumsum(w)[end]
        pull = np.cumsum(np.bincount(end, weights=ew / at_risk, minlength=n)[::-1])[::-1]
        val = float(ew @ (np.log(at_risk) - eta) + 0.5 * l2 * (beta @ beta))
        grad = Z.T @ (w * pull - ew) + l2 * beta
        return val, grad

    return minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 600}).x


def _comparable_pairs(T, E):
    T, E = np.asarray(T, float), np.asarray(E, bool)
    ev = np.flatnonzero(E)
    later = T[ev][:, None] < T[None, :]
    same = (T[ev][:, None] == T[None, :]) & (~E)[None, :]
    r, j = np.nonzero(later | same)
    return ev[r], j


def fit_line_pairs(Za, T, E, l2=0.30, balance=False, mode="logistic", gap_pow=0.0):
    """Linear pairwise ranker (logistic or probit, optional degree-balancing or time-gap weighting)."""
    i, j = _comparable_pairs(T, E)
    n = len(T)
    if balance:
        deg = np.bincount(np.r_[i, j], minlength=n)
        w = 1.0 / np.sqrt(np.maximum(deg[i] * deg[j], 1.0))
    else:
        w = np.ones(len(i), dtype=float)
    if gap_pow > 0.0:
        w = w * np.power(np.maximum(np.log(np.maximum(T[j], 1.0) / np.maximum(T[i], 1.0)), 1e-3), gap_pow)
    w = w / max(w.sum(), 1e-12)

    def loss(beta):
        s = Za @ beta
        d = s[j] - s[i]
        if mode == "probit":
            z = np.clip(-d, -8.0, 8.0)
            cdf = np.maximum(ndtr(z), 1e-12)
            pdf = norm.pdf(z)
            val = float(-(w * np.log(cdf)).sum() + 0.5 * l2 * (beta @ beta))
            g = w * (pdf / cdf)
        else:
            val = float((w * np.logaddexp(0.0, d)).sum() + 0.5 * l2 * (beta @ beta))
            g = w * expit(d)
        ds = np.bincount(j, weights=g, minlength=n) - np.bincount(i, weights=g, minlength=n)
        return val, Za.T @ ds + l2 * beta

    return minimize(loss, np.zeros(Za.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


class KernelRanker:
    """Spectral-factorized RKHS kernel ranker (poly2/rbf, Cox or pairwise loss)."""
    def __init__(self, kind="poly2", g=0.3, l2=0.015, loss="pair", gap_pow=0.0, mode="logistic"):
        self.kind, self.g, self.l2, self.loss, self.gap_pow, self.mode = kind, g, l2, loss, gap_pow, mode

    def _kern(self, A, B):
        p = max(A.shape[1], 1)
        if self.kind == "poly2":
            lin = (A @ B.T) / p
            return lin + self.g * lin * lin
        if self.kind == "rbf":
            return np.exp(-self.g * cdist(A, B, "sqeuclidean") / p)
        raise ValueError(self.kind)

    def fit(self, Za, T, E):
        self.Za = Za
        K = self._kern(Za, Za)
        self.m = K.mean(axis=0)
        self.mm = K.mean()
        Kc = K - self.m - self.m[:, None] + self.mm
        ev_w, U = np.linalg.eigh(Kc)
        keep = ev_w > ev_w[-1] * 1e-7
        Phi = U[:, keep] * np.sqrt(ev_w[keep])
        B = U[:, keep] / np.sqrt(ev_w[keep])
        if self.loss == "cox":
            u = fit_line_cox(Phi, T, E, l2=self.l2, norm_by="events")
        else:
            u = fit_line_pairs(Phi, T, E, l2=self.l2, mode=self.mode, gap_pow=self.gap_pow)
        self.alpha = B @ u
        return self

    def predict(self, Zb):
        Kt = self._kern(Zb, self.Za)
        Ktc = Kt - self.m - Kt.mean(axis=1, keepdims=True) + self.mm
        return Ktc @ self.alpha


def _train_xgb_cox(Xa, T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, eta=0.02, nthread=4):
    par = dict(
        objective="survival:cox", eta=eta, max_depth=max_depth, min_child_weight=mcw,
        subsample=0.7, colsample_bytree=0.5, colsample_bynode=0.5, reg_lambda=l2,
        seed=seed, verbosity=0, nthread=nthread,
    )
    return xgb.train(par, xgb.DMatrix(Xa, label=np.where(E == 1, T, -T)), rounds)


class ByDayModel:
    """IPCW multi-horizon binary classifier ensemble."""
    def __init__(self, days, kind="cat", seeds=(0,), trees=250, depth=4, lr=0.035, l2=12, nthread=4):
        self.days, self.kind, self.seeds = days, kind, seeds
        self.trees, self.depth, self.lr, self.l2, self.nthread = trees, depth, lr, l2, nthread

    def fit(self, Xa, T, E):
        self.models = []
        for h in self.days:
            early = (E == 1) & (T < h)
            known = early | (T >= h)
            w = 1.0 / np.clip(still_watched(T, E, np.minimum(T[known], h)), 0.2, 1.0)
            y = early[known].astype(int)
            if self.kind == "hist":
                ms = [HistGradientBoostingClassifier(
                    max_iter=125, max_leaf_nodes=5, learning_rate=0.045, l2_regularization=6.0, random_state=0
                ).fit(Xa[known], y, sample_weight=w)]
            else:
                ms = [CatBoostClassifier(
                    iterations=self.trees, depth=self.depth, learning_rate=self.lr, l2_leaf_reg=self.l2,
                    random_seed=s, thread_count=self.nthread, verbose=0, allow_writing_files=False
                ).fit(Xa[known], y, sample_weight=w) for s in self.seeds]
            self.models.append(ms)
        return self

    def predict(self, Xb):
        return np.mean([np.mean([m.predict_proba(Xb)[:, 1] for m in ms], axis=0) for ms in self.models], axis=0)


class BaggedIntervalHazard:
    """Discrete-time conditional CatBoost hazard over 8 post-landmark intervals (bagged + full)."""
    edges = np.array([0.0, 90.0, 180.0, 365.0, 540.0, 730.0, 1095.0, 1825.0, np.inf])
    share = np.array([1.2, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.5])

    def __init__(self, n_bag_folds=5, nthread=4):
        self.n_bag_folds, self.nthread = n_bag_folds, nthread

    def _fit_group(self, Xtr, Ttr, Etr, settings):
        t = np.maximum(Ttr - 99.0, 0.0)
        who, k = np.nonzero(t[:, None] > self.edges[:-1])
        now = ((t[who] <= self.edges[k + 1]) & (Etr[who] == 1)).astype(int)
        rows = np.column_stack([Xtr[who], k])
        return [CatBoostClassifier(
            iterations=300, depth=depth, learning_rate=0.035, l2_leaf_reg=l2,
            random_seed=seed, thread_count=self.nthread, verbose=0, allow_writing_files=False
        ).fit(rows, now) for seed, depth, l2 in settings]

    def _pred_group(self, models, Xb):
        K, n_te = len(self.share), len(Xb)
        te_rows = np.column_stack([np.tile(Xb, (K, 1)), np.repeat(np.arange(K), n_te)])
        tot = np.zeros(n_te)
        for m in models:
            h_prob = m.predict_proba(te_rows)[:, 1].reshape(K, n_te).clip(1e-6, 1.0 - 1e-6)
            surv = np.cumprod(1.0 - h_prob, axis=0)
            tot += rank01(-(self.share @ surv)) / len(models)
        return tot

    def fit(self, Xa, T, E):
        layer = 4 * E.astype(int) + pd.qcut(T, 4, labels=False, duplicates="drop")
        skf = StratifiedKFold(n_splits=self.n_bag_folds, shuffle=True, random_state=2026)
        self.bag = [self._fit_group(Xa[tr_i], T[tr_i], E[tr_i], [(11 + k, 4, 15.0), (47 + k, 3, 18.0)])
                    for k, (tr_i, _) in enumerate(skf.split(Xa, layer))]
        self.full = self._fit_group(Xa, T, E, [(11, 4, 15.0), (29, 3, 18.0), (47, 4, 16.0), (73, 3, 16.0)])
        return self

    def predict(self, Xb):
        p_bag = rank01(np.mean([rank01(self._pred_group(ms, Xb)) for ms in self.bag], axis=0))
        p_full = rank01(self._pred_group(self.full, Xb))
        return 0.5 * p_bag + 0.5 * p_full


class RMSTHead:
    """Jackknife RMST pseudo-observation ensemble (Ridge + ExtraTrees + HistGBR) at 3 horizons."""
    def __init__(self, taus=(365.0, 730.0, 1095.0), nthread=4):
        self.taus, self.nthread = taus, nthread

    def fit(self, Za, T, E):
        self.models = []
        for k, tau in enumerate(self.taus):
            y = rmst_pseudo(T, E, tau)
            m_r = Ridge(alpha=50.0).fit(Za, y)
            m_et = ExtraTreesRegressor(400, min_samples_leaf=12, max_features=0.3, n_jobs=self.nthread, random_state=10 + k).fit(Za, y)
            m_hg = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=6, learning_rate=0.04, l2_regularization=10.0, random_state=10 + k).fit(Za, y)
            self.models.append((m_r, m_et, m_hg))
        return self

    def predict(self, Zb):
        preds = [(rank01(r.predict(Zb)) + rank01(et.predict(Zb)) + rank01(hg.predict(Zb))) / 3.0
                 for r, et, hg in self.models]
        return rank01(np.mean(preds, axis=0))


class V8Ensemble:
    """Fits all 6 survival families ONCE in `.fit(tr, ttabs)` and predicts per-study ranks in `.predict(te, etabs)`."""

    def __init__(self, spfn_ckpt=None, spfn_pkg_dir=None, trio_seeds=(512, 539, 584, 617, 701),
                 nthread=4, spfn_device="cpu", use_rmst=True, hazard_folds=10):
        self.spfn_ckpt = spfn_ckpt
        self.spfn_pkg_dir = spfn_pkg_dir
        self.trio_seeds = trio_seeds
        self.nthread = nthread
        self.spfn_device = spfn_device
        self.use_rmst = use_rmst
        self.hazard_folds = hazard_folds

    def fit(self, tr, ttabs):
        T = tr.PROGRESSDAY.to_numpy(float)
        E = tr.PROGRESS.to_numpy(int)
        Va = make_features_v8(tr, ttabs)
        self.M = M = menus_v8(Va["wide"])
        self.wide_cols = list(Va["wide"].columns)
        self.phys_cols = usable_v8(Va["physio"])
        self.lm_cols = [c for c in Va["landmark"].columns if Va["landmark"][c].nunique() > 1]
        self.trio_raw_cols = {k: list(v.columns) for k, v in Va["trio"].items()}

        Wa = Va["wide"]
        Pa = Va["physio"][self.phys_cols]
        La = Va["landmark"][self.lm_cols]
        Ta = Va["trio"]
        y_mart = martingale_target(T, E)

        # --- Family 1: WideClinical ---
        self.sc_core = FlagScaler(Wa[M["core"]])
        Zca = self.sc_core(Wa[M["core"]])
        self.w_cox_core = fit_line_cox(Zca, T, E, l2=1.0, norm_by="n")
        self.et_core0 = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zca, y_mart)
        self.et_core1 = ExtraTreesRegressor(450, min_samples_leaf=12, max_features=0.18, n_jobs=self.nthread, random_state=73).fit(Zca, y_mart)
        self.xgb_nos0 = _train_xgb_cox(Wa[M["nosched"]].to_numpy(), T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, nthread=self.nthread)
        self.xgb_bag = [
            (col_key, _train_xgb_cox(Wa[M[col_key]].to_numpy(), T, E, seed=sd, max_depth=d, rounds=rd, mcw=8, l2=8.0, nthread=self.nthread))
            for col_key, sd, d, rd in (("core", 31, 2, 340), ("nosched", 47, 2, 400), ("nosched", 89, 3, 245), ("core", 97, 1, 540))
        ]
        self.xgb_clin = _train_xgb_cox(Wa[M["clinical"]].to_numpy(), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)

        # --- Family 2: MultiViewTrio ---
        self.trio_cols = {}
        self.trio_m = {}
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

        # --- Family 3: Day100_PFN ---
        self.sc_clin = FlagScaler(Wa[M["clinical"]])
        Zcla = self.sc_clin(Wa[M["clinical"]])
        self.w_cox_clin = fit_line_cox(Zcla, T, E, l2=0.15, norm_by="n")
        self.w_opp_clin = fit_line_cox(Zcla, T, E, l2=0.25, by_opponents=True)
        self.w_pairs_clin = fit_line_pairs(Zcla, T, E, l2=0.30, balance=True)
        self.by_year = ByDayModel(YEARS4, kind="hist").fit(Wa[M["clinical"]].to_numpy(), T, E)
        self.spfn_est = None
        if self.spfn_ckpt is not None:
            import torch
            if self.spfn_pkg_dir and str(self.spfn_pkg_dir) not in sys.path:
                sys.path.insert(0, str(self.spfn_pkg_dir))
            from survivalpfn.survival_estimator import SurvivalEstimator
            torch.manual_seed(19)
            self.spfn_est = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(La.to_numpy(dtype=np.float32)),
                T=np.maximum(T.astype(np.float32) - 99.0, 0.5),
                delta=E.astype(np.float32),
            )

        # --- Family 4: PhysioProbit ---
        self.ps_phys = ProbitScale(Pa)
        Zpa = self.ps_phys(Pa)
        self.kr_poly_log = KernelRanker("poly2", 0.3, 0.015, loss="pair", gap_pow=0.0, mode="logistic").fit(Zpa, T, E)
        self.kr_poly_gap = KernelRanker("poly2", 0.3, 0.020, loss="pair", gap_pow=1.0, mode="probit").fit(Zpa, T, E)
        self.kr_rbf_cox = KernelRanker("rbf", 0.2, 0.004, loss="cox").fit(Zpa, T, E)
        self.w_opp_phys = fit_line_cox(Zpa, T, E, l2=0.40, by_opponents=True)
        self.w_lin_phys = fit_line_pairs(Zpa, T, E, l2=0.30, mode="probit", gap_pow=1.0)
        self.cont_p = [i for i, c in enumerate(self.phys_cols) if Pa[c].nunique() > 5]
        self.sp_tr = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        Spa = self.sp_tr.fit_transform(Zpa[:, self.cont_p])
        self.sp_mu = Spa.mean(axis=0)
        self.sp_sd = np.where(Spa.std(axis=0) > 1e-6, Spa.std(axis=0), 1.0)
        Zspa = np.hstack([Zpa, (Spa - self.sp_mu) / self.sp_sd])
        self.w_spline_phys = fit_line_pairs(Zspa, T, E, l2=0.80, mode="probit", gap_pow=1.0)

        # --- Family 5: IntervalHazard ---
        self.hazard = BaggedIntervalHazard(n_bag_folds=self.hazard_folds, nthread=self.nthread).fit(Pa.to_numpy(float), T, E)

        # --- Family 6: v8_Originals ---
        self.med_cl = Wa[M["clinical"]].median().fillna(0.0)
        self.cb7_cl = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(
            Wa[M["clinical"]].fillna(self.med_cl).to_numpy(float), T, E
        )
        self.cb7_ph = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Zpa, T, E)
        self.rmst = RMSTHead(nthread=self.nthread).fit(Zpa, T, E) if self.use_rmst else None
        return self

    def predict_study(self, te_sub, tabs_sub, study):
        """Predict all 6 family ranks + final domain-routed rank for one STUDYTYPE batch."""
        M = self.M
        Vb = make_features_v8(te_sub, tabs_sub)
        Wb = Vb["wide"].reindex(columns=self.wide_cols)
        Pb = Vb["physio"].reindex(columns=self.phys_cols)
        Lb = Vb["landmark"].reindex(columns=self.lm_cols)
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

        # 2. MultiViewTrio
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

        # 3. Day100_PFN
        Zclb = self.sc_clin(Wb[M["clinical"]])
        r_cox_cl = rank01(Zclb @ self.w_cox_clin)
        r_opp_cl = rank01(Zclb @ self.w_opp_clin)
        r_spfn = None
        if study == "trial":
            t_cox = rank01(0.65 * r_cox_cl + 0.35 * r_opp_cl)
            if self.spfn_est is not None:
                curve = self.spfn_est.predict_event_distribution(np.ascontiguousarray(Lb.to_numpy(dtype=np.float32)))
                r_spfn = 0.5 * rank01(-curve.median().detach().cpu().numpy()) + 0.5 * rank01(-curve.rmst().detach().cpu().numpy())
                fam_day100 = rank01(0.65 * (0.65 * fam_wide + 0.35 * t_cox) + 0.35 * r_spfn)
            else:
                fam_day100 = rank01(0.65 * fam_wide + 0.35 * t_cox)
        else:
            r_by_yr = rank01(self.by_year.predict(Wb[M["clinical"]].to_numpy()))
            fam_day100 = rank01(0.65 * fam_wide + 0.35 * r_by_yr)

        # 4. PhysioProbit
        Zpb = self.ps_phys(Pb)
        Spb = self.sp_tr.transform(Zpb[:, self.cont_p])
        Zspb = np.hstack([Zpb, (Spb - self.sp_mu) / self.sp_sd])
        fam_probit = rank01(
            0.24 * rank01(self.kr_poly_log.predict(Zpb)) +
            0.22 * rank01(self.kr_poly_gap.predict(Zpb)) +
            0.16 * rank01(self.kr_rbf_cox.predict(Zpb)) +
            0.14 * rank01(Zspb @ self.w_spline_phys) +
            0.12 * rank01(Zpb @ self.w_opp_phys) +
            0.12 * rank01(Zpb @ self.w_lin_phys)
        )

        # 5. IntervalHazard
        fam_hazard = rank01(self.hazard.predict(Pb.to_numpy(float)))

        # 6. v8_Originals
        r_pairs_cl = rank01(Zclb @ self.w_pairs_clin)
        r_cb7_cl = rank01(self.cb7_cl.predict(Wb[M["clinical"]].fillna(self.med_cl).to_numpy(float)))
        r_cb7_ph = rank01(self.cb7_ph.predict(Zpb))
        r_rmst = self.rmst.predict(Zpb) if self.rmst is not None else fam_probit

        if study == "trial":
            fam_orig = rank01(0.35 * r_opp_cl + 0.35 * r_pairs_cl + 0.30 * r_cb7_cl)
            weights = dict(wide=0.39, trio=0.20, day100=0.20, probit=0.08, hazard=0.05, rmst=0.05, orig=0.03)
        else:
            fam_orig = rank01(0.65 * r_cb7_ph + 0.35 * r_pairs_cl)
            weights = dict(wide=0.36, trio=0.20, day100=0.18, probit=0.10, hazard=0.06, rmst=0.06, orig=0.04)

        fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit, hazard=fam_hazard, rmst=r_rmst, orig=fam_orig)
        final = rank01(sum(weights[k] * fams[k] for k in weights))
        extras = {**fams, "cb7_ph": r_cb7_ph, "cb7_cl": r_cb7_cl, "pairs_cl": r_pairs_cl}
        if r_spfn is not None:
            extras["spfn"] = r_spfn
        return final, extras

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

# --- Probit Fusion & Quantile Alignment Utilities (from v9) ---
"""Version 9: CPU-fast, positive-weight, probit-space 8-component survival ensemble built on
four verified local breakthroughs over v8 (0.71 LB):

1. Omitted-Visit-Table Invariance (`OmitView`: probit-averaging [full, no_VS, no_ECG, no_QS1, no_QS2])
   applied across PhysioProbit (+0.0048 dense / +0.0046 shifted), BaggedIntervalHazard (+0.0010 full),
   and SurvivalPFN v0.1 (+0.0019 dense).
2. 3-View Early-Weighted `SurvivalPFN v0.1` (`T - 99`, `ProbitScale` + `survival_at([90..1460])` curve
   integration across <=71-col landmark views) deployed on BOTH STUDYTYPE=1 (Trial) and STUDYTYPE=2 (Registry).
3. Extended 8-model RKHS PhysioProbit (`Poly2`, `Poly2-Gap`, `Poly3`, `RBF`, `Laplacian`, `Additive-RBF`,
   `Spline-Probit-Gap`, `OppCox`) + `DomainPair` (`CoxRidge` + `ETMart`).
4. Trial-Eligible Subset Specialist (`TL_Specialist`, trained exclusively on ECOG<=1, StageIV, complete CRF)
   + Unsupervised Within-Study Quantile Alignment (`n >= 30`) for AE/CM counts and visit distributions
   under clinical-trial reporting shift.
"""
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import SplineTransformer
from catboost import CatBoostRegressor


OMIT_WEIGHTS = (0.40, 0.15, 0.15, 0.15, 0.15)
SURV_GRID = np.array([90.0, 180.0, 365.0, 540.0, 730.0, 1095.0, 1460.0], dtype=np.float32)
SURV_WEIGHTS = np.array([1.2, 1.2, 1.1, 1.0, 0.9, 0.8, 0.6], dtype=float)


def probit_scores(x):
    r = rank01(x)
    n = len(r)
    if n <= 1:
        return np.zeros(n, dtype=float)
    return norm.ppf(np.clip((r * n - 0.5) / n, 1e-4, 1.0 - 1e-4))


def probit_blend(arrs, weights=None):
    w = np.ones(len(arrs), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    return rank01(sum(wi * probit_scores(a) for wi, a in zip(w, arrs)))


def quantile_align_test(X_tr, X_te, cols, min_rows=30):
    """Unsupervised within-study marginal quantile alignment for shift-prone columns (zero labels).
    Prevents 99th-percentile clipping saturation when clinical trials report 3-5x more AEs/visits.
    """
    if len(X_te) < min_rows:
        return X_te.copy()
    out = X_te.copy()
    for c in cols:
        if c not in X_tr.columns or c not in out.columns:
            continue
        tr_v = X_tr[c].dropna().to_numpy(float)
        te_s = out[c].to_numpy(float)
        ok = np.isfinite(te_s)
        if len(tr_v) < 20 or ok.sum() < min_rows or np.nanstd(te_s[ok]) < 1e-9:
            continue
        q = (rankdata(te_s[ok], method="average") - 0.5) / ok.sum()
        aligned = np.quantile(tr_v, np.clip(q, 0.005, 0.995))
        te_new = te_s.copy()
        te_new[ok] = aligned
        out[c] = te_new
    return out


class ExtendedKernelRanker:
    """Spectral-factorized RKHS kernel ranker supporting poly2, poly3, rbf, laplacian, and additive-RBF."""
    def __init__(self, kind="poly2", g=0.3, l2=0.015, loss="pair", gap_pow=0.0, mode="logistic"):
        self.kind, self.g, self.l2, self.loss, self.gap_pow, self.mode = kind, g, l2, loss, gap_pow, mode

    def _kern(self, A, B):
        p = max(A.shape[1], 1)
        if self.kind == "poly2":
            lin = (A @ B.T) / p
            return lin + self.g * lin * lin
        if self.kind == "poly3":
            lin = (A @ B.T) / p
            return lin + self.g * lin * lin + (self.g ** 2) * (lin ** 3)
        if self.kind == "rbf":
            return np.exp(-self.g * cdist(A, B, "sqeuclidean") / p)
        if self.kind == "lap":
            return np.exp(-self.g * cdist(A, B, "cityblock") / p)
        if self.kind == "add":
            K = np.zeros((len(A), len(B)))
            for j in range(p):
                K += np.exp(-self.g * (A[:, j, None] - B[None, :, j]) ** 2)
            return (K + A @ B.T) / p
        raise ValueError(self.kind)

    def fit(self, Za, T, E):
        self.Za = Za
        K = self._kern(Za, Za)
        self.m = K.mean(axis=0)
        self.mm = K.mean()
        Kc = K - self.m - self.m[:, None] + self.mm
        ev_w, U = np.linalg.eigh(Kc)
        keep = ev_w > ev_w[-1] * 1e-7
        Phi = U[:, keep] * np.sqrt(ev_w[keep])
        B = U[:, keep] / np.sqrt(ev_w[keep])
        if self.loss == "cox":
            u = fit_line_cox(Phi, T, E, l2=self.l2, norm_by="events")
        else:
            u = fit_line_pairs(Phi, T, E, l2=self.l2, mode=self.mode, gap_pow=self.gap_pow)
        self.alpha = B @ u
        return self

    def predict(self, Zb):
        Kt = self._kern(Zb, self.Za)
        Ktc = Kt - self.m - Kt.mean(axis=1, keepdims=True) + self.mm
        return Ktc @ self.alpha


def _spfn_early_risk(est, Xb):
    """Integrate early-weighted survival curve S(t) + median + RMST from SurvivalPFN v0.1."""
    import torch
    curve = est.predict_event_distribution(np.ascontiguousarray(Xb.astype(np.float32)))
    med = -curve.median().detach().cpu().numpy()
    rmst_all = -curve.rmst().detach().cpu().numpy()
    n_b = len(Xb)
    surv_mat = np.vstack([
        curve.survival_at(torch.full((n_b,), float(tk), dtype=torch.float32, device=curve.probs.device)).detach().cpu().numpy()
        for tk in SURV_GRID
    ])
    early_surv = -(SURV_WEIGHTS @ surv_mat)
    return probit_blend([med, rmst_all, early_surv], [0.25, 0.25, 0.50])


class V9Ensemble:
    """Fits all v9 survival families ONCE in `.fit(tr, ttabs)` and predicts per-study ranks in `.predict(te, etabs)`."""

    def __init__(self, spfn_ckpt=None, spfn_pkg_dir=None, trio_seeds=(512, 539, 584, 617, 701),
                 nthread=4, spfn_device="cpu", hazard_folds=10):
        self.spfn_ckpt = spfn_ckpt
        self.spfn_pkg_dir = spfn_pkg_dir
        self.trio_seeds = trio_seeds
        self.nthread = nthread
        self.spfn_device = spfn_device
        self.hazard_folds = hazard_folds

    def fit(self, tr, ttabs):
        T = tr.PROGRESSDAY.to_numpy(float)
        E = tr.PROGRESS.to_numpy(int)
        Va = make_features_v8(tr, ttabs)
        self.M = M = menus_v8(Va["wide"])
        self.wide_cols = list(Va["wide"].columns)
        self.phys_cols = usable_v8(Va["physio"])
        self.lm_cols = [c for c in Va["landmark"].columns if Va["landmark"][c].nunique() > 1]
        self.lm_noeq = [c for c in self.lm_cols if not c.startswith(("g_", "q_"))]
        self.trio_raw_cols = {k: list(v.columns) for k, v in Va["trio"].items()}

        Wa = Va["wide"]
        Pa = Va["physio"][self.phys_cols]
        La = Va["landmark"][self.lm_cols]
        Ta = Va["trio"]
        y_mart = martingale_target(T, E)

        # Save training reference distributions for safe unsupervised quantile alignment on trial
        self.count_cols = [c for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT") if c in Wa.columns]
        self.Wa_cnt_ref = Wa[self.count_cols].copy()
        self.shift_phys_cols = [c for c in self.phys_cols if c.startswith(("v_", "g_", "q_"))]
        self.Pa_vis_ref = Pa[self.shift_phys_cols].copy()

        # --- Family 1: WideClinical ---
        self.sc_core = FlagScaler(Wa[M["core"]])
        Zca = self.sc_core(Wa[M["core"]])
        self.w_cox_core = fit_line_cox(Zca, T, E, l2=1.0, norm_by="n")
        self.et_core0 = ExtraTreesRegressor(500, min_samples_leaf=20, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zca, y_mart)
        self.et_core1 = ExtraTreesRegressor(450, min_samples_leaf=12, max_features=0.18, n_jobs=self.nthread, random_state=73).fit(Zca, y_mart)
        self.xgb_nos0 = _train_xgb_cox(Wa[M["nosched"]].to_numpy(), T, E, seed=0, max_depth=2, rounds=400, mcw=5, l2=5.0, nthread=self.nthread)
        self.xgb_bag = [
            (col_key, _train_xgb_cox(Wa[M[col_key]].to_numpy(), T, E, seed=sd, max_depth=d, rounds=rd, mcw=8, l2=8.0, nthread=self.nthread))
            for col_key, sd, d, rd in (("core", 31, 2, 340), ("nosched", 47, 2, 400), ("nosched", 89, 3, 245), ("core", 97, 1, 540))
        ]
        self.xgb_clin = _train_xgb_cox(Wa[M["clinical"]].to_numpy(), T, E, seed=57, max_depth=2, rounds=300, mcw=5, l2=5.0, nthread=self.nthread)

        # --- Family 2: MultiViewTrio ---
        self.trio_cols = {}
        self.trio_m = {}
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

        # --- Family 3: Clinical Cox / Horizon / 3-View Early-Weighted SurvivalPFN v0.1 ---
        self.sc_clin = FlagScaler(Wa[M["clinical"]])
        Zcla = self.sc_clin(Wa[M["clinical"]])
        self.w_cox_clin = fit_line_cox(Zcla, T, E, l2=0.15, norm_by="n")
        self.w_opp_clin = fit_line_cox(Zcla, T, E, l2=0.25, by_opponents=True)
        self.w_pairs_clin = fit_line_pairs(Zcla, T, E, l2=0.30, balance=True)
        self.by_year = ByDayModel(YEARS4, kind="hist").fit(Wa[M["clinical"]].to_numpy(), T, E)

        self.spfn_zlm = self.spfn_zne = self.spfn_rlm = None
        if self.spfn_ckpt is not None:
            import torch
            if self.spfn_pkg_dir and str(self.spfn_pkg_dir) not in sys.path:
                sys.path.insert(0, str(self.spfn_pkg_dir))
            from survivalpfn.survival_estimator import SurvivalEstimator
            t_sh = np.maximum(T.astype(np.float32) - 99.0, 0.5)
            e_f = E.astype(np.float32)
            self.ps_lm = ProbitScale(La)
            self.ps_ne = ProbitScale(La[self.lm_noeq])
            torch.manual_seed(19)
            self.spfn_zlm = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(self.ps_lm(La).astype(np.float32)), T=t_sh, delta=e_f)
            self.spfn_zne = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(self.ps_ne(La[self.lm_noeq]).astype(np.float32)), T=t_sh, delta=e_f)
            self.spfn_rlm = SurvivalEstimator(device=self.spfn_device, model_path=str(self.spfn_ckpt)).fit(
                X=np.ascontiguousarray(La.to_numpy(dtype=np.float32)), T=t_sh, delta=e_f)

        # --- Family 4: Extended 8-Model RKHS PhysioProbit (with OmitView at inference!) ---
        self.ps_phys = ProbitScale(Pa)
        Zpa = self.ps_phys(Pa)
        self.kr_p2_log = ExtendedKernelRanker("poly2", 0.3, 0.015, loss="pair", gap_pow=0.0, mode="logistic").fit(Zpa, T, E)
        self.kr_p2_gap = ExtendedKernelRanker("poly2", 0.3, 0.020, loss="pair", gap_pow=1.0, mode="probit").fit(Zpa, T, E)
        self.kr_p3_cox = ExtendedKernelRanker("poly3", 0.5, 0.020, loss="cox").fit(Zpa, T, E)
        self.kr_rbf_cox = ExtendedKernelRanker("rbf", 0.2, 0.004, loss="cox").fit(Zpa, T, E)
        self.kr_lap_cox = ExtendedKernelRanker("lap", 0.25, 0.008, loss="cox").fit(Zpa, T, E)
        self.kr_add_pair = ExtendedKernelRanker("add", 0.5, 0.015, loss="pair", gap_pow=0.0, mode="logistic").fit(Zpa, T, E)
        self.w_opp_phys = fit_line_cox(Zpa, T, E, l2=0.40, by_opponents=True)
        self.cont_p = [i for i, c in enumerate(self.phys_cols) if Pa[c].nunique() > 5]
        self.sp_tr = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        Spa = self.sp_tr.fit_transform(Zpa[:, self.cont_p])
        self.sp_mu = Spa.mean(axis=0)
        self.sp_sd = np.where(Spa.std(axis=0) > 1e-6, Spa.std(axis=0), 1.0)
        Zspa = np.hstack([Zpa, (Spa - self.sp_mu) / self.sp_sd])
        self.w_spline_phys = fit_line_pairs(Zspa, T, E, l2=0.80, mode="probit", gap_pow=1.0)

        # --- Family 5: 10-Fold BaggedIntervalHazard (with OmitView at inference!) ---
        self.hazard = BaggedIntervalHazard(n_bag_folds=self.hazard_folds, nthread=self.nthread).fit(Pa.to_numpy(float), T, E)

        # --- Family 6: Trial-Eligible Subset Specialist (ECOG<=1, StageIV, complete CRF) ---
        ecog_tab = ttabs.get("ECOG", pd.DataFrame(columns=["USUBJID", "ECOGDAY", "ECOG"]))
        if len(ecog_tab):
            ecog0 = ecog_tab.sort_values(["USUBJID", "ECOGDAY"]).groupby("USUBJID").ECOG.first().reindex(tr.USUBJID).to_numpy()
        else:
            ecog0 = np.zeros(len(tr))
        tl_mask = (
            (np.nan_to_num(ecog0, nan=0.0) <= 1.0) &
            (tr.STAGEBSL.to_numpy() == 8) &
            tr.RECSTATUS2.notna().to_numpy() &
            tr.HISTGRAD.replace(99, np.nan).notna().to_numpy()
        )
        if tl_mask.sum() < 200:
            tl_mask = np.ones(len(tr), dtype=bool)
        tl_idx = np.flatnonzero(tl_mask)
        self.ps_tl = ProbitScale(Pa.iloc[tl_idx])
        Z_tl = self.ps_tl(Pa.iloc[tl_idx])
        self.tl_p2 = ExtendedKernelRanker("poly2", 0.3, 0.020, loss="pair", gap_pow=0.5, mode="probit").fit(Z_tl, T[tl_idx], E[tl_idx])
        self.tl_rbf = ExtendedKernelRanker("rbf", 0.2, 0.006, loss="cox").fit(Z_tl, T[tl_idx], E[tl_idx])
        self.tl_add = ExtendedKernelRanker("add", 0.5, 0.020, loss="pair", gap_pow=0.0, mode="logistic").fit(Z_tl, T[tl_idx], E[tl_idx])

        # --- Family 7: DomainPair (CoxRidge + ETMart on clean median-filled clinical-physio core) ---
        self.dom_cols = [c for c in self.phys_cols if not c.startswith(("v_", "g_", "q_")) or
                         c.startswith(("e_", "v_wpct", "v_BMI", "v_FUSED_SHOCK", "q_GLOBAL_RESERVE"))]
        self.med_dom = Pa[self.dom_cols].median().fillna(0.0)
        self.sc_dom = FlagScaler(Pa[self.dom_cols].fillna(self.med_dom))
        Zda = self.sc_dom(Pa[self.dom_cols].fillna(self.med_dom))
        self.w_dom_cox = fit_line_cox(Zda, T, E, l2=0.30, norm_by="n")
        self.et_dom = ExtraTreesRegressor(500, min_samples_leaf=16, max_features=0.30, n_jobs=self.nthread, random_state=0).fit(Zda, y_mart)

        # --- Family 8: Jackknife RMST + Median-Filled 7h IPCW CatBoost ---
        self.rmst = RMSTHead(nthread=self.nthread).fit(Zpa, T, E)
        self.med_cl = Wa[M["clinical"]].median().fillna(0.0)
        self.cb7_cl = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(
            Wa[M["clinical"]].fillna(self.med_cl).to_numpy(float), T, E
        )
        self.cb7_ph = ByDayModel(WEEKS7, kind="cat", seeds=(0, 1, 2), nthread=self.nthread).fit(Zpa, T, E)
        return self

    def _pred_probit_one(self, Pb_df):
        Z = self.ps_phys(Pb_df)
        Sp = self.sp_tr.transform(Z[:, self.cont_p])
        Zsp = np.hstack([Z, (Sp - self.sp_mu) / self.sp_sd])
        return probit_blend(
            [
                self.kr_p2_log.predict(Z), self.kr_p2_gap.predict(Z), self.kr_p3_cox.predict(Z),
                self.kr_rbf_cox.predict(Z), self.kr_lap_cox.predict(Z), self.kr_add_pair.predict(Z),
                Zsp @ self.w_spline_phys, Z @ self.w_opp_phys,
            ],
            [0.18, 0.16, 0.10, 0.12, 0.10, 0.14, 0.10, 0.10],
        )

    def predict_study(self, te_sub, tabs_sub, study):
        """Predict all v9 families + probit-space domain-routed rank for one STUDYTYPE batch."""
        M = self.M
        ctabs = _clean_tabs(tabs_sub)
        Vb = make_features_v8(te_sub, tabs_sub)
        Wb = Vb["wide"].reindex(columns=self.wide_cols)
        Pb = Vb["physio"].reindex(columns=self.phys_cols)
        Lb = Vb["landmark"].reindex(columns=self.lm_cols)
        Tb = {k: Vb["trio"][k].reindex(columns=self.trio_raw_cols[k]) for k in self.trio_raw_cols}

        # Safe unsupervised within-study quantile alignment on trial when batch has >= 30 patients
        if study == "trial" and len(te_sub) >= 30:
            Wb_use = quantile_align_test(self.Wa_cnt_ref, Wb, self.count_cols, min_rows=30)
            Pb_use = quantile_align_test(self.Pa_vis_ref, Pb, self.shift_phys_cols, min_rows=30)
        else:
            Wb_use, Pb_use = Wb, Pb

        # Build the 4 Omitted-Visit-Table views ([full, no_VS, no_ECG, no_QS1, no_QS2]) once cleanly
        P_omits, L_omits = [Pb_use], [Lb]
        for drop_k in ("VS", "ECG", "QS1", "QS2"):
            t_om = {**ctabs, drop_k: ctabs[drop_k].iloc[:0]}
            W_om = _build_wide(te_sub, t_om)
            P_om = _build_physio(te_sub, t_om, W_om).reindex(columns=self.phys_cols)
            if study == "trial" and len(te_sub) >= 30:
                P_om = quantile_align_test(self.Pa_vis_ref, P_om, self.shift_phys_cols, min_rows=30)
            P_omits.append(P_om)
            L_omits.append(_build_landmark(te_sub, t_om, P_om).reindex(columns=self.lm_cols))

        # 1. WideClinical
        Zcb = self.sc_core(Wb_use[M["core"]])
        r_cox = rank01(Zcb @ self.w_cox_core)
        r_et0 = rank01(self.et_core0.predict(Zcb))
        r_et1 = rank01(self.et_core1.predict(Zcb))
        r_xgb0 = rank01(self.xgb_nos0.predict(xgb.DMatrix(Wb_use[M["nosched"]].to_numpy()), output_margin=True))
        r_xbag = np.mean([rank01(m.predict(xgb.DMatrix(Wb_use[M[ck]].to_numpy()), output_margin=True)) for ck, m in self.xgb_bag], axis=0)
        r_xclin = rank01(self.xgb_clin.predict(xgb.DMatrix(Wb_use[M["clinical"]].to_numpy()), output_margin=True))
        fc_base = (r_cox + r_xgb0 + r_et0) / 3.0
        fc_dom = 0.23 * r_cox + 0.47 * (0.25 * r_xgb0 + 0.75 * r_xbag) + 0.30 * (0.55 * r_et0 + 0.45 * r_et1)
        fam_wide = rank01(0.78 * (0.65 * fc_base + 0.35 * fc_dom) + 0.22 * r_xclin)

        # 2. MultiViewTrio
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

        # 3. 3-View Early-Weighted SurvivalPFN v0.1 + OmitView (BOTH studies!) & Day100
        Zclb = self.sc_clin(Wb_use[M["clinical"]])
        r_cox_cl = rank01(Zclb @ self.w_cox_clin)
        r_opp_cl = rank01(Zclb @ self.w_opp_clin)
        if self.spfn_zlm is not None:
            s_zlm_omit = probit_blend([_spfn_early_risk(self.spfn_zlm, self.ps_lm(Lo)) for Lo in L_omits], OMIT_WEIGHTS)
            s_zne = _spfn_early_risk(self.spfn_zne, self.ps_ne(Lb[self.lm_noeq]))
            s_rlm = _spfn_early_risk(self.spfn_rlm, Lb.to_numpy(dtype=np.float32))
            fam_spfn = probit_blend([s_zlm_omit, s_zne, s_rlm], [0.45, 0.30, 0.25])
        else:
            fam_spfn = rank01(0.65 * r_cox_cl + 0.35 * r_opp_cl)

        if study == "trial":
            t_cox = probit_blend([r_cox_cl, r_opp_cl], [0.65, 0.35])
            fam_day100 = probit_blend([probit_blend([fam_wide, t_cox], [0.65, 0.35]), fam_spfn], [0.65, 0.35])
        else:
            r_by_yr = rank01(self.by_year.predict(Wb_use[M["clinical"]].to_numpy()))
            fam_day100 = probit_blend([fam_wide, r_by_yr], [0.65, 0.35])

        # 4. Extended PhysioProbit + OmitView
        fam_probit = probit_blend([self._pred_probit_one(Po) for Po in P_omits], OMIT_WEIGHTS)

        # 5. 10-Fold BaggedIntervalHazard + OmitView
        fam_hazard = probit_blend([self.hazard.predict(Po.to_numpy(float)) for Po in P_omits], OMIT_WEIGHTS)

        # 6. Trial-Eligible Subset Specialist (with OmitView)
        def _pred_tl(Po):
            Zt = self.ps_tl(Po)
            return probit_blend([self.tl_p2.predict(Zt), self.tl_rbf.predict(Zt), self.tl_add.predict(Zt)], [0.40, 0.30, 0.30])
        fam_tl = probit_blend([_pred_tl(Po) for Po in P_omits], OMIT_WEIGHTS)

        # 7. DomainPair
        Zdb = self.sc_dom(Pb_use[self.dom_cols].fillna(self.med_dom))
        fam_dom = probit_blend([Zdb @ self.w_dom_cox, self.et_dom.predict(Zdb)], [0.50, 0.50])

        # 8. RMST + Median-Filled 7h CatBoost + Balanced Pairs
        Zpb = self.ps_phys(Pb_use)
        fam_rmst = self.rmst.predict(Zpb)
        r_pairs_cl = rank01(Zclb @ self.w_pairs_clin)
        r_cb7_cl = rank01(self.cb7_cl.predict(Wb_use[M["clinical"]].fillna(self.med_cl).to_numpy(float)))
        r_cb7_ph = rank01(self.cb7_ph.predict(Zpb))

        if study == "trial":
            fam_comp = probit_blend([r_opp_cl, r_pairs_cl, r_cb7_cl], [0.35, 0.35, 0.30])
            fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, probit=fam_probit,
                        hazard=fam_hazard, tl=fam_tl, dom=fam_dom, rmst=fam_rmst, comp=fam_comp)
            weights = dict(wide=0.33, trio=0.19, day100=0.22, probit=0.10, hazard=0.05, tl=0.05, dom=0.02, rmst=0.02, comp=0.02)
        else:
            fam_comp = probit_blend([r_cb7_ph, r_pairs_cl], [0.65, 0.35])
            fams = dict(wide=fam_wide, trio=fam_trio, day100=fam_day100, spfn=fam_spfn, probit=fam_probit,
                        hazard=fam_hazard, dom=fam_dom, rmst=fam_rmst, comp=fam_comp)
            weights = dict(wide=0.28, trio=0.19, day100=0.12, spfn=0.11, probit=0.14, hazard=0.07, dom=0.03, rmst=0.03, comp=0.03)

        final = probit_blend([fams[k] for k in weights], [weights[k] for k in weights])
        return final, {**fams, "spfn": fam_spfn}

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
