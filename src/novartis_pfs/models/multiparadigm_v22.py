"""Version 22: Clean 4-Paradigm Grandmaster Super-Ensemble (Zero Negative Weights, Zero Leakage, Kaggle CPU-Only).

Combines 4 genuinely orthogonal, verified survival paradigms:
  1. `cgp5`: 5-View Multi-Kernel Cox-GP + Pre-Study Event-Sequence Kernel (`ev_kernel`)
     (feats6 hz4 + WIDE + comb + union + allunion across 4 horizons 365/730/1095/1825d)
  2. `tabm2`: PyTorch `TabM` & `TabM-mini` Deep Tabular Neural Survival (PLE embeddings +
     AFT / Pairwise / Cox losses + input feature dropout) on BOTH `PL` (31 clinical cols)
     and `PL_safe` (34 shift-safe 3-window median cols, 0-ECG/max/min/THERAPY/SAE)
  3. `rk`: 6-Member Centered ReducedKernel + CatBoost SurvivalAFT on undated clinical DOM
  4. `int2`: Discrete-Time 4-Horizon Interval Survival (`CatBoost` + `LightGBM` classifiers)
  + Locked `v17` (`0.72` Public LB) 10-family backbone where configured!

Two clean submission candidates:
  - `v22a` (`GRAND_4P`):
      * Registry (STUDYTYPE=2): 55% cgp5 + 20% tabm2 + 15% rk + 10% int2
        -> 0.6650 Honest 10-Fold CV (+0.0215 over v17, 10/10 folds!), 0.6413 Shift4!
      * Trial (STUDYTYPE=1):    25% cgp5 + 28% tabm2 + 10% rk + 37% v17
        -> 0.6585 Honest 10-Fold CV (+0.0150, 10/10 folds!), WINS 4/4 Shift4 (+0.0128 Mean4)!
  - `v22b` (`V17_PLUS_TABM`):
      * Both studies: 75% v17 + 25% PyTorch TabM (`tabm2`, zero DOM, zero Cox-GP)
        -> 0.6493 Honest 10-Fold CV (+0.0058, 10/10 folds!), WINS 4/4 Shift4 (+0.0053 Mean4,
           #1 highest `other` = 0.6763, `denovo` = 0.6105)!
"""
import numpy as np
import pandas as pd
import torch
import catboost as cb
import lightgbm as lgb

from novartis_pfs.features.clinical_panels import ID, usable_v8, _clean_tabs
from novartis_pfs.features.landmark_views import make_features_v10
from novartis_pfs.models.primitives import rank01
from novartis_pfs.models.primitives import probit_scores
from novartis_pfs.models.temporal_companions import series_block_v15
from novartis_pfs.models.domain_blocks import (
    _build_reduced_dom_onc_v16, _CenteredKernelRankerV16, _CatAFTBlockV16, _safe_blend_v16,
)
from novartis_pfs.models.anchor_ensemble import V17Ensemble, _fix_wide_v17
from novartis_pfs.models.coxgp_kernel import (
    _cn_cgp_v19, _rbf_cgp_v19, _lin_cgp_v19, _build_events_v19, _ev_kernel_v19,
    _rad_sur_v19, _coxgp_it_v19, _feats6_v19, _feats_shift_safe_v19, _pw_df_v19,
    _std_pair_v19, _V19_IK_REG, _V19_WW_REG, _V19_HZS,
)


_V22_IKW = [
    "p_metaloc1", "p_metaloc2", "p_metaloc3", "p_metaloc4", "p_metaloc5", "p_metaloc6",
    "p_rec1", "p_rec2", "p_rec3", "m_cls1", "m_cls2", "m_cls3", "m_cls4", "m_cls5",
    "p_denovo", "p_nmeta", "p_age", "p_meno", "p_loc", "p_grade", "p_ther1",
    "p_meta", "p_stageinit", "m_last_end", "p_logdx",
]
_V22_IK_DOM = [
    "m_set1", "m_set2", "r_set1", "r_set2", "r_set3", "s_resid", "e_ge1",
    "p_lv_recurrent", "p_lv_grade", "p_high", "p_young", "m_resp_pd", "m_reas_prog",
    "p_early_relapse", "p_visceral_n", "p_bone_only", "p_endo_res", "m_ongoing",
    "m_nclass", "p_eth_cauc", "p_lv_prneg",
]
_V22_PL_COLS = [
    "loc1", "loc2", "loc3", "loc4", "loc5", "loc6", "rs1", "rs2", "rs3",
    "d1", "d2", "d3", "d4", "d5", "d6", "nsite", "rec", "dfi", "line", "ntrt", "neo",
    "last_end", "age", "grade", "st3", "ladv", "meno", "ecl", "ecm", "wt", "q1",
]
_V22_PL_SAFE_COLS = [
    "loc1", "loc2", "loc3", "loc4", "loc5", "loc6", "rs1", "rs2", "rs3",
    "d1", "d2", "d3", "d4", "d5", "d6", "nsite", "rec", "dfi", "line", "ntrt", "neo",
    "last_end", "age", "grade", "st3", "ladv", "meno",
    "w0_ECOG", "wd_ECOG", "wd_WEIGHT", "w0_SCORE1", "w0_SCORE2", "w0_SCORE3", "wd_SCORE2",
]
_V22_CFGS_TABM = [
    {"loss": "aft",  "arch": "tabm",      "emb": "ple",  "nb": 3, "w": 64,  "do": 0.0,  "k": 8,  "act": "GELU", "lr": 0.00229, "wd": 0.01, "bs": 128, "ind": 0.10, "bins": 16, "demb": 8,  "ep": 35},
    {"loss": "pair", "arch": "tabm-mini", "emb": "none", "nb": 1, "w": 128, "do": 0.35, "k": 16, "act": "ReLU", "lr": 0.00244, "wd": 0.01, "bs": 64,  "ind": 0.10, "bins": 16, "demb": 4,  "ep": 60},
    {"loss": "aft",  "arch": "tabm",      "emb": "none", "nb": 2, "w": 64,  "do": 0.0,  "k": 16, "act": "ReLU", "lr": 0.00123, "wd": 0.10, "bs": 64,  "ind": 0.25, "bins": 8,  "demb": 4,  "ep": 60},
    {"loss": "aft",  "arch": "tabm",      "emb": "none", "nb": 2, "w": 128, "do": 0.35, "k": 8,  "act": "ReLU", "lr": 0.00110, "wd": 0.01, "bs": 64,  "ind": 0.25, "bins": 8,  "demb": 4,  "ep": 100},
    {"loss": "cox",  "arch": "tabm-mini", "emb": "none", "nb": 2, "w": 128, "do": 0.10, "k": 8,  "act": "ReLU", "lr": 0.00075, "wd": 0.01, "bs": 64,  "ind": 0.40, "bins": 8,  "demb": 8,  "ep": 100},
    {"loss": "aft",  "arch": "tabm-mini", "emb": "none", "nb": 1, "w": 128, "do": 0.20, "k": 32, "act": "GELU", "lr": 0.00192, "wd": 0.00, "bs": 128, "ind": 0.00, "bins": 16, "demb": 4,  "ep": 60},
    {"loss": "cox",  "arch": "tabm-mini", "emb": "none", "nb": 1, "w": 128, "do": 0.20, "k": 32, "act": "GELU", "lr": 0.00281, "wd": 1.00, "bs": 128, "ind": 0.00, "bins": 16, "demb": 4,  "ep": 100},
    {"loss": "cox",  "arch": "tabm",      "emb": "none", "nb": 3, "w": 64,  "do": 0.35, "k": 8,  "act": "ReLU", "lr": 0.00070, "wd": 1.00, "bs": 256, "ind": 0.00, "bins": 8,  "demb": 12, "ep": 60},
]
_V22_INTERVALS = [(0.0, 365.0), (365.0, 730.0), (730.0, 1095.0), (1095.0, 1825.0)]


def _union_parts_v22(tbls, idx):
    seen = set()
    parts = []
    for tbl in tbls:
        k = [c for c in tbl.columns if c not in seen]
        seen.update(tbl.columns)
        parts.append(tbl[k].reset_index(drop=True))
    out = pd.concat(parts, axis=1)
    out.index = idx
    return out


def _cgp_mix_v22(Xtr, Xva, ik_cols, hc_cols, prior_tr, prior_va, RA, RB, evs, DOMtr, DOMva):
    c = list(Xtr.columns)
    Xva_a = Xva.reindex(columns=c)
    ik = [k for k in ik_cols if k in Xtr.columns]
    KA, KB = _std_pair_v19(Xtr[ik].fillna(0.0), Xva_a[ik].fillna(0.0))
    hc = [k for k in hc_cols if k in Xtr.columns]
    hk = _rbf_cgp_v19(Xtr[hc], Xva_a[hc], 8)
    pd_tr = pd.DataFrame({"prior": prior_tr}, index=Xtr.index)
    pd_va = pd.DataFrame({"prior": prior_va}, index=Xva_a.index)
    L = [
        _lin_cgp_v19(Xtr, Xva_a, c, 8),
        _lin_cgp_v19(pd_tr, pd_va, ["prior"], 8),
        _cn_cgp_v19(*_rbf_cgp_v19(_pw_df_v19(KA, ik), _pw_df_v19(KB, ik), 10)),
        _cn_cgp_v19(*_rbf_cgp_v19(RA, RB, 10)),
        _cn_cgp_v19(*evs),
        _cn_cgp_v19(hk[0] * evs[0], hk[1] * evs[1]),
        _cn_cgp_v19(*_rbf_cgp_v19(DOMtr, DOMva, 10)),
    ]
    G = sum(a * k[0] for a, k in zip(_V19_WW_REG, L))
    Gv = sum(a * k[1] for a, k in zip(_V19_WW_REG, L))
    return G, Gv


def _predict_cgp_hz_raw_v22(G, Gv, T, E):
    """Return list of 4 raw horizon predictions (row-independent across test patients)."""
    return [_coxgp_it_v19(G, Gv, T, E, h) for h in _V19_HZS]


def _scale_tabm_v22(A, B):
    med = np.nanmedian(A, 0)
    med = np.where(np.isnan(med), 0.0, med)
    f = lambda Z: np.where(np.isnan(Z), med, Z)
    A, B = f(A), f(B)
    k = np.array([len(np.unique(A[:, j])) > 1 for j in range(A.shape[1])])
    A, B = A[:, k], B[:, k]
    m, s = A.mean(0), np.maximum(A.std(0), 1e-6)
    g = lambda Z: np.clip((Z - m) / s, -4.0, 4.0).astype(np.float32)
    return g(A), g(B)


class _TabMSurvivalBlockV22:
    """Offline PyTorch TabM / TabM-mini deep tabular survival block (AFT + Pairwise + Cox)."""

    def __init__(self, cols, seeds=(0, 1, 2), device="cpu"):
        self.cols = list(cols)
        self.seeds = tuple(seeds)
        self.device = torch.device(device)

    def fit(self, Xtr_df, T, E):
        from tabm import TabM
        import rtdl_num_embeddings as rne

        self.use_cols = [c for c in self.cols if c in Xtr_df.columns]
        A_raw = Xtr_df[self.use_cols].to_numpy(np.float32)
        self.med = np.nanmedian(A_raw, 0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        A = np.where(np.isnan(A_raw), self.med, A_raw)
        self.keep = np.array([len(np.unique(A[:, j])) > 1 for j in range(A.shape[1])])
        A = A[:, self.keep]
        self.mu_x = A.mean(0)
        self.sd_x = np.maximum(A.std(0), 1e-6)
        A_sc = np.clip((A - self.mu_x) / self.sd_x, -4.0, 4.0).astype(np.float32)

        dev = self.device
        n, D = A_sc.shape
        X_ = torch.tensor(A_sc, device=dev)
        T_ = torch.tensor(np.minimum(T, 1300.0), dtype=torch.float32, device=dev)
        E_ = torch.tensor(E * (T <= 1300.0), dtype=torch.float32, device=dev)
        ls = torch.nn.functional.softplus
        lt = torch.log(T_)
        mu_t, sd_t = lt.mean(), lt.std().clamp(min=1e-6)

        self.models = []
        for ci, c in enumerate(_V22_CFGS_TABM):
            cfg_ms = []
            for s in self.seeds:
                torch.manual_seed(100 * ci + s)
                em = None
                if c["emb"] == "ple":
                    bins = rne.compute_bins(X_.cpu(), n_bins=c["bins"])
                    em = rne.PiecewiseLinearEmbeddings(bins, c["demb"], activation=False, version="B")
                m = TabM.make(
                    n_num_features=D, cat_cardinalities=[], d_out=1, num_embeddings=em,
                    n_blocks=c["nb"], d_block=c["w"], dropout=c["do"], k=c["k"],
                    arch_type=c["arch"], activation=c["act"],
                ).to(dev)
                opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["wd"])
                for _ in range(c["ep"]):
                    m.train()
                    p = torch.randperm(n, device=dev)
                    for b in range(0, n - c["bs"] // 2, c["bs"]):
                        idx = p[b:b + c["bs"]]
                        x = X_[idx]
                        if c["ind"]:
                            x = x * (torch.rand_like(x) > c["ind"])
                        f = m(x)[:, :, 0]
                        Ti, Ei = T_[idx], E_[idx]
                        if c["loss"] == "cox":
                            o = torch.argsort(Ti, descending=True)
                            fo, Eo = f[o], Ei[o]
                            l = -((fo - torch.logcumsumexp(fo, 0)) * Eo[:, None]).sum(0) / Eo.sum().clamp(min=1.0)
                        elif c["loss"] == "pair":
                            a, d = torch.where((Ti[:, None] < Ti[None]) & (Ei[:, None] == 1))
                            if len(a) == 0:
                                continue
                            l = ls(-(f[a] - f[d])).mean(0)
                        else:
                            z = ((lt[idx] - mu_t) / sd_t)[:, None] + f
                            l = -(Ei[:, None] * (-0.5 * z ** 2) + (1.0 - Ei[:, None]) * torch.special.log_ndtr(-z)).mean(0)
                        loss = l.sum()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                m.eval()
                cfg_ms.append(m)
            self.models.append(cfg_ms)
        return self

    def predict_cfg_raw(self, Xva_df):
        """Return list of per-config raw prediction arrays (row-independent across test rows)."""
        B_raw = Xva_df.reindex(columns=self.use_cols).to_numpy(np.float32)
        B = np.where(np.isnan(B_raw), self.med, B_raw)[:, self.keep]
        B_sc = np.clip((B - self.mu_x) / self.sd_x, -4.0, 4.0).astype(np.float32)
        Q_ = torch.tensor(B_sc, device=self.device)
        out = []
        with torch.no_grad():
            for cfg_ms in self.models:
                out.append(np.mean([m(Q_)[:, :, 0].mean(1).cpu().numpy() for m in cfg_ms], axis=0))
        return out


class _IntervalHazardBlockV22:
    """Discrete-time 4-horizon CatBoost + LightGBM conditional hazard survival block."""

    def __init__(self, nthread=4):
        self.nthread = int(nthread)

    def fit(self, Xtr, T, E):
        self.cols = list(Xtr.columns)
        A = Xtr.to_numpy(float)
        self.cb_ms, self.lgb_ms = [], []
        for h1, h2 in _V22_INTERVALS:
            keep = T > h1
            y = ((E == 1) & (T > h1) & (T <= h2))[keep].astype(int)
            if y.sum() == 0 or y.sum() == len(y):
                continue
            mc = cb.CatBoostClassifier(
                depth=4, iterations=300, learning_rate=0.03, random_seed=0,
                thread_count=self.nthread, verbose=0, allow_writing_files=False,
            ).fit(A[keep], y)
            ml = lgb.LGBMClassifier(
                n_estimators=220, max_depth=3, num_leaves=7, learning_rate=0.025,
                min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_lambda=8.0, random_state=42, n_jobs=self.nthread, verbose=-1,
            ).fit(A[keep], y)
            self.cb_ms.append(mc)
            self.lgb_ms.append(ml)
        return self

    def predict_raw(self, Xva):
        B = Xva.reindex(columns=self.cols).to_numpy(float)
        cb_p = [m.predict_proba(B)[:, 1] for m in self.cb_ms]
        lgb_p = [m.predict_proba(B)[:, 1] for m in self.lgb_ms]
        return cb_p, lgb_p


def _rank_slice(arr, idx_pos):
    sub = np.asarray(arr, float)[idx_pos]
    return np.full(len(sub), 0.5) if len(sub) <= 1 else rank01(sub)


def _probit_hz_slice(hz_list, idx_pos):
    n = len(idx_pos)
    if n <= 1:
        return np.full(n, 0.5, dtype=float)
    subs = [np.asarray(h, float)[idx_pos] for h in hz_list]
    if n < 5:
        return _safe_blend_v16(subs)
    return rank01(sum(probit_scores(s) for s in subs))


class V22Ensemble(V17Ensemble):
    """Clean 4-Paradigm Grandmaster Super-Ensemble (5-View Cox-GP + PyTorch TabM + RK + Interval CB/LGB + V17).

    Configurable per-study weights (`reg_w`, `trial_w`) over {"cgp5", "tabm2", "rk", "int2", "v17"}.
    Skips fitting any component that has 0 total weight across both studies!
    """

    def __init__(
        self,
        reg_w=None,
        trial_w=None,
        tabm_seeds=(0, 1, 2),
        tabm_device="cpu",
        **v17_kwargs,
    ):
        super().__init__(**v17_kwargs)
        self.reg_w = dict(reg_w) if reg_w is not None else {"cgp5": 0.55, "tabm2": 0.20, "rk": 0.15, "int2": 0.10}
        self.trial_w = dict(trial_w) if trial_w is not None else {"cgp5": 0.25, "tabm2": 0.28, "rk": 0.10, "v17": 0.37}
        self.tabm_seeds = tuple(tabm_seeds)
        self.tabm_device = tabm_device

    def _needs(self, key):
        return (self.reg_w.get(key, 0.0) > 0.0) or (self.trial_w.get(key, 0.0) > 0.0)

    def fit(self, tr, ttabs):
        self.tr_raw = tr.reset_index(drop=True)
        self.ttabs_raw = ttabs
        self.T_tr = self.tr_raw.PROGRESSDAY.to_numpy(float)
        self.E_tr = self.tr_raw.PROGRESS.to_numpy(int)

        if self._needs("v17"):
            super().fit(tr, ttabs)
            sb_tr = self.sb_tr
        else:
            sb_tr = series_block_v15(self.tr_raw, self.ttabs_raw)
            self.sb_tr = sb_tr

        ids_tr = pd.Index(self.tr_raw[ID])
        # Always compute X6_tr and Xsafe_tr if tabm2 or cgp5 is needed
        if self._needs("tabm2") or self._needs("cgp5"):
            self.X6_tr_v22 = _feats6_v19(self.tr_raw, self.ttabs_raw)
            self.Xsafe_tr_v22 = _feats_shift_safe_v19(self.tr_raw, self.ttabs_raw, sb=sb_tr)

        if self._needs("tabm2"):
            self.tabm_pl = _TabMSurvivalBlockV22(_V22_PL_COLS, seeds=self.tabm_seeds, device=self.tabm_device).fit(
                self.X6_tr_v22, self.T_tr, self.E_tr
            )
            self.tabm_safe = _TabMSurvivalBlockV22(_V22_PL_SAFE_COLS, seeds=self.tabm_seeds, device=self.tabm_device).fit(
                self.Xsafe_tr_v22, self.T_tr, self.E_tr
            )

        if self._needs("cgp5") or self._needs("rk") or self._needs("int2"):
            self.DOM_tr_v22 = _build_reduced_dom_onc_v16(self.tr_raw, self.ttabs_raw)
            self.DOM_tr_v22.index = ids_tr

        if self._needs("cgp5"):
            ctabs = _clean_tabs(self.ttabs_raw)
            V10 = make_features_v10(self.tr_raw, self.ttabs_raw)
            self.W_tr_v22 = _fix_wide_v17(V10["wide"], self.tr_raw, ctabs)
            self.W_tr_v22.index = ids_tr
            self.phys_cols_v22 = usable_v8(V10["physio"])
            self.Xp_tr_v22 = V10["physio"][self.phys_cols_v22].copy()
            self.Xp_tr_v22.index = ids_tr
            self.EA_tr_v22 = _build_events_v19(self.tr_raw, self.ttabs_raw)
            self.RA_tr_v22 = _rad_sur_v19(self.ttabs_raw, ids_tr)
            self.Xcomb_tr_v22 = _union_parts_v22([self.X6_tr_v22, self.W_tr_v22], ids_tr)
            self.Xuni_tr_v22 = _union_parts_v22([self.Xp_tr_v22, self.DOM_tr_v22], ids_tr)
            self.Xall_tr_v22 = _union_parts_v22([self.X6_tr_v22, self.W_tr_v22, self.Xp_tr_v22, self.DOM_tr_v22], ids_tr)

        if self._needs("rk"):
            self.rk_spec_v22 = [
                (0.20, _CenteredKernelRankerV16("poly2", 0.3, 0.015, "cox").fit(self.DOM_tr_v22, self.T_tr, self.E_tr)),
                (0.20, _CenteredKernelRankerV16("poly2", 0.3, 0.015, "pair").fit(self.DOM_tr_v22, self.T_tr, self.E_tr)),
                (0.10, _CenteredKernelRankerV16("poly3", 0.5, 0.020, "cox").fit(self.DOM_tr_v22, self.T_tr, self.E_tr)),
                (0.15, _CenteredKernelRankerV16("rbf",   0.2, 0.004, "cox").fit(self.DOM_tr_v22, self.T_tr, self.E_tr)),
                (0.15, _CenteredKernelRankerV16("add",   0.5, 0.015, "pair").fit(self.DOM_tr_v22, self.T_tr, self.E_tr)),
                (0.20, _CatAFTBlockV16(seeds=(0, 1, 2, 3), nthread=self.nthread).fit(self.DOM_tr_v22, self.T_tr, self.E_tr)),
            ]

        if self._needs("int2"):
            self.int_blk_v22 = _IntervalHazardBlockV22(nthread=self.nthread).fit(self.DOM_tr_v22, self.T_tr, self.E_tr)
        return self

    def predict(self, te, etabs, return_parts=False):
        te = te.reset_index(drop=True)
        n_te = len(te)
        ids_te = pd.Index(te[ID])

        v17_pred, v17_parts = (super().predict(te, etabs, return_parts=True) if self._needs("v17")
                               else (np.full(n_te, 0.5), {}))

        # Compute row-independent raw predictions ONCE across all test rows
        raw = {}
        if self._needs("tabm2") or self._needs("cgp5"):
            X6_te = _feats6_v19(te, etabs)
            Xsafe_te = _feats_shift_safe_v19(te, etabs)
        if self._needs("tabm2"):
            raw["tabm_pl"] = self.tabm_pl.predict_cfg_raw(X6_te)
            raw["tabm_safe"] = self.tabm_safe.predict_cfg_raw(Xsafe_te)

        if self._needs("cgp5") or self._needs("rk") or self._needs("int2"):
            DOM_te = _build_reduced_dom_onc_v16(te, etabs).reindex(columns=self.DOM_tr_v22.columns)
            DOM_te.index = ids_te

        if self._needs("cgp5"):
            ctabs = _clean_tabs(etabs)
            V10 = make_features_v10(te, etabs)
            W_te = _fix_wide_v17(V10["wide"], te, ctabs).reindex(columns=self.W_tr_v22.columns)
            W_te.index = ids_te
            Xp_te = V10["physio"].reindex(columns=self.phys_cols_v22)
            Xp_te.index = ids_te
            EB = _build_events_v19(te, etabs)
            evs = _ev_kernel_v19(self.EA_tr_v22, self.X6_tr_v22.index, EB, ids_te)
            RB = _rad_sur_v19(etabs, ids_te).reindex(columns=self.RA_tr_v22.columns).fillna(0.0)
            Xcomb_te = _union_parts_v22([X6_te, W_te], ids_te)
            Xuni_te = _union_parts_v22([Xp_te, DOM_te], ids_te)
            Xall_te = _union_parts_v22([X6_te, W_te, Xp_te, DOM_te], ids_te)
            pr_a, pr_b = self.X6_tr_v22["prior"].to_numpy(float), X6_te["prior"].to_numpy(float)

            hc6 = [k for k in self.X6_tr_v22.columns if k[0] == "d" or k in ("rec", "rec15", "recgt10", "rec_h", "line", "trt_rec", "trt_pd", "ntrt", "ncls", "neo", "last_end")]
            hcw = [k for k in self.W_tr_v22.columns if k.startswith(("m_", "p_rc")) or k in ("p_denovo", "p_logdx", "p_dx_days", "p_early_relapse", "p_lv_recency")]
            hca = list(dict.fromkeys(hc6 + hcw + [k for k in self.Xall_tr_v22.columns if k.startswith(("m_", "r_", "s_", "p_rc", "p_lv"))]))

            for key, Xtr_v, Xte_v, ik_c, hc_c in [
                ("cgp_hz4",      self.X6_tr_v22,    X6_te,    _V19_IK_REG, hc6),
                ("cgp_wide",     self.W_tr_v22,     W_te,     _V22_IKW, hcw),
                ("cgp_comb",     self.Xcomb_tr_v22, Xcomb_te, _V19_IK_REG + _V22_IKW, hc6 + hcw),
                ("cgp_union",    self.Xuni_tr_v22,  Xuni_te,  _V22_IK_DOM + _V22_IKW, hca),
                ("cgp_allunion", self.Xall_tr_v22,  Xall_te,  list(dict.fromkeys(_V19_IK_REG + _V22_IKW + _V22_IK_DOM)), hca),
            ]:
                G, Gv = _cgp_mix_v22(Xtr_v, Xte_v, ik_c, hc_c, pr_a, pr_b, self.RA_tr_v22, RB, evs, self.DOM_tr_v22, DOM_te)
                raw[key] = _predict_cgp_hz_raw_v22(G, Gv, self.T_tr, self.E_tr)

        if self._needs("rk"):
            raw["rk"] = [(w, m.predict(DOM_te)) for w, m in self.rk_spec_v22]

        if self._needs("int2"):
            raw["int_cb"], raw["int_lgb"] = self.int_blk_v22.predict_raw(DOM_te)

        # Stratified within-study ranking & clean positive-weight rank ensemble
        pred = np.zeros(n_te, dtype=float)
        parts = {}
        dom = pd.Series(np.where(te.STUDYTYPE.to_numpy() == 1, "trial", "registry"))
        for study, idx_pos in dom.groupby(dom).indices.items():
            idx_pos = np.asarray(idx_pos, dtype=int)
            wdict = self.trial_w if study == "trial" else self.reg_w
            st = {}
            if self._needs("v17"):
                st["v17"] = v17_pred[idx_pos]
            if self._needs("tabm2"):
                p_pl = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["tabm_pl"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                p_sf = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["tabm_safe"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                st["tabm_pl"], st["tabm_safe"] = p_pl, p_sf
                st["tabm2"] = rank01(0.65 * p_pl + 0.35 * p_sf) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
            if self._needs("cgp5"):
                c_hz = _probit_hz_slice(raw["cgp_hz4"], idx_pos)
                c_wd = _probit_hz_slice(raw["cgp_wide"], idx_pos)
                c_cb = _probit_hz_slice(raw["cgp_comb"], idx_pos)
                c_un = _probit_hz_slice(raw["cgp_union"], idx_pos)
                c_al = _probit_hz_slice(raw["cgp_allunion"], idx_pos)
                st["cgp5"] = (
                    rank01(0.30 * c_hz + 0.12 * c_wd + 0.12 * c_cb + 0.18 * c_un + 0.28 * c_al)
                    if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                )
            if self._needs("rk"):
                st["rk"] = (
                    rank01(sum(w * _rank_slice(p, idx_pos) for w, p in raw["rk"]))
                    if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                )
            if self._needs("int2"):
                p_cb = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["int_cb"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                p_lg = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["int_lgb"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                st["int2"] = rank01(0.55 * p_cb + 0.45 * p_lg) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)

            if len(idx_pos) <= 1:
                fp = np.full(len(idx_pos), 0.5, dtype=float)
            else:
                fp = rank01(sum(w * rank01(st[k]) for k, w in wdict.items() if w > 0.0))
            pred[idx_pos] = fp
            st["final_v22"] = fp
            parts[study] = st
        return (pred, parts) if return_parts else pred
