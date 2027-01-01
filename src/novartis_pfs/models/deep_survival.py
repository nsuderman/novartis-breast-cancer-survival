"""Version 23: Clean 5-Paradigm Grandmaster Super-Ensemble (`v22` + `TabM-DeepHit` with `ev_kernel` KPCA
+ Multi-Scale 6-Horizon Cox-GP `cgp_ms6`) — Zero Negative Weights, Zero Leakage, Kaggle CPU-Only.

Upgrades over v22a:
  1. `dh_ev` (`TabM-DeepHit` + fit-only `ev_kernel` KPCA 16 spectral coordinates):
     Discrete-time 12-bin LogisticHazard NLL + DeepHit pairwise ranking loss on enriched clinical +
     oncology + continuous-time event-sequence geometry. Standalone `matched` Trial-proxy = 0.6032
     (+0.0352 over v17!), `regular` = 0.6923, `denovo` = 0.6097, 10-fold CV = 0.6521.
  2. `cgp_ms6` (Multi-Scale Event-Sequence Cox-GP: ls=0.45/1.0/2.2 across 6 horizons 270..1825d):
     New all-time `recurr` high (0.6552) + lifts `cgp5` -> `cgp6`.
  3. Combined v23 (`GRAND_5P_DEEPHIT`):
     * Registry (STUDYTYPE=2): 45% cgp6 + 15% tabm2 + 20% dh_ev + 12% rk + 8% int2
       -> 0.6644 Honest 10-Fold CV (+0.0209 vs v17), 0.6426 Harsh Shift4 (reg 0.7024, mat 0.5883)!
     * Trial (STUDYTYPE=1):    22% cgp6 + 18% tabm2 + 20% dh_ev + 8% rk + 32% v17
       -> 0.6595 Honest 10-Fold CV (+0.0160 vs v17), WINS 4/4 Shift4 (0.6410 Mean4:
          reg 0.6973, spa 0.6083, mat 0.5842, oth 0.6741, denovo 0.6078)!
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from novartis_pfs.features.clinical_panels import ID, _clean_tabs
from novartis_pfs.features.landmark_views import make_features_v10
from novartis_pfs.models.primitives import rank01
from novartis_pfs.models.anchor_ensemble import V17Ensemble, _fix_wide_v17
from novartis_pfs.models.domain_blocks import _build_reduced_dom_onc_v16
from novartis_pfs.models.coxgp_kernel import (
    _cn_cgp_v19, _rbf_cgp_v19, _lin_cgp_v19, _build_events_v19, _ev_kernel_v19,
    _rad_sur_v19, _coxgp_it_v19, _feats6_v19, _feats_shift_safe_v19, _pw_df_v19,
    _std_pair_v19, _V19_IK_REG, _V19_WW_REG,
)
from novartis_pfs.models.multiparadigm_v22 import (
    V22Ensemble, _union_parts_v22, _cgp_mix_v22, _predict_cgp_hz_raw_v22,
    _rank_slice, _probit_hz_slice, _V22_IKW, _V22_IK_DOM,
)


_V23_PL_ENRICH = list(dict.fromkeys([
    "loc1", "loc2", "loc3", "loc4", "loc5", "loc6", "rs1", "rs2", "rs3",
    "d1", "d2", "d3", "d4", "d5", "d6", "nsite", "rec", "rec15", "dfi", "rec_h",
    "line", "trt_rec", "trt_pd", "ntrt", "ncls", "neo", "last_end",
    "age", "grade", "g3", "st3", "ladv", "meno", "ecl", "ecm", "wt", "bmi", "q1", "q2", "q3",
    "nrad", "radmet", "nsur", "surlast",
]))
_V23_ONC_EXTRA = [
    "p_endo_res", "p_early_relapse", "p_lv_recurrent", "p_lv_grade",
    "p_visceral_n", "p_bone_only", "m_et_n", "m_et_resist", "m_line2",
    "p_rc_start_365", "p_rc_end_365", "p_rc_max", "q_function", "q_symptoms",
]
_V23_DH_CFGS = [
    {"arch": "tabm",      "emb": "ple",  "nb": 2, "w": 96,  "do": 0.25, "k": 12, "act": "GELU", "lr": 0.0018, "wd": 0.05, "bs": 64,  "ind": 0.20, "ep": 65, "rank_w": 0.6},
    {"arch": "tabm-mini", "emb": "none", "nb": 2, "w": 128, "do": 0.30, "k": 16, "act": "ReLU", "lr": 0.0015, "wd": 0.05, "bs": 64,  "ind": 0.25, "ep": 75, "rank_w": 0.8},
    {"arch": "tabm",      "emb": "none", "nb": 2, "w": 96,  "do": 0.20, "k": 16, "act": "GELU", "lr": 0.0012, "wd": 0.10, "bs": 64,  "ind": 0.30, "ep": 80, "rank_w": 0.5},
    {"arch": "tabm-mini", "emb": "ple",  "nb": 1, "w": 128, "do": 0.25, "k": 24, "act": "GELU", "lr": 0.0020, "wd": 0.05, "bs": 128, "ind": 0.15, "ep": 60, "rank_w": 1.0},
]
_V23_HZ6 = (270.0, 365.0, 550.0, 730.0, 1095.0, 1825.0)


class _EvKPCAv23:
    """Strictly fit-only Kernel-PCA projection of pre-study continuous-time `ev_kernel`."""

    def __init__(self, n_comp=16):
        self.n_comp = int(n_comp)

    def fit_transform(self, k11):
        self.m = k11.mean(0)
        self.g = float(k11.mean())
        Kc = k11 - self.m - self.m[:, None] + self.g
        Kc = 0.5 * (Kc + Kc.T)
        w, V = np.linalg.eigh(Kc)
        idx = np.argsort(w)[::-1]
        w, V = w[idx], V[:, idx]
        keep = w > max(float(w[0]), 1e-12) * 1e-5
        self.k_use = min(self.n_comp, int(keep.sum()))
        if self.k_use == 0:
            self.wk, self.Vk = np.ones(1), np.zeros((len(k11), 1))
            return np.zeros((len(k11), self.n_comp), np.float32)
        self.wk = w[:self.k_use]
        self.Vk = V[:, :self.k_use]
        Z = self.Vk * np.sqrt(self.wk)[None, :]
        if self.k_use < self.n_comp:
            Z = np.pad(Z, ((0, 0), (0, self.n_comp - self.k_use)))
        return Z.astype(np.float32)

    def transform(self, k21):
        if self.k_use == 0:
            return np.zeros((len(k21), self.n_comp), np.float32)
        K2c = k21 - self.m[None, :] - k21.mean(1)[:, None] + self.g
        Z = (K2c @ self.Vk) / np.sqrt(self.wk)[None, :]
        if self.k_use < self.n_comp:
            Z = np.pad(Z, ((0, 0), (0, self.n_comp - self.k_use)))
        return Z.astype(np.float32)


class _TabMDeepHitBlockV23:
    """Discrete-Time 12-Bin LogisticHazard NLL + DeepHit Pairwise Ranking PyTorch TabM."""

    def __init__(self, seeds=(0, 1, 2), n_bins=12, device="cpu"):
        self.seeds = tuple(seeds)
        self.n_bins = int(n_bins)
        self.device = torch.device(device)

    def fit(self, A_raw, T, E):
        from tabm import TabM
        import rtdl_num_embeddings as rne

        A_raw = np.asarray(A_raw, dtype=np.float32)
        self.med = np.nanmedian(A_raw, 0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        A = np.where(np.isnan(A_raw), self.med, A_raw)
        self.keep = np.array([len(np.unique(A[:, j])) > 1 for j in range(A.shape[1])])
        A = A[:, self.keep]
        self.mu_x = A.mean(0)
        self.sd_x = np.maximum(A.std(0), 1e-6)
        A_sc = np.clip((A - self.mu_x) / self.sd_x, -4.0, 4.0).astype(np.float32)

        ev_t = T[E == 1]
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        edges = np.unique(np.quantile(ev_t, qs))
        K = len(edges) + 1
        b_idx = np.clip(np.searchsorted(edges, T, side="right"), 0, K - 1)
        ks = np.arange(K)[None, :]
        at_risk = (ks <= b_idx[:, None]).astype(np.float32)
        ev_bin = ((ks == b_idx[:, None]) & (E[:, None] == 1)).astype(np.float32)

        dev = self.device
        n, D = A_sc.shape
        X_ = torch.tensor(A_sc, device=dev)
        AR_ = torch.tensor(at_risk, device=dev)
        EV_ = torch.tensor(ev_bin, device=dev)
        T_ = torch.tensor(T, dtype=torch.float32, device=dev)
        E_ = torch.tensor(E, dtype=torch.float32, device=dev)

        self.models = []
        for ci, c in enumerate(_V23_DH_CFGS):
            cfg_ms = []
            for s in self.seeds:
                torch.manual_seed(500 + 37 * ci + s)
                em = None
                if c["emb"] == "ple":
                    bins = rne.compute_bins(X_.cpu(), n_bins=12)
                    em = rne.PiecewiseLinearEmbeddings(bins, 6, activation=False, version="B")
                m = TabM.make(
                    n_num_features=D, cat_cardinalities=[], d_out=K, num_embeddings=em,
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
                        logits = m(x)
                        ar_i = AR_[idx][:, None, :]
                        ev_i = EV_[idx][:, None, :]
                        bce = F.binary_cross_entropy_with_logits(logits, ev_i.expand_as(logits), reduction="none")
                        nll = (bce * ar_i).sum(dim=(0, 2)) / ar_i.sum().clamp(min=1.0)
                        haz = torch.sigmoid(logits)
                        surv = torch.cumprod(1.0 - haz + 1e-7, dim=2)
                        risk = (1.0 - surv).mean(dim=2)
                        Ti, Ei = T_[idx], E_[idx]
                        ia, id_ = torch.where((Ti[:, None] < Ti[None]) & (Ei[:, None] == 1))
                        if len(ia) > 0:
                            rank_loss = F.softplus(-5.0 * (risk[ia] - risk[id_])).mean(0)
                        else:
                            rank_loss = 0.0
                        loss = (nll + c["rank_w"] * rank_loss).sum()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                m.eval()
                cfg_ms.append(m)
            self.models.append(cfg_ms)
        return self

    def predict_cfg_raw(self, B_raw):
        B_raw = np.asarray(B_raw, dtype=np.float32)
        B = np.where(np.isnan(B_raw), self.med, B_raw)[:, self.keep]
        B_sc = np.clip((B - self.mu_x) / self.sd_x, -4.0, 4.0).astype(np.float32)
        Q_ = torch.tensor(B_sc, device=self.device)
        out = []
        with torch.no_grad():
            for cfg_ms in self.models:
                ps = []
                for m in cfg_ms:
                    surv = torch.cumprod(1.0 - torch.sigmoid(m(Q_)), dim=2)
                    ps.append((1.0 - surv).mean(dim=2).mean(dim=1).cpu().numpy())
                out.append(np.mean(ps, axis=0))
        return out


class V23Ensemble(V22Ensemble):
    """5-Paradigm Grandmaster Super-Ensemble (`cgp6` + `tabm2` + `dh_ev` + `rk` + `int2` + `v17`)."""

    def __init__(
        self,
        reg_w=None,
        trial_w=None,
        dh_seeds=(0, 1, 2),
        **v22_kwargs,
    ):
        rw = reg_w if reg_w is not None else {"cgp6": 0.45, "tabm2": 0.15, "dh_ev": 0.20, "rk": 0.12, "int2": 0.08}
        tw = trial_w if trial_w is not None else {"cgp6": 0.22, "tabm2": 0.18, "dh_ev": 0.20, "rk": 0.08, "v17": 0.32}
        # Map cgp6 need onto cgp5 infrastructure in parent class
        super().__init__(reg_w=rw, trial_w=tw, **v22_kwargs)
        self.dh_seeds = tuple(dh_seeds)

    def _needs(self, key):
        if key == "cgp5":
            return super()._needs("cgp5") or super()._needs("cgp6")
        return super()._needs(key)

    def _build_dh_matrix(self, X6, DOM, Zev):
        c6 = [c for c in _V23_PL_ENRICH if c in self.dh_c6_cols]
        co = [c for c in _V23_ONC_EXTRA if c in self.dh_onc_cols]
        df = pd.concat([
            X6.reindex(columns=c6).reset_index(drop=True),
            DOM.reindex(columns=co).reset_index(drop=True),
        ], axis=1)
        return np.hstack([df.to_numpy(np.float32), Zev])

    def fit(self, tr, ttabs):
        super().fit(tr, ttabs)
        if self._needs("dh_ev"):
            ids_tr = pd.Index(self.tr_raw[ID])
            if not hasattr(self, "X6_tr_v22"):
                self.X6_tr_v22 = _feats6_v19(self.tr_raw, self.ttabs_raw)
            if not hasattr(self, "DOM_tr_v22"):
                self.DOM_tr_v22 = _build_reduced_dom_onc_v16(self.tr_raw, self.ttabs_raw)
                self.DOM_tr_v22.index = ids_tr
            if not hasattr(self, "EA_tr_v22"):
                self.EA_tr_v22 = _build_events_v19(self.tr_raw, self.ttabs_raw)
            k11_tr, _ = _ev_kernel_v19(self.EA_tr_v22, ids_tr, self.EA_tr_v22, ids_tr, ls=1.0)
            self.ev_kpca_v23 = _EvKPCAv23(n_comp=16)
            Zev_tr = self.ev_kpca_v23.fit_transform(k11_tr)
            self.dh_c6_cols = [c for c in _V23_PL_ENRICH if c in self.X6_tr_v22.columns]
            self.dh_onc_cols = [c for c in _V23_ONC_EXTRA if c in self.DOM_tr_v22.columns]
            A_dh = self._build_dh_matrix(self.X6_tr_v22, self.DOM_tr_v22, Zev_tr)
            self.dh_blk_v23 = _TabMDeepHitBlockV23(seeds=self.dh_seeds, n_bins=12, device=self.tabm_device).fit(
                A_dh, self.T_tr, self.E_tr
            )
        return self

    def predict(self, te, etabs, return_parts=False):
        te = te.reset_index(drop=True)
        n_te = len(te)
        ids_te = pd.Index(te[ID])

        v17_pred, _ = (V17Ensemble.predict(self, te, etabs, return_parts=True) if self._needs("v17")
                       else (np.full(n_te, 0.5), {}))

        raw = {}
        X6_te = _feats6_v19(te, etabs)
        Xsafe_te = _feats_shift_safe_v19(te, etabs)
        DOM_te = _build_reduced_dom_onc_v16(te, etabs).reindex(columns=self.DOM_tr_v22.columns)
        DOM_te.index = ids_te

        if self._needs("tabm2"):
            raw["tabm_pl"] = self.tabm_pl.predict_cfg_raw(X6_te)
            raw["tabm_safe"] = self.tabm_safe.predict_cfg_raw(Xsafe_te)

        EB = _build_events_v19(te, etabs)
        evs_10 = _ev_kernel_v19(self.EA_tr_v22, self.X6_tr_v22.index, EB, ids_te, ls=1.0)

        if self._needs("dh_ev"):
            Zev_te = self.ev_kpca_v23.transform(evs_10[1])
            B_dh = self._build_dh_matrix(X6_te, DOM_te, Zev_te)
            raw["dh_ev"] = self.dh_blk_v23.predict_cfg_raw(B_dh)

        if self._needs("cgp5"):
            ctabs = _clean_tabs(etabs)
            V10 = make_features_v10(te, etabs)
            W_te = _fix_wide_v17(V10["wide"], te, ctabs).reindex(columns=self.W_tr_v22.columns)
            W_te.index = ids_te
            Xp_te = V10["physio"].reindex(columns=self.phys_cols_v22)
            Xp_te.index = ids_te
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
                G, Gv = _cgp_mix_v22(Xtr_v, Xte_v, ik_c, hc_c, pr_a, pr_b, self.RA_tr_v22, RB, evs_10, self.DOM_tr_v22, DOM_te)
                raw[key] = _predict_cgp_hz_raw_v22(G, Gv, self.T_tr, self.E_tr)

            # Multi-scale 6-horizon Cox-GP (`cgp_ms6`: ls=0.45/1.0/2.2)
            ev_s = _ev_kernel_v19(self.EA_tr_v22, self.X6_tr_v22.index, EB, ids_te, ls=0.45)
            ev_l = _ev_kernel_v19(self.EA_tr_v22, self.X6_tr_v22.index, EB, ids_te, ls=2.20)
            evs_ms = (
                0.30 * ev_s[0] + 0.45 * evs_10[0] + 0.25 * ev_l[0],
                0.30 * ev_s[1] + 0.45 * evs_10[1] + 0.25 * ev_l[1],
            )
            G_ms, Gv_ms = _cgp_mix_v22(self.X6_tr_v22, X6_te, _V19_IK_REG, hc6, pr_a, pr_b, self.RA_tr_v22, RB, evs_ms, self.DOM_tr_v22, DOM_te)
            raw["cgp_ms6"] = [_coxgp_it_v19(G_ms, Gv_ms, self.T_tr, self.E_tr, h) for h in _V23_HZ6]

        if self._needs("rk"):
            raw["rk"] = [(w, m.predict(DOM_te)) for w, m in self.rk_spec_v22]
        if self._needs("int2"):
            raw["int_cb"], raw["int_lgb"] = self.int_blk_v22.predict_raw(DOM_te)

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
                st["tabm2"] = rank01(0.65 * p_pl + 0.35 * p_sf) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
            if self._needs("dh_ev"):
                st["dh_ev"] = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["dh_ev"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
            if self._needs("cgp5"):
                c_hz = _probit_hz_slice(raw["cgp_hz4"], idx_pos)
                c_ms = _probit_hz_slice(raw["cgp_ms6"], idx_pos)
                c_wd = _probit_hz_slice(raw["cgp_wide"], idx_pos)
                c_cb = _probit_hz_slice(raw["cgp_comb"], idx_pos)
                c_un = _probit_hz_slice(raw["cgp_union"], idx_pos)
                c_al = _probit_hz_slice(raw["cgp_allunion"], idx_pos)
                st["cgp6"] = (
                    rank01(0.20 * c_hz + 0.18 * c_ms + 0.10 * c_wd + 0.10 * c_cb + 0.17 * c_un + 0.25 * c_al)
                    if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                )
            if self._needs("rk"):
                st["rk"] = rank01(sum(w * _rank_slice(p, idx_pos) for w, p in raw["rk"])) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
            if self._needs("int2"):
                p_cb = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["int_cb"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                p_lg = rank01(np.mean([_rank_slice(p, idx_pos) for p in raw["int_lgb"]], axis=0)) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)
                st["int2"] = rank01(0.55 * p_cb + 0.45 * p_lg) if len(idx_pos) > 1 else np.full(len(idx_pos), 0.5)

            fp = np.full(len(idx_pos), 0.5, dtype=float) if len(idx_pos) <= 1 else rank01(
                sum(w * rank01(st[k]) for k, w in wdict.items() if w > 0.0)
            )
            pred[idx_pos] = fp
            st["final_v23"] = fp
            parts[study] = st
        return (pred, parts) if return_parts else pred
