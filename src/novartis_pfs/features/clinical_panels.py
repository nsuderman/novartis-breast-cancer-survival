"""Version 8 feature engineering: four complementary, domain-aligned clinical views built cleanly
from the 99-day landmark data (zero visit-count schedule leakage in core/nosched/physio/landmark):

1. `wide`: Full 9-stat trajectories across VS, ECOG, ECG, QS1, QS2 + patient + prior + sparse
   blocks, with clean column menus (`core`, `nosched`, `clinical`).
2. `trio`: Per-day median-deduplicated trajectories across 5 nested views (`core`, `full`,
   `compact`, `tree`, `raw` patient-only) for multi-view CatBoost Cox / ByDay / LineCox.
3. `physio`: Clinical-physiology table with decaying prior-therapy recency 1/(1 + days/tau),
   liver-metastasis interaction products, fused VS+ECG heart rate, Fridericia-reconstructed QTcF,
   hemodynamic ratios (pulse pressure, MAP, shock index, BSA), and polarity-aligned QoL reserve
   (functioning scores SCORE1/2/5 minus symptom scores SCORE3/4).
4. `landmark`: Compact schedule-invariant landmark table for SurvivalPFN v0.1 (with T - 99).
"""
import numpy as np
import pandas as pd

ID = "USUBJID"
TOTALS = ["SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"]
SPARSE_PFX = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
SITES = [f"METALOC{k}" for k in range(1, 7)]
RECEPTORS = [f"RECSTATUS{k}" for k in (1, 2, 3)]
VISIT_SPEC = {
    "VS": ("v_", "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI"]),
    "ECOG": ("e_", "ECOGDAY", ["ECOG"]),
    "ECG": ("g_", "ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QTINTERCAT"]),
    "QS1": ("q_", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
    "QS2": ("q_", "QSDAY", ["SCORE4", "SCORE5"]),
}


def _yes(cond):
    return cond.astype(float)


def _known(cond, src):
    return cond.astype(float).where(src.notna())


def _tally(df, cond):
    return cond.groupby(df[ID]).sum()


def _fade(days, tau):
    return (1.0 / (1.0 + days.clip(lower=0.0) / float(tau))).fillna(0.0)


def _clean_tabs(tabs):
    """Sanitize visit/prior tables deterministically and enforce <= Day 99 on visit tables."""
    schema = {
        "VS": ("VSTESTDAY", ["VSTESTDAY", "HEIGHT", "WEIGHT", "HRTRATE", "SYSBP", "DIABP"]),
        "ECOG": ("ECOGDAY", ["ECOGDAY", "ECOG"]),
        "ECG": ("ECGDAY", ["ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT", "QTINTERCAT"]),
        "QS1": ("QSDAY", ["QSDAY", "SCORE1", "SCORE2", "SCORE3"]),
        "QS2": ("QSDAY", ["QSDAY", "SCORE4", "SCORE5"]),
        "PriorMED": (None, ["PTMEDSTARTDAY", "PTMEDENDDAY", "PTMEDNAM", "PTMEDSET", "PTMEDREAS", "PTMEDBRESP"]),
        "PriorRAD": (None, ["RADIOSTARTDAY", "RADIOENDDAY", "RADIOLOC", "RADIOSET"]),
        "PriorSUR": (None, ["SURGERYDAY", "SURGERYRESIDIS"]),
    }
    out = {}
    for name, (dcol, cols) in schema.items():
        t = tabs.get(name)
        if t is None or ID not in t.columns or len(t) == 0:
            out[name] = pd.DataFrame(columns=[ID] + cols)
            continue
        t = t.reindex(columns=[ID] + cols).copy()
        for c in cols:
            t[c] = pd.to_numeric(t[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if dcol is not None:
            t = t[t[dcol].isna() | (t[dcol] <= 99)]
        t = t.sort_values([ID] + cols, kind="stable").reset_index(drop=True)
        out[name] = t
    return out


def _traj9(table, day, value, prefix, idx):
    """9-stat trajectory: first, last, min, max, mean, slope/30d, base (<=14d nearest 0), late (>=56d), dlate."""
    cols = ["first", "last", "min", "max", "mean", "slope", "base", "late", "dlate"]
    if len(table) == 0 or value not in table.columns:
        return pd.DataFrame(np.nan, index=idx, columns=[f"{prefix}{c}" for c in cols])
    d = table[[ID, day, value]].dropna().sort_values([ID, day], kind="stable")
    if d.empty:
        return pd.DataFrame(np.nan, index=idx, columns=[f"{prefix}{c}" for c in cols])
    x, y = d[day].astype(float), d[value].astype(float)
    by = d.groupby(ID)[value]
    n = (x * 0 + 1).groupby(d[ID]).sum()
    sx, sy = x.groupby(d[ID]).sum(), y.groupby(d[ID]).sum()
    sxx, sxy = (x * x).groupby(d[ID]).sum(), (x * y).groupby(d[ID]).sum()
    spread = n * sxx - sx ** 2
    out = by.agg(["first", "last", "min", "max", "mean"])
    out["slope"] = (n * sxy - sx * sy) / spread.where(spread > 1e-9) * 30.0
    dist = d[day].abs() + 1000.0 * (d[day] > 0)
    near = d.assign(_dist=dist)[d[day] <= 14].sort_values([ID, "_dist"], kind="stable")
    out["base"] = near.groupby(ID)[value].first()
    out["late"] = d[d[day] >= 56].groupby(ID)[value].last()
    out["dlate"] = out["late"] - out["base"]
    return out.reindex(idx).add_prefix(prefix)


def _by_day(table, day, value, idx):
    """Per-day median-deduplicated summary: last, median, mean, max, base (<=14d), recent (>14d), change."""
    cols = ["last", "median", "mean", "max", "base", "recent", "change"]
    if len(table) == 0 or value not in table.columns:
        return pd.DataFrame(np.nan, index=idx, columns=cols)
    t = table[[ID, day, value]].dropna(subset=[day])
    t = t[t[day] >= -365]
    if t.empty:
        return pd.DataFrame(np.nan, index=idx, columns=cols)
    d = t.groupby([ID, day])[value].median().dropna().reset_index()
    if d.empty:
        return pd.DataFrame(np.nan, index=idx, columns=cols)
    out = d.groupby(ID)[value].agg(["last", "median", "mean", "max"])
    near = d[d[day] <= 14].assign(_far=lambda z: z[day].abs()).sort_values([ID, "_far", day], kind="stable")
    out["base"] = near.groupby(ID)[value].first()
    out["recent"] = d[d[day] > 14].groupby(ID)[value].last()
    out["change"] = out["recent"] - out["base"]
    return out.reindex(idx)


def _build_wide(main, tabs):
    """Build full schedule-free wide trajectory panel (VS, ECOG, ECG, QS1, QS2 + patient + prior + sparse)."""
    b = main.set_index(ID)
    idx = b.index
    med, rad, sur = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]

    # 1. Patient block
    p = {}
    p["p_age"] = b.AGEGROUP.astype(float)
    p["p_meno"] = b.MENOSTAT.astype(float)
    p["p_eth_cauc"] = _yes(b.ETHNIC == 1)
    p["p_stageinit"] = b.STAGEINIT.astype(float)
    p["p_denovo"] = _known(b.STAGEINIT == 8, b.STAGEINIT)
    p["p_stagebsl"] = b.STAGEBSL.astype(float)
    p["p_dx_days"] = -b.STAGEINITDAY.astype(float)
    p["p_logdx"] = np.log1p((-b.STAGEINITDAY.astype(float)).clip(lower=0.0))
    p["p_meta"] = b.META.astype(float)
    p["p_loc"] = b.LOC.astype(float)
    for k in range(1, 7):
        p[f"p_metaloc{k}"] = b[f"METALOC{k}"].astype(float)
    p["p_nmeta"] = b[SITES].sum(axis=1, min_count=1).astype(float)
    for k in (1, 2, 3):
        p[f"p_rec{k}"] = b[f"RECSTATUS{k}"].astype(float)
    p["p_grade"] = b.HISTGRAD.mask(b.HISTGRAD == 99).astype(float)
    p["p_ae_rib1"] = _yes(b.AEACNRIB == 1)
    p["p_ae_rib2"] = _yes(b.AEACNRIB == 2)
    for k in range(1, 6):
        if f"THERAPY{k}" in b.columns:
            p[f"p_ther{k}"] = b[f"THERAPY{k}"].astype(float)
    P_df = pd.DataFrame(p, index=idx)
    tot_df = b[TOTALS].astype(float)
    sparse_cols = sorted(c for c in b.columns if c.startswith(SPARSE_PFX))
    S_df = b[sparse_cols].fillna(0.0).astype(float)

    # 2. Prior-therapy block
    pr = {}
    if len(med):
        g = med.groupby(ID)
        pr["m_n"] = g.size().reindex(idx).fillna(0.0)
        pr["m_nclass"] = g.PTMEDNAM.nunique().reindex(idx)
        for k in range(1, 7):
            pr[f"m_cls{k}"] = _tally(med, med.PTMEDNAM == k).reindex(idx).fillna(0.0)
        for k in (1, 2, 3):
            pr[f"m_set{k}"] = _tally(med, med.PTMEDSET == k).reindex(idx).fillna(0.0)
        pr["m_reas_prog"] = _tally(med, med.PTMEDREAS == 1).reindex(idx).fillna(0.0)
        pr["m_resp_pd"] = _tally(med, med.PTMEDBRESP == 4).reindex(idx).fillna(0.0)
        pr["m_resp_best"] = g.PTMEDBRESP.min().reindex(idx)
        pr["m_ongoing"] = _tally(med, med.PTMEDENDDAY.isna() | (med.PTMEDENDDAY > 0)).reindex(idx).fillna(0.0)
        pr["m_first_start"] = (-g.PTMEDSTARTDAY.min()).reindex(idx)
        pr["m_last_start"] = (-g.PTMEDSTARTDAY.max()).reindex(idx)
        pr["m_last_end"] = (-g.PTMEDENDDAY.max()).reindex(idx)
        pr["m_recent_met"] = _tally(med, (med.PTMEDSET == 3) & (med.PTMEDSTARTDAY > -730)).reindex(idx).fillna(0.0)
    else:
        for k in ("m_n", "m_reas_prog", "m_resp_pd", "m_ongoing", "m_recent_met",
                  *[f"m_cls{i}" for i in range(1, 7)], *[f"m_set{i}" for i in (1, 2, 3)]):
            pr[k] = pd.Series(0.0, index=idx)
        for k in ("m_nclass", "m_resp_best", "m_first_start", "m_last_start", "m_last_end"):
            pr[k] = pd.Series(np.nan, index=idx)

    if len(rad):
        g = rad.groupby(ID)
        pr["r_n"] = g.size().reindex(idx).fillna(0.0)
        for k in (1, 2, 3):
            pr[f"r_set{k}"] = _tally(rad, rad.RADIOSET == k).reindex(idx).fillna(0.0)
        for k in range(1, 7):
            pr[f"r_loc{k}"] = _tally(rad, rad.RADIOLOC == k).reindex(idx).fillna(0.0)
        pr["r_first_start"] = (-g.RADIOSTARTDAY.min()).reindex(idx)
        pr["r_last_end"] = (-g.RADIOENDDAY.max()).reindex(idx)
    else:
        for k in ("r_n", *[f"r_set{i}" for i in (1, 2, 3)], *[f"r_loc{i}" for i in range(1, 7)]):
            pr[k] = pd.Series(0.0, index=idx)
        for k in ("r_first_start", "r_last_end"):
            pr[k] = pd.Series(np.nan, index=idx)

    if len(sur):
        g = sur.groupby(ID)
        pr["s_n"] = g.size().reindex(idx).fillna(0.0)
        pr["s_resid"] = _tally(sur, sur.SURGERYRESIDIS == 1).reindex(idx).fillna(0.0)
        pr["s_first"] = (-g.SURGERYDAY.min()).reindex(idx)
        pr["s_last"] = (-g.SURGERYDAY.max()).reindex(idx)
    else:
        pr["s_n"] = pd.Series(0.0, index=idx)
        pr["s_resid"] = pd.Series(0.0, index=idx)
        pr["s_first"] = pd.Series(np.nan, index=idx)
        pr["s_last"] = pd.Series(np.nan, index=idx)

    PR_df = pd.DataFrame(pr, index=idx)
    PR_df["n_prior_any"] = PR_df["m_n"] + PR_df["r_n"] + PR_df["s_n"]
    P_df["p_hist_days"] = pd.concat([P_df["p_dx_days"], PR_df[["m_first_start", "r_first_start", "s_first"]]], axis=1).max(axis=1)

    # 3. Visit trajectories across all 5 tables (no visit counts in CORE/NOSCHED)
    vs = tabs["VS"].copy()
    if len(vs):
        h = vs.groupby(ID).HEIGHT.median()
        hm = vs[ID].map(h)
        vs["BMI"] = vs.WEIGHT / (hm.where(hm > 0) / 100.0) ** 2
    else:
        vs["BMI"] = np.nan
    ecg = tabs["ECG"].copy()
    if len(ecg):
        ecg["QTCFTIME"] = ecg.QTCFTIME.clip(300, 650)
    tmap = {**tabs, "VS": vs, "ECG": ecg}
    vparts = []
    for tname, (pfx, dcol, vcols) in VISIT_SPEC.items():
        for vc in vcols:
            vparts.append(_traj9(tmap[tname], dcol, vc, f"{pfx}{vc}_", idx))
    V_df = pd.concat(vparts, axis=1)
    wb = V_df["v_WEIGHT_base"]
    wf = V_df["v_WEIGHT_first"]
    V_df["v_wpct"] = 100.0 * (V_df["v_WEIGHT_late"] - wb) / wb.where(wb > 0)
    V_df["v_wpct_last"] = 100.0 * (V_df["v_WEIGHT_last"] - wf) / wf.where(wf > 0)
    V_df["e_worse"] = _known(V_df["e_ECOG_last"] > V_df["e_ECOG_first"], V_df["e_ECOG_last"])

    F = pd.concat([P_df, tot_df, PR_df, V_df, S_df], axis=1).astype(float)
    return F


def _build_physio(main, tabs, W):
    """Build clinical-physiology view: decaying recency, liver products, fused HR, QTcF_R, QoL reserve."""
    b = main.set_index(ID)
    idx = b.index
    A = W.copy()
    blank = pd.Series(np.nan, index=idx)
    a = lambda c: A[c] if c in A.columns else blank
    n = lambda c: a(c).fillna(0.0)
    med, rad, sur = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]
    vs, ecg, qs1, qs2 = tabs["VS"], tabs["ECG"], tabs["QS1"], tabs["QS2"]
    since = lambda t, day, mask=None: (-(t if mask is None else t[mask]).groupby(ID)[day].max()).reindex(idx) if len(t) else blank

    age, stage, dx, liver, grade, pr, nmeta = b.AGEGROUP, b.STAGEINIT, a("p_dx_days"), b.METALOC4, a("p_grade"), b.RECSTATUS2, a("p_nmeta")
    back, young, prneg, high = stage < 8, age <= 2, pr == 0, grade >= 3

    cols = {}
    # Base patient + prior flags
    for c in ("p_age", "p_meno", "p_stageinit", "p_denovo", "p_stagebsl", "p_logdx", "p_meta", "p_loc",
              "p_nmeta", "p_grade", "p_ae_rib1", "p_ae_rib2",
              *[f"p_metaloc{k}" for k in range(1, 7)], *[f"p_rec{k}" for k in (1, 2, 3)],
              *[f"p_ther{k}" for k in (1, 2, 3)],
              "m_n", "m_reas_prog", "m_resp_pd", "m_ongoing", "m_cls2", "m_set2", "m_set3", "r_n", "s_n"):
        cols[c] = a(c)

    cols["p_age_young"] = _yes(young)
    cols["p_age_elderly"] = _yes(age >= 4)
    cols["p_age_x_meno"] = age * b.MENOSTAT
    for k in range(1, 6):
        cols[f"p_age_{k}"] = _yes(age == k)
    cols["p_st_1_2"] = _known(stage.between(1, 4), stage)
    cols["p_st_3"] = _known(stage.between(5, 7), stage)
    cols["p_log_hist_days"] = np.log1p(a("p_hist_days").clip(lower=0.0))
    cols["p_recurrent"] = _yes(back)
    cols["p_recurrent_logdx"] = np.log1p(dx.where(back).clip(lower=0.0))
    cols["p_rec_short_dfi_5y"] = _yes(back & (dx < 1825))
    for tau in (1095, 365):
        cols[f"p_recency_rec_dx_{tau}"] = _fade(dx.fillna(1e6), tau).where(back, 0.0)
    cols["p_non_meta"] = _yes(b.META == 0)
    cols["p_liver_or_brain"] = _yes((liver == 1) | (b.METALOC3 == 1))
    cols["p_visceral_cnt"] = b[["METALOC1", "METALOC3", "METALOC4", "METALOC5"]].sum(axis=1).astype(float)
    cols["p_bone_only"] = _yes((b.METALOC2 == 1) & (nmeta == 1))
    cols["p_liver_and_multi"] = _yes((liver == 1) & (nmeta >= 2))
    cols["p_liver_non_denovo"] = _yes((liver == 1) & back)
    cols["p_pr_neg"] = _known(prneg, pr)
    cols["p_er_or_pr_neg"] = _yes(prneg | (b.RECSTATUS3 == 0))
    cols["p_high_grade"] = _known(high, grade)
    cols["p_grade1"] = _known(grade == 1, grade)

    # Prior therapy decaying recency (0 = none, 1 = immediate)
    start, end, first = a("m_last_start"), a("m_last_end"), a("m_first_start")
    rad_start = since(rad, "RADIOSTARTDAY")
    cols["m_has"] = _yes(n("m_n") > 0)
    cols["m_endo_res"] = _yes((n("m_reas_prog") > 0) | ((n("m_n") > 0) & (end <= 365)))
    cols["m_endo_primary_res"] = _yes((n("m_set1") > 0) & (first <= 730))
    cols["m_total_dur"] = (med.PTMEDENDDAY - med.PTMEDSTARTDAY).clip(lower=0.0).groupby(med[ID]).sum().reindex(idx).fillna(0.0) if len(med) else pd.Series(0.0, index=idx)
    for tau in (365, 730, 1825):
        cols[f"m_recency_start_{tau}"] = _fade(start, tau)
    for tau in (365, 1095):
        cols[f"m_recency_end_{tau}"] = _fade(end, tau)
    for nm, vals in dict(m_log_last_start=start, m_log_last_end=end, r_log_last_start=rad_start,
                         r_log_last_end=a("r_last_end"), s_log_last=a("s_last")).items():
        cols[nm] = np.log1p(vals.clip(lower=0.0))
    cols["m_last_start_over_dx"] = start / dx.clip(lower=30.0)
    cols["m_last_end_over_dx"] = end / dx.clip(lower=30.0)
    for k in (2, 5):
        cols[f"m_cls{k}_recency"] = _fade(since(med, "PTMEDSTARTDAY", med.PTMEDNAM == k), 730)
    for k in (1, 2, 3):
        cols[f"m_set{k}_recency"] = _fade(since(med, "PTMEDSTARTDAY", med.PTMEDSET == k), 730)
    cols["r_recency_start_730"] = _fade(rad_start, 730)
    cols["s_recency_730"] = _fade(a("s_last"), 730)
    cols["r_set1_recency"] = _fade(since(rad, "RADIOSTARTDAY", rad.RADIOSET == 1), 730)
    rec_df = pd.DataFrame({
        "a": cols["m_recency_start_730"], "b": cols["m_recency_end_365"],
        "c": cols["r_recency_start_730"], "d": cols["s_recency_730"],
    }, index=idx)
    cols["p_prior_max_recency"] = rec_df.max(axis=1)
    cols["p_prior_mean_recency"] = pd.concat([rec_df, cols["p_recency_rec_dx_1095"]], axis=1).mean(axis=1)
    cols["p_prior_any_x_rec"] = np.log1p(n("m_n") + n("r_n") + n("s_n")) * cols["p_prior_max_recency"]
    cols["p_fulv_x_pm"] = b.THERAPY1.fillna(0.0) * cols["m_has"]
    cols["p_fulv_x_pm_rec"] = b.THERAPY1.fillna(0.0) * cols["m_recency_end_365"]
    cols["p_high_grade_x_pm_rec"] = _yes(high) * cols["m_recency_start_730"]
    cols["p_high_grade_x_pr_neg"] = _yes(high & prneg)

    # Visit physiological ratios + fused HR + Fridericia QTcF + polarity-aligned QoL reserve
    def _add_traj(table, day, value, nm):
        t = _traj9(table, day, value, nm + "_", idx)
        cnt = table.dropna(subset=[day, value]).groupby(ID).size().reindex(idx) if len(table) else pd.Series(0, index=idx)
        t[nm + "_delta"] = (t[nm + "_last"] - t[nm + "_first"]).where(cnt >= 2)
        return t

    extra_v = {}
    if len(vs):
        h = vs[ID].map(vs.groupby(ID).HEIGHT.median())
        sys_ = vs.SYSBP.where(vs.SYSBP > 0)
        gap = vs.SYSBP - vs.DIABP
        vs_p = vs.assign(
            BSA=np.sqrt((h * vs.WEIGHT).clip(lower=0.0) / 3600.0),
            PULSE_PRESSURE=gap,
            MEAN_AP=vs.DIABP + gap / 3.0,
            SHOCK_INDEX=vs.HRTRATE / sys_,
            PP_RATIO=gap / sys_,
        )
        for vc in ("BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"):
            extra_v[vc] = _add_traj(vs_p, "VSTESTDAY", vc, f"v_{vc}")
    else:
        for vc in ("BSA", "PULSE_PRESSURE", "MEAN_AP", "SHOCK_INDEX", "PP_RATIO"):
            extra_v[vc] = _add_traj(vs, "VSTESTDAY", vc, f"v_{vc}")

    if len(ecg):
        rr = ecg.RRINTERV.where(ecg.RRINTERV > 0)
        rate = ecg.EGHEARTRAT.where(ecg.EGHEARTRAT > 0)
        cube = lambda sec: ecg.QTINTERV / np.power(sec, 1.0 / 3.0)
        ecg_p = ecg.assign(
            QTCF_R=ecg.QTCFTIME.fillna(cube(rr / 1000.0)).fillna(cube(60.0 / rate)).clip(300, 650),
            RR_R=rr.fillna(60000.0 / rate).clip(300, 1800),
        )
        for vc in ("QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT"):
            extra_v[vc] = _add_traj(ecg_p, "ECGDAY", vc, f"g_{vc}")
    else:
        for vc in ("QTCF_R", "QTINTERV", "RR_R", "EGHEARTRAT"):
            extra_v[vc] = _add_traj(ecg, "ECGDAY", vc, f"g_{vc}")

    pulse_parts = [t[[ID, d, v]].set_axis([ID, "DAY", "HR"], axis=1).dropna()
                   for t, d, v in ((vs, "VSTESTDAY", "HRTRATE"), (ecg, "ECGDAY", "EGHEARTRAT")) if len(t)]
    pulse_df = pd.concat(pulse_parts, ignore_index=True) if pulse_parts else pd.DataFrame(columns=[ID, "DAY", "HR"])
    extra_v["FUSED_HR"] = _add_traj(pulse_df, "DAY", "HR", "v_FUSED_HR")
    extra_v["ECOG"] = _add_traj(tabs["ECOG"], "ECOGDAY", "ECOG", "e_ECOG")
    qs1_p = qs1.assign(NET=qs1.SCORE2 - qs1.SCORE3) if len(qs1) else pd.DataFrame(columns=[ID, "QSDAY", "NET"])
    qs2_p = qs2.assign(NET=qs2.SCORE5 - qs2.SCORE4) if len(qs2) else pd.DataFrame(columns=[ID, "QSDAY", "NET"])
    extra_v["QS1_NET"] = _add_traj(qs1_p, "QSDAY", "NET", "q_QS1_NET")
    extra_v["QS2_NET"] = _add_traj(qs2_p, "QSDAY", "NET", "q_QS2_NET")

    EV = pd.concat(extra_v.values(), axis=1)
    ev = lambda c: EV[c] if c in EV.columns else blank

    for c in ("v_PULSE_PRESSURE_mean", "v_PULSE_PRESSURE_last", "v_PULSE_PRESSURE_max",
              "v_MEAN_AP_mean", "v_PP_RATIO_mean", "v_SHOCK_INDEX_mean", "v_SHOCK_INDEX_max",
              "v_FUSED_HR_mean", "v_FUSED_HR_max", "v_FUSED_HR_slope", "v_BSA_mean",
              "g_QTCF_R_mean", "g_QTCF_R_last", "g_QTCF_R_delta", "g_QTINTERV_delta",
              "g_RR_R_mean", "g_EGHEARTRAT_delta",
              "e_ECOG_first", "e_ECOG_last", "e_ECOG_mean", "e_ECOG_max", "e_ECOG_slope", "e_ECOG_delta", "e_ECOG_dlate",
              "q_QS1_NET_first", "q_QS1_NET_mean", "q_QS2_NET_first", "q_QS2_NET_mean"):
        cols[c] = ev(c)

    for c in ("v_SYSBP_mean", "v_SYSBP_last", "v_DIABP_mean", "v_HRTRATE_mean", "v_WEIGHT_last", "v_BMI_mean",
              "v_wpct_last", "e_worse",
              "q_SCORE1_first", "q_SCORE1_mean", "q_SCORE2_first", "q_SCORE2_mean", "q_SCORE2_last",
              "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_first", "q_SCORE5_mean"):
        cols[c] = a(c)

    cols["v_FUSED_SHOCK_mean"] = ev("v_FUSED_HR_mean") / a("v_SYSBP_mean").where(a("v_SYSBP_mean") > 0)
    cols["v_FUSED_SHOCK_last"] = ev("v_FUSED_HR_last") / a("v_SYSBP_last").where(a("v_SYSBP_last") > 0)
    cols["v_wpct_late"] = a("v_wpct")
    cols["v_wloss_ge3"] = _known(a("v_wpct_last") <= -3.0, a("v_wpct_last"))
    cols["p_pp_over_age"] = ev("v_PULSE_PRESSURE_mean") / age.clip(lower=1.0)
    cols["g_qtcf_ge450"] = _known(ev("g_QTCF_R_max") >= 450.0, ev("g_QTCF_R_max"))
    cols["e_ever_ge1"] = _known(ev("e_ECOG_max") >= 1.0, ev("e_ECOG_max"))
    cols["e_ever_ge2"] = _known(ev("e_ECOG_max") >= 2.0, ev("e_ECOG_max"))

    # Polarity-aligned QoL Global Reserve: SCORE1,2,5 = higher better; SCORE3,4 = higher worse
    for stat in ("mean", "first", "last"):
        q1, q2, q3, q4, q5 = [a(f"q_SCORE{k}_{stat}") for k in range(1, 6)]
        cols[f"q_GLOBAL_RESERVE_{stat}"] = (q1 + q2 + q5 - q3 - q4) / 5.0
    cols["q_GLOBAL_RESERVE_delta"] = cols["q_GLOBAL_RESERVE_last"] - cols["q_GLOBAL_RESERVE_first"]

    q1m, q2m, q3m, q4m, q5m = [a(f"q_SCORE{k}_mean") for k in range(1, 6)]
    frail = ev("e_ECOG_last").fillna(0.5) + 0.5
    cols["q_ecog_x_symp"] = frail * (0.5 * (q3m + q4m) / 100.0)
    cols["q_ecog_x_res"] = frail * (1.0 - (q1m + q2m + q5m) / 300.0)
    cols["p_ecog_x_shock"] = frail * cols["v_FUSED_SHOCK_mean"]

    # Explicit liver-metastasis interaction products
    for nm, other in dict(
        x_grade=grade.fillna(2.0),
        x_pr_neg=_yes(prneg),
        x_young=_yes(young),
        x_ecog=frail,
        x_pm_rec=cols["m_recency_start_730"],
    ).items():
        cols[f"p_liver_{nm}"] = liver.fillna(0.0) * other

    return pd.DataFrame(cols, index=idx).replace([np.inf, -np.inf], np.nan).astype(float)


def _build_trio(main, tabs):
    """Build 5 nested per-day median clinical views (core, full, compact, tree, raw) for MultiViewTrio."""
    b = main.set_index(ID)
    idx = b.index
    plain = ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "HISTGRAD", "META", "LOC",
             *SITES, *RECEPTORS, *[f"THERAPY{k}" for k in range(1, 5)]]
    core = b[plain].astype(float).assign(
        HISTGRAD=b.HISTGRAD.where(b.HISTGRAD.between(1, 4)),
        sites=b[SITES].sum(axis=1, min_count=1).astype(float),
        history=np.log1p((-b.STAGEINITDAY.astype(float)).clip(0.0, 365.0 * 40.0)),
        stage_change=(b.STAGEBSL - b.STAGEINIT).astype(float),
    )
    rest = b[["AEACNRIB", *TOTALS]].astype(float).assign(
        AEACNRIB=b.AEACNRIB.fillna(0.0).astype(float),
        **{f"ETHNIC_{k}": _yes(b.ETHNIC == k) for k in (1, 2, 3, 97, 98)},
    )
    logs = []
    for pfx in SPARSE_PFX:
        c = b[[x for x in b.columns if x.startswith(pfx)]].fillna(0.0).astype(float)
        rest[pfx + "distinct"] = (c > 0).sum(axis=1).astype(float)
        rest[pfx + "total"] = c.sum(axis=1).astype(float)
        logs.append(np.log1p(c))

    # Prior summaries
    pr = {}
    for tname, dcols, kcols in (
        ("PriorMED", ["PTMEDSTARTDAY", "PTMEDENDDAY"], ["PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
        ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], ["RADIOSET", "RADIOLOC"]),
        ("PriorSUR", ["SURGERYDAY"], ["SURGERYRESIDIS"]),
    ):
        t = tabs[tname]
        pr[f"{tname}_n"] = t.groupby(ID).size().reindex(idx).fillna(0.0) if len(t) else pd.Series(0.0, index=idx)
        for dc in dcols:
            if len(t) and dc in t.columns:
                g = t.groupby(ID)[dc]
                pr[f"{tname}_{dc}_min"] = g.min().reindex(idx)
                pr[f"{tname}_{dc}_max"] = g.max().reindex(idx)
            else:
                pr[f"{tname}_{dc}_min"] = pd.Series(np.nan, index=idx)
                pr[f"{tname}_{dc}_max"] = pd.Series(np.nan, index=idx)
        for kc in kcols:
            if len(t) and kc in t.columns:
                vc = t.groupby([ID, kc]).size().unstack(fill_value=0)
                for val in sorted(vc.columns):
                    pr[f"{tname}_{kc}_{int(val)}"] = vc[val].reindex(idx).fillna(0.0)
    PR_t = pd.DataFrame(pr, index=idx)

    # Per-day median visit tables
    ecog_d = _by_day(tabs["ECOG"], "ECOGDAY", "ECOG", idx).add_prefix("ecog_")
    q_parts = []
    for tname, scols in (("QS1", ["SCORE1", "SCORE2", "SCORE3"]), ("QS2", ["SCORE4", "SCORE5"])):
        for sc in scols:
            q_parts.append(_by_day(tabs[tname], "QSDAY", sc, idx).add_prefix(f"{sc}_"))
    Q_d = pd.concat(q_parts, axis=1)
    vs = tabs["VS"].copy()
    if len(vs):
        h = vs.groupby(ID).HEIGHT.median()
        hm = vs[ID].map(h)
        vs["BMI"] = vs.WEIGHT / (hm.where(hm > 0) / 100.0) ** 2
    else:
        vs["BMI"] = np.nan
    V_d = pd.concat([_by_day(vs, "VSTESTDAY", vc, idx).add_prefix(f"vs_{vc}_")
                     for vc in ("HRTRATE", "DIABP", "SYSBP", "WEIGHT", "BMI")], axis=1)
    ecg = tabs["ECG"].copy()
    if len(ecg):
        ecg["QTCFTIME"] = ecg.QTCFTIME.clip(300, 650)
    G_d = pd.concat([_by_day(ecg, "ECGDAY", vc, idx).add_prefix(f"ecg_{vc}_")
                     for vc in ("QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT")], axis=1)

    v_core = pd.concat([core, PR_t, ecog_d, V_d, Q_d], axis=1).astype(float)
    v_full = pd.concat([v_core, G_d, rest, *logs], axis=1).astype(float)
    v_compact = pd.concat([core, PR_t, ecog_d, Q_d], axis=1).astype(float)
    v_tree = pd.concat([v_compact, b[["AEACNRIB", *TOTALS]].astype(float)], axis=1).astype(float)
    v_raw = b[[c for c in b.columns if c not in ("STUDYTYPE", "PROGRESS", "PROGRESSDAY")]].apply(pd.to_numeric, errors="coerce").astype(float)
    return dict(core=v_core, full=v_full, compact=v_compact, tree=v_tree, raw=v_raw)


def _build_landmark(main, tabs, P):
    """Compact schedule-invariant landmark table specifically for SurvivalPFN v0.1 (T - 99)."""
    lm_cols = [
        "p_age", "p_meno", "p_stageinit", "p_denovo", "p_stagebsl", "p_logdx", "p_meta", "p_loc",
        "p_nmeta", "p_grade", "p_ae_rib1", "p_ae_rib2",
        "p_metaloc1", "p_metaloc2", "p_metaloc3", "p_metaloc4", "p_metaloc5", "p_metaloc6",
        "p_rec1", "p_rec2", "p_rec3", "p_ther1", "p_ther2", "p_ther3",
        "p_bone_only", "p_liver_and_multi", "p_liver_non_denovo", "p_pr_neg", "p_high_grade",
        "p_recurrent", "p_rec_short_dfi_5y", "p_recency_rec_dx_1095",
        "m_n", "m_reas_prog", "m_resp_pd", "m_endo_res", "m_recency_start_730", "m_recency_end_365",
        "m_cls2_recency", "m_cls5_recency", "r_n", "r_recency_start_730", "s_n", "s_recency_730",
        "p_prior_max_recency", "p_fulv_x_pm_rec", "p_liver_x_ecog", "p_liver_x_grade", "p_liver_x_pr_neg",
        "e_ECOG_first", "e_ECOG_last", "e_ECOG_dlate", "e_worse",
        "v_BMI_mean", "v_WEIGHT_last", "v_wpct_late", "v_wpct_last", "v_wloss_ge3",
        "v_FUSED_HR_mean", "v_SYSBP_mean", "v_PULSE_PRESSURE_mean", "v_FUSED_SHOCK_mean",
        "g_QTCF_R_mean", "g_QTCF_R_delta",
        "q_SCORE1_mean", "q_SCORE2_mean", "q_SCORE3_mean", "q_SCORE4_mean", "q_SCORE5_mean",
        "q_GLOBAL_RESERVE_mean", "q_GLOBAL_RESERVE_delta",
    ]
    return P[[c for c in lm_cols if c in P.columns]].copy().astype(float)


def make_features_v8(main, tabs):
    """Build all 4 v8 clinical feature views cleanly from raw tables."""
    ctabs = _clean_tabs(tabs)
    wide = _build_wide(main, ctabs)
    physio = _build_physio(main, ctabs, wide)
    trio = _build_trio(main, ctabs)
    landmark = _build_landmark(main, ctabs, physio)
    return dict(wide=wide, physio=physio, trio=trio, landmark=landmark)


def usable_v8(F, min_nonmode=10):
    """Keep columns where at least `min_nonmode` training patients differ from the mode."""
    return [c for c in F.columns
            if F[c].nunique() > 1 and (len(F) - F[c].fillna(0.0).value_counts().iloc[0]) >= min_nonmode]


def menus_v8(F_tr, min_nonmode=10):
    """Build CORE, NOSCHED, and CLINICAL column menus on training set only (excluding n_* schedule cols)."""
    usable = usable_v8(F_tr, min_nonmode=min_nonmode)
    sparse_set = {c for c in usable if c.startswith(SPARSE_PFX)}
    nosched = [c for c in usable if not c.startswith("n_")]
    core = [c for c in nosched if c not in sparse_set]
    clinical = [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]
    return dict(nosched=nosched, core=core, clinical=clinical)
