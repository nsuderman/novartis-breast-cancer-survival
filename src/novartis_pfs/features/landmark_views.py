"""Version 10 feature engineering: builds on features_v8 with three critical fixes & additions:
1. Fixed `trio` views (clean 22-col patient `raw`, shift-proof `compact` without THERAPY/AE/VS/ECG,
   `tree` adding raw STAGEINITDAY + THERAPY1..5, `core` with base/last/change + signed log1p prior dates).
2. Strict two-window median `landmark_2win` ([-45, 14] & [56, 99], unified [0=well, 1=ill] QoL/ECOG
   burden, zero ECG cols) specifically for schedule-invariant SurvivalPFN v0.1.
3. Clean 43-col `domain_pair` clinical table with within-study percentile safety totals.
"""
import numpy as np
import pandas as pd
from novartis_pfs.features.clinical_panels import (
    ID, TOTALS, SPARSE_PFX, SITES, RECEPTORS,
    _yes, _known, _tally, _clean_tabs, _by_day,
    _build_wide, _build_physio, _build_landmark, menus_v8, usable_v8,
)

YEAR = 365.25


def _by_day_clip(table, day, value, idx):
    """Per-day median summary clipping days < -365 to -365."""
    cols = ["last", "median", "mean", "max", "base", "recent", "change"]
    if len(table) == 0 or value not in table.columns:
        return pd.DataFrame(np.nan, index=idx, columns=cols)
    t = table[[ID, day, value]].dropna(subset=[day]).copy()
    if t.empty:
        return pd.DataFrame(np.nan, index=idx, columns=cols)
    t[day] = t[day].clip(lower=-365.0)
    d = t.groupby([ID, day])[value].median().dropna().reset_index()
    if d.empty:
        return pd.DataFrame(np.nan, index=idx, columns=cols)
    out = d.groupby(ID)[value].agg(["last", "median", "mean", "max"])
    near = d[d[day] <= 14].assign(_far=lambda z: z[day].abs()).sort_values([ID, "_far", day], kind="stable")
    out["base"] = near.groupby(ID)[value].first()
    out["recent"] = d[d[day] > 14].groupby(ID)[value].last()
    out["change"] = out["recent"] - out["base"]
    return out.reindex(idx)


def _build_trio_v10(main, tabs):
    """Fixed 5 nested clinical views (core, full, compact, tree, 22-col raw) for MultiViewTrio."""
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

    codes = {}
    for tname, dcols, kcols in (
        ("PriorMED", ["PTMEDSTARTDAY", "PTMEDENDDAY"], ["PTMEDNAM", "PTMEDSET", "PTMEDBRESP", "PTMEDREAS"]),
        ("PriorRAD", ["RADIOSTARTDAY", "RADIOENDDAY"], ["RADIOSET", "RADIOLOC"]),
        ("PriorSUR", ["SURGERYDAY"], ["SURGERYRESIDIS"]),
    ):
        t = tabs[tname]
        core[tname + "_count"] = t.groupby(ID).size().reindex(idx, fill_value=0).astype(float) if len(t) else 0.0
        for dc in dcols:
            if len(t) and dc in t.columns:
                latest = t.groupby(ID)[dc].max().reindex(idx)
                core[f"{tname}_{dc}_last"] = np.sign(latest) * np.log1p(latest.abs())
            else:
                core[f"{tname}_{dc}_last"] = np.nan
        for kc in kcols:
            for v in (0, 1, 2, 3, 4, 5, 6, 98, 99):
                if len(t) and kc in t.columns:
                    codes[f"{kc}_{v}"] = _tally(t, t[kc] == v).reindex(idx, fill_value=0).astype(float)
                else:
                    codes[f"{kc}_{v}"] = pd.Series(0.0, index=idx)
    rest = pd.concat([rest, pd.DataFrame(codes, index=idx)], axis=1)

    vs = tabs["VS"].copy()
    if len(vs):
        hv = vs.HEIGHT.where(vs.HEIGHT.between(100, 230))
        vs["BMI"] = vs.WEIGHT / (hv / 100.0) ** 2
        vs["PULSE"] = vs.SYSBP - vs.DIABP
    else:
        vs["BMI"], vs["PULSE"] = np.nan, np.nan

    core_add, rest_add = {}, {}
    for tname, dcol, vcols in (
        ("ECOG", "ECOGDAY", ["ECOG"]),
        ("VS", "VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT", "BMI", "PULSE"]),
        ("ECG", "ECGDAY", ["QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"]),
        ("QS1", "QSDAY", ["SCORE1", "SCORE2", "SCORE3"]),
        ("QS2", "QSDAY", ["SCORE4", "SCORE5"]),
    ):
        t = vs if tname == "VS" else tabs[tname]
        if len(t):
            days = t[[ID, dcol]].dropna().assign(d=lambda z: z[dcol].clip(lower=-365.0)).drop_duplicates([ID, "d"])
            g = days.groupby(ID).d
            rest_add[f"{tname}_visits"] = g.size().reindex(idx, fill_value=0).astype(float)
            rest_add[f"{tname}_first_day"] = g.min().reindex(idx)
            rest_add[f"{tname}_last_day"] = g.max().reindex(idx)
            rest_add[f"{tname}_span"] = (g.max() - g.min()).reindex(idx)
            rest_add[f"{tname}_after_day_14"] = days[days.d > 14].groupby(ID).size().reindex(idx, fill_value=0).astype(float)
        else:
            for suf in ("visits", "after_day_14"):
                rest_add[f"{tname}_{suf}"] = pd.Series(0.0, index=idx)
            for suf in ("first_day", "last_day", "span"):
                rest_add[f"{tname}_{suf}"] = pd.Series(np.nan, index=idx)
        for vc in vcols:
            s = _by_day_clip(t, dcol, vc, idx)
            for stat in ("base", "recent", "last", "change", "median"):
                if tname == "ECG" or stat in ("recent", "median"):
                    rest_add[f"{tname}_{vc}_{stat}"] = s[stat]
                else:
                    core_add[f"{tname}_{vc}_{stat}"] = s[stat]

    core = pd.concat([core, pd.DataFrame(core_add, index=idx)], axis=1).replace([np.inf, -np.inf], np.nan).astype(float)
    rest = pd.concat([rest, pd.DataFrame(rest_add, index=idx)], axis=1)
    full = pd.concat([core, rest, *logs], axis=1).replace([np.inf, -np.inf], np.nan).astype(float)
    compact = full[[c for c in full.columns if not c.startswith(("VS_", "ECG_", "CM", "MH", "SAE", "CTC", "AEACNRIB", "THERAPY"))]].copy()
    six_cols = [c for c in ("STAGEINITDAY", "THERAPY1", "THERAPY2", "THERAPY3", "THERAPY4", "THERAPY5") if c in b.columns]
    raw_cols = ["AGEGROUP", "MENOSTAT", "STAGEINIT", "STAGEBSL", "STAGEINITDAY", "META", "LOC", "HISTGRAD",
                *SITES, *RECEPTORS, *[c for c in six_cols if c != "STAGEINITDAY"]]
    raw = b[raw_cols].astype(float).assign(HISTGRAD=b.HISTGRAD.where(b.HISTGRAD.between(1, 4)))
    tree = compact.join(raw[six_cols].add_prefix("raw_")).astype(float)
    return dict(core=core, full=full, compact=compact, tree=tree, raw=raw)


def _build_landmark_2win(main, tabs):
    """Strict two-window median landmark ([-45, 14] & [56, 99], unified [0=well, 1=ill] scale, zero ECG)."""
    b = main.set_index(ID)
    idx = b.index
    med = tabs["PriorMED"]
    if len(med):
        med = med.sort_values([ID, "PTMEDSTARTDAY"], kind="stable")
        med = med[med.PTMEDSTARTDAY <= 0]
    g = med.groupby(ID) if len(med) else None
    among = lambda ids_s: pd.Series(idx.isin(ids_s).astype(float), index=idx)
    n0 = lambda s: s.reindex(idx).fillna(0.0).astype(float)
    grade = b.HISTGRAD.where(b.HISTGRAD.between(1, 4))

    A = b[["AGEGROUP", "MENOSTAT", "META", "LOC", "STAGEINIT", "STAGEBSL", *SITES, *RECEPTORS,
           *[f"THERAPY{k}" for k in range(1, 5)]]].astype(float).copy()
    A["grade_high"] = _known(grade >= 3, grade)
    A["old"] = _known(b.AGEGROUP >= 4, b.AGEGROUP)
    A["denovo"] = _known(b.STAGEINIT == 8, b.STAGEINIT)
    A["late_stage"] = _known(b.STAGEINIT >= 5, b.STAGEINIT)
    A["sites"] = b[SITES].sum(axis=1, min_count=1).astype(float)
    A["since"] = np.log1p((-b.STAGEINITDAY.astype(float)).clip(lower=0.0) / YEAR)
    A["new"] = _known(b.STAGEINITDAY >= -365, b.STAGEINITDAY)
    if len(med):
        A["prior"] = among(med[ID])
        A["classes"] = n0(g.PTMEDNAM.nunique())
        A["lines"] = np.log1p(n0(g.size()))
        for k in (1, 2, 3):
            A[f"setting{k}"] = among(med[ID][med.PTMEDSET == k])
        for c in ("PTMEDBRESP", "PTMEDREAS"):
            A["last_" + c] = g[c].last().reindex(idx)
        end = med[med.PTMEDENDDAY <= 0].groupby(ID).PTMEDENDDAY.max().reindex(idx)
        A["pd"] = among(med[ID][(med.PTMEDREAS == 1) | (med.PTMEDBRESP == 4)])
        A["free"] = np.log1p((-end).clip(lower=0.0) / YEAR)
        A["ended_lately"] = _yes(end >= -365)
    else:
        for c in ("prior", "classes", "lines", "setting1", "setting2", "setting3", "pd", "ended_lately"):
            A[c] = 0.0
        for c in ("last_PTMEDBRESP", "last_PTMEDREAS", "free"):
            A[c] = np.nan
    A["radiation"] = among(tabs["PriorRAD"][ID]) if len(tabs["PriorRAD"]) else 0.0
    A["surgery"] = among(tabs["PriorSUR"][ID]) if len(tabs["PriorSUR"]) else 0.0

    def _win(t, day, val_series, nm):
        if len(t) == 0:
            A[nm + "_base"] = np.nan
            A[nm + "_last"] = np.nan
            return pd.Series(np.nan, index=idx)
        d = pd.DataFrame({ID: t[ID], day: t[day], "val": val_series}).dropna()
        A[nm + "_base"] = d[d[day].between(-45, 14)].groupby(ID).val.median().reindex(idx)
        A[nm + "_last"] = d[d[day].between(56, 99)].groupby(ID).val.median().reindex(idx)
        return A[nm + "_last"] - A[nm + "_base"]

    names = []
    for tn, dcol, col, sc, z0 in (
        ("ECOG", "ECOGDAY", "ECOG", 0.25, 0.0),
        ("QS1", "QSDAY", "SCORE1", -0.01, 1.0),
        ("QS1", "QSDAY", "SCORE2", -0.01, 1.0),
        ("QS1", "QSDAY", "SCORE3", 0.01, 0.0),
        ("QS2", "QSDAY", "SCORE4", 0.01, 0.0),
        ("QS2", "QSDAY", "SCORE5", -0.01, 1.0),
    ):
        t = tabs[tn]
        vals = (t[col] * sc + z0).clip(0.0, 1.0) if len(t) else pd.Series(dtype=float)
        A[col + "_change"] = _win(t, dcol, vals, col)
        names.append(col)
    for w in ("base", "last", "change"):
        A["burden_" + w] = A[[f"{c}_{w}" for c in names[1:]]].mean(axis=1)
    for w in ("base", "last"):
        A["unwell_" + w] = _known(A["ECOG_" + w] > 0, A["ECOG_" + w])

    vs = tabs["VS"]
    if len(vs):
        pulse = vs.SYSBP - vs.DIABP
        r2p = vs.HRTRATE / vs.SYSBP.where(vs.SYSBP > 0)
        for nm, s in (("WEIGHT", vs.WEIGHT), ("HRTRATE", vs.HRTRATE), ("SYSBP", vs.SYSBP), ("pulse", pulse), ("rate_to_pressure", r2p)):
            _win(vs, "VSTESTDAY", s, nm)
    else:
        for nm in ("WEIGHT", "HRTRATE", "SYSBP", "pulse", "rate_to_pressure"):
            A[nm + "_base"], A[nm + "_last"] = np.nan, np.nan
    A["weight_change"] = (A["WEIGHT_last"] - A["WEIGHT_base"]) / A["WEIGHT_base"].where(A["WEIGHT_base"] > 0)
    return A.replace([np.inf, -np.inf], np.nan).astype(float)


def _build_domain_pair(main, tabs):
    """43-col clinical table with day<=7 baselines and within-study percentile safety totals."""
    b = main.set_index(ID)
    idx = b.index
    med, rad, sur = tabs["PriorMED"], tabs["PriorRAD"], tabs["PriorSUR"]
    n0 = lambda s: s.reindex(idx).fillna(0.0).astype(float)

    def _raw(table, day, value):
        if len(table) == 0 or value not in table.columns:
            return pd.DataFrame(np.nan, index=idx, columns=["first", "last", "max", "mean", "base", "change"])
        d = table[[ID, day, value]].dropna().sort_values([ID, day], kind="stable")
        if d.empty:
            return pd.DataFrame(np.nan, index=idx, columns=["first", "last", "max", "mean", "base", "change"])
        out = d.groupby(ID)[value].agg(["first", "last", "max", "mean"])
        out["base"] = d[d[day] <= 7].groupby(ID)[value].last().reindex(out.index).fillna(out["first"])
        out["change"] = out["last"] - out["base"]
        return out.reindex(idx)

    vs = tabs["VS"].copy()
    if len(vs):
        vs["BMI"] = vs.WEIGHT / (vs.HEIGHT.where(vs.HEIGHT > 0) / 100.0) ** 2
    else:
        vs["BMI"] = np.nan

    ecog = _raw(tabs["ECOG"], "ECOGDAY", "ECOG")
    s1 = _raw(tabs["QS1"], "QSDAY", "SCORE1")
    s2 = _raw(tabs["QS1"], "QSDAY", "SCORE2")
    s3 = _raw(tabs["QS1"], "QSDAY", "SCORE3")
    s5 = _raw(tabs["QS2"], "QSDAY", "SCORE5")
    kg = _raw(vs, "VSTESTDAY", "WEIGHT")

    A = pd.DataFrame({
        "age": b.AGEGROUP.astype(float),
        "meno": _yes(b.MENOSTAT == 2),
        "denovo": _yes(b.STAGEINIT == 8),
        "since": np.log1p((-b.STAGEINITDAY.astype(float)).clip(lower=0.0)),
        "sites": b[SITES].sum(axis=1, min_count=1).astype(float),
    }, index=idx)
    for c in SITES + RECEPTORS + [f"THERAPY{k}" for k in range(1, 5)]:
        A[c] = b[c].astype(float)
    A["grade"] = b.HISTGRAD.where(b.HISTGRAD < 90).astype(float)
    A["ecog"], A["ecog_max"] = ecog["base"], ecog["max"]
    A["lines"] = n0(med.groupby(ID).size()) if len(med) else 0.0
    A["stopped_pd"] = _yes(n0(_tally(med, med.PTMEDREAS == 1)) > 0) if len(med) else 0.0
    A["first_start"] = med.groupby(ID).PTMEDSTARTDAY.min().reindex(idx) if len(med) else np.nan
    A["last_end"] = med.groupby(ID).PTMEDENDDAY.max().reindex(idx) if len(med) else np.nan
    A["rad"] = n0(rad.groupby(ID).size()) if len(rad) else 0.0
    A["sur"] = n0(sur.groupby(ID).size()) if len(sur) else 0.0
    A["q1"], A["q2"], A["q5"] = s1["base"], s2["base"], s5["base"]
    A["sysbp"] = _raw(vs, "VSTESTDAY", "SYSBP")["mean"]
    for c in ("CTCCOUNT", "SAECOUNT", "MHCOUNT"):
        A[c] = b[c].rank(pct=True) if len(b) > 1 else 0.5
    A["dose_action"] = _yes(b.AEACNRIB.notna())
    A["bmi"] = _raw(vs, "VSTESTDAY", "BMI")["base"]
    A["q1_change"], A["q3_change"], A["ecog_change"] = s1["change"], s3["change"], ecog["change"]
    A["weight_change"] = kg["last"] / kg["first"].where(kg["first"] > 0) - 1.0
    A["advanced_lines"] = n0(_tally(med, med.PTMEDSET == 3)) if len(med) else 0.0
    A["advanced"] = _yes(A["advanced_lines"] > 0)
    A["META"] = b.META.astype(float)
    return A.replace([np.inf, -np.inf], np.nan).astype(float)


def make_features_v10(main, tabs):
    """Build all v10 clinical feature views cleanly."""
    ctabs = _clean_tabs(tabs)
    wide = _build_wide(main, ctabs)
    physio = _build_physio(main, ctabs, wide)
    trio = _build_trio_v10(main, ctabs)
    landmark_ph = _build_landmark(main, ctabs, physio)
    landmark_2w = _build_landmark_2win(main, ctabs)
    dom_pair = _build_domain_pair(main, ctabs)
    return dict(
        wide=wide, physio=physio, trio=trio,
        landmark_ph=landmark_ph, landmark_2w=landmark_2w, dom_pair=dom_pair,
    )
