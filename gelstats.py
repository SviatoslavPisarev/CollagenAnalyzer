"""Controls and statistics with the gel as the replicate.

Experimental groups ("arms"), read from the file names of a sample's after file(s):

  NC + AMF          After-AMF file (name contains AMF), nanocages present (or not stated)
  AMF only (no NC)  After-AMF file of a gel without nanocages (_noNC_ or _NC_0nM_)
  sham (NC, no field)  After file marked _sham_: imaged again after the same handling, no field
  sham, no NC       sham file of a gel without nanocages

Every After file is paired with the Before file(s) of its own sample (same mmddyy_##, same results
folder): change = after - before (or % of before), using the per-file means over all analysed images.

Control correction: the mean change of the matching sham gels is subtracted from each treated
change, so drift from drying, handling and re-imaging is not counted as remodeling. Matching control
arm: NC + AMF -> sham (NC, no field); AMF only -> sham, no NC (else sham with NCs). Shams of the same
date are used; if there are none, all shams in the data (marked in control_match).

Ratio metrics (RATIO_METRICS: density, pore and fiber size, length) are compared as log ratios
log(after / before): the % change of a ratio is skewed, so its mean is biased upwards (with a
field-to-field spread of 30 % a gel that did not change averages +9 %). The log ratio is symmetric,
and its mean is reported back as a % change of the typical gel (geometric mean). The plain % change
stays in the 'changes' sheet, which lists one gel per row.

Statistics treat each gel as one replicate (images of one stack are not independent): several After
files of one gel in the same arm are averaged first. Per arm: mean, SD, 95 % CI, paired test of the
change against 0 (one-sample t-test = paired t-test of before vs after, and Wilcoxon signed-rank).
Between arms (treated vs its sham, NC + AMF vs AMF only): Welch's t-test, Mann-Whitney U, Hedges' g
with an approximate 95 % CI. p-values are Holm-adjusted within each metric (over the comparisons),
and the columns ending in _holm_all_metrics carry the same correction over every metric of that arm
or comparison, for the case where no metric was chosen in advance (with 8 metrics, one of them reaches
p < 0.05 by chance in about a quarter of all runs).

Role: the rows marked 'main' (log ratio for sizes and densities, absolute change for S and coherency)
are the ones to report; the % change rows are kept for reference and corrected separately.

Day-to-day drift: if the arms are not spread evenly over the imaging days, drift between days looks
like a field effect. With gels from several days within_day() therefore compares the arms inside each
day (linear model: arm + day), in the columns within_day_... and p_within_day; days with only one of
the arms say nothing about the field and are left out. 'shared_dates' counts the days both arms have.
For the p-value of the field effect use the comparison NC + AMF vs sham, not the control-corrected
values against 0 (the correction does not carry the uncertainty of the control mean).
"""
import math
import re
import warnings

import numpy as np
import pandas as pd

# file-name tags (also used by collagen_core.py)
SHAM_RE = re.compile(r"(?:(?<=[_\-])|^)sham(?=$|[_\-.\d])", re.I)
NONC_RE = re.compile(r"(?:(?<=[_\-])|^)no[_\-]?NCs?(?=$|[_\-.])", re.I)
_OTHER_RE = re.compile(r"(?:(?<=_)|^)other(?:[-=:]([^_]+)|_([^_]+))", re.I)

TREATED, AMF_ONLY, SHAM, SHAM_NONC = "NC + AMF", "AMF only (no NC)", "sham (NC, no field)", "sham, no NC"
ARMS = [TREATED, AMF_ONLY, SHAM, SHAM_NONC]
CONTROL_ARMS = {SHAM, SHAM_NONC}
CONTROL_FOR = {TREATED: [SHAM], AMF_ONLY: [SHAM_NONC, SHAM]}
COMPARISONS = [(TREATED, SHAM, "field effect (NC + AMF vs sham)"),
               (AMF_ONLY, SHAM_NONC, "field without NCs (AMF only vs sham, no NC)"),
               (TREATED, AMF_ONLY, "NC effect under AMF (NC + AMF vs AMF only)"),
               (SHAM, SHAM_NONC, "NC effect without field (sham vs sham, no NC)")]
ARM_COLORS = {TREATED: "#d9622b", AMF_ONLY: "#8e44ad", SHAM: "#7f8c8d", SHAM_NONC: "#b0b7bd"}
# metrics summarised in the 'changes' and 'statistics' sheets of a run
KEY_METRICS = [("area_frac_pct", "fiber area fraction (%)"),
               ("length_density_um_per_um2", "fiber length density (µm/µm²)"),
               ("pore_lt_mean_um", "pore size (µm)"),
               ("fiber_lt_mean_um", "fiber size (µm)"),
               ("fiber_len_mean_um", "fiber segment length (µm)"),
               ("order_S", "alignment S"),
               ("coherency", "coherency"),
               ("tile_cv", "tile CV")]


RATIO_METRICS = {"area_frac_pct", "length_density_um_per_um2", "pore_lt_mean_um", "fiber_lt_mean_um",
                 "fiber_len_mean_um", "tile_cv"}        # positive sizes: compared as log ratios
ABS_METRICS = {"order_S", "coherency"}     # 0..1 scores: a % change is unstable when the start value is small
MIN_GELS = 4                               # below this, p-values are marked as not reliable
DIFFERENT_FIELD = "different field?"       # registration status (changemap.py)


def is_after(condition):
    return str(condition).startswith("After")


def is_sham(condition):
    return str(condition).lower().startswith("after sham")


def file_arm(condition, nc_nM):
    """Arm of one After file (None for a Before file). nc_nM = 0 means no nanocages; unknown counts as NCs."""
    if not is_after(condition):
        return None
    try:
        no_nc = float(nc_nM) == 0
    except (TypeError, ValueError):
        no_nc = False
    if is_sham(condition):
        return SHAM_NONC if no_nc else SHAM
    return AMF_ONLY if no_nc else TREATED


def upgrade_labels(pf):
    """Spreadsheets written before sham/noNC support: a file named ..._sham_... was stored as
    'Before AMF', and _noNC_ left the NC concentration empty. Fix both from the file names."""
    if "file" not in pf or "condition" not in pf:
        return pf
    pf = pf.copy()
    core = pf["file"].astype(str).map(lambda n: _OTHER_RE.sub("", n))
    sham = core.map(lambda n: bool(SHAM_RE.search(n)))
    pf.loc[sham & pf["condition"].astype(str).eq("Before AMF"), "condition"] = "After sham"
    if "nc_conc_nM" in pf:
        nonc = core.map(lambda n: bool(NONC_RE.search(n)))
        pf["nc_conc_nM"] = pd.to_numeric(pf["nc_conc_nM"], errors="coerce")
        pf.loc[nonc & pf["nc_conc_nM"].isna(), "nc_conc_nM"] = 0.0
    return pf


def _gel_key(df):
    src = df["_src"].astype(str) if "_src" in df else pd.Series("", index=df.index)
    return df["date"].astype(str) + "|" + df["sample"].astype(str) + "|" + src


def assign_arms(pf):
    """Add/refresh an 'arm' column: After files get their own arm, Before files the arm(s) of their
    sample's After files (joined with ' / '), samples without After files ''."""
    pf = pf.reset_index(drop=True)
    nc = pf["nc_conc_nM"] if "nc_conc_nM" in pf else pd.Series(np.nan, index=pf.index)
    arm = pd.Series([file_arm(c, n) for c, n in zip(pf["condition"], nc)], index=pf.index, dtype=object)
    key = _gel_key(pf)
    for k, idx in key.groupby(key).groups.items():
        arms = [a for a in arm[idx] if a]
        joined = " / ".join(dict.fromkeys(arms))
        for i in idx:
            if not arm[i]:
                arm[i] = joined
    pf["arm"] = arm.fillna("")
    return pf


def pair_changes(pf, metric, change="pct", exclude_qc=True, value_col=None):
    """One row per After file paired with its sample's Before file(s).
    pf: per-file rows (columns date, sample, file, condition, [nc_conc_nM, qc_status, _src], value column).
    value_col defaults to metric + '_mean' (the 'per file' sheet).
    change: 'pct' (100 (a - b) / b), 'diff' (a - b) or 'logratio' (log(a / b), see the module notes).
    Returns (DataFrame, notes). Columns: file, date, sample, _src, arm, before, after, y, before_files,
    plus every other column of the After file's row."""
    col = value_col or metric + "_mean"
    notes = []
    if col not in pf:
        return pd.DataFrame(), [f"metric {metric} not in the data"]
    pf = assign_arms(upgrade_labels(pf))
    if "_src" not in pf:
        pf["_src"] = ""
    flagged = pf.get("qc_status", pd.Series("", index=pf.index)).astype(str).eq("check")
    rows, n_qc, n_nobefore = [], 0, 0
    for _, g in pf.groupby(_gel_key(pf), sort=False):
        before = g[~g["condition"].map(is_after)]
        after = g[g["condition"].map(is_after)]
        if exclude_qc:
            n_qc += int(flagged[before.index].sum() + flagged[after.index].sum())
            before, after = before[~flagged[before.index]], after[~flagged[after.index]]
        if after.empty:
            continue
        b = pd.to_numeric(before[col], errors="coerce").dropna()
        if b.empty:
            n_nobefore += len(after)
            continue
        b0 = float(b.mean())
        for _, r in after.iterrows():
            a = pd.to_numeric(pd.Series([r[col]]), errors="coerce").iloc[0]
            if not np.isfinite(a):
                continue
            if change == "diff":
                y = a - b0
            elif change == "logratio":
                y = math.log(a / b0) if b0 > 0 and a > 0 else np.nan
            else:
                y = 100 * (a - b0) / b0 if b0 else np.nan
            row = r.to_dict()
            row.update(before=b0, after=float(a), y=float(y), before_files=", ".join(before["file"].astype(str)))
            rows.append(row)
    if n_qc and exclude_qc:
        notes.append(f"{n_qc} file(s) left out because the quality check marked them ‘check’")
    if n_nobefore:
        notes.append(f"{n_nobefore} After file(s) without a Before file of the same sample left out")
    if rows:
        def has(col, test):
            return sum(bool(test(r.get(col))) for r in rows)
        n_field = has("registration_status", lambda v: v == DIFFERENT_FIELD)
        if n_field:
            notes.append(f"{n_field} of {len(rows)} before/after pair(s) could not be matched to the same place in "
                         "the gel (registration: different field?)")
        n_set = has("imaging_settings_differ", lambda v: isinstance(v, str) and v)
        if n_set:
            notes.append(f"{n_set} of {len(rows)} before/after pair(s) were imaged with different settings")
    return pd.DataFrame(rows), notes


def control_correct(exp, match="date"):
    """Add control_arm, control_n, control_mean, control_match and y_corrected (= y - control_mean).
    Control rows themselves get y_corrected = NaN. match: 'date' (same date, else all) or 'all'."""
    exp = exp.copy()
    for c in ("control_arm", "control_match"):
        exp[c] = ""
    exp["control_n"] = 0
    exp["control_mean"] = np.nan
    exp["y_corrected"] = np.nan
    if exp.empty:
        return exp
    gels = per_gel(exp, "y")
    for i, r in exp.iterrows():
        cands = CONTROL_FOR.get(r["arm"])
        if not cands:
            continue
        for carm in cands:
            pool = gels[gels["arm"] == carm]
            if pool.empty:
                continue
            same = pool[pool["date"].astype(str) == str(r["date"])]
            use, how = (same, "same date") if (match == "date" and len(same)) else (pool, "all dates")
            exp.at[i, "control_arm"] = carm
            exp.at[i, "control_match"] = how
            exp.at[i, "control_n"] = int(len(use))
            exp.at[i, "control_mean"] = float(use["value"].mean())
            exp.at[i, "y_corrected"] = float(r["y"] - use["value"].mean())
            break
        else:
            exp.at[i, "control_match"] = "no sham control in the data"
    return exp


def per_gel(exp, value="y", by=()):
    """Average the value per gel (date, sample, results folder) and arm (and the extra columns by)."""
    if exp.empty:
        return pd.DataFrame(columns=["date", "sample", "_src", "arm", *by, "value", "n_files"])
    e = exp.copy()
    if "_src" not in e:
        e["_src"] = ""
    keys = ["date", "sample", "_src", "arm", *by]
    for k in keys:
        e[k] = e[k].astype(str) if k in ("date", "sample", "_src", "arm") else e[k]
    g = e.groupby(keys, sort=False, dropna=False)[value]
    out = g.mean().rename("value").reset_index()
    out["n_files"] = g.count().to_numpy()
    return out[np.isfinite(pd.to_numeric(out["value"], errors="coerce"))].reset_index(drop=True)


# A spread this small next to the values themselves is floating-point noise, not information: a test on
# it reports p = 1e-30 out of nothing (scipy calls this "catastrophic cancellation"). It happens when the
# gels of a group hold the same number — a duplicated file, a constant metric — not in real measurements.
TOL = 1e-9


def _noise(spread, *values):
    """True if `spread` is negligible next to the size of `values`."""
    v = np.concatenate([np.asarray(x, float).ravel() for x in values])
    v = v[np.isfinite(v)]
    scale = max(float(np.max(np.abs(v))), 1.0) if v.size else 1.0
    return not np.isfinite(spread) or spread <= TOL * scale


def _tcrit(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, df)) if df > 0 else np.nan


def summarize(v):
    """n, mean, SD, SEM, 95 % CI, paired tests against 0 (t-test, Wilcoxon), effect size dz = mean / SD."""
    with warnings.catch_warnings():            # near-identical values: scipy warns, the result is still given
        warnings.simplefilter("ignore", RuntimeWarning)
        return _summarize(v)


def _summarize(v):
    from scipy import stats
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = v.size
    out = dict(n_gels=n, mean=float(v.mean()) if n else np.nan, sd=np.nan, sem=np.nan, ci95_low=np.nan,
               ci95_high=np.nan, p_ttest_vs0=np.nan, p_wilcoxon_vs0=np.nan, dz=np.nan)
    if n >= 2:
        sd = float(v.std(ddof=1))
        sem = sd / math.sqrt(n)
        h = _tcrit(n - 1) * sem
        out.update(sd=sd, sem=sem, ci95_low=out["mean"] - h, ci95_high=out["mean"] + h,
                   dz=out["mean"] / sd if sd > 0 else np.nan)
        if sd > 0 and not _noise(sd, v):
            out["p_ttest_vs0"] = float(stats.ttest_1samp(v, 0.0).pvalue)
        if np.any(v != 0):
            try:
                out["p_wilcoxon_vs0"] = float(stats.wilcoxon(v).pvalue)
            except ValueError:
                pass
    return out


def compare(a, b):
    """Group a vs group b (independent gels): difference of means with Welch 95 % CI, Welch's t-test,
    Mann-Whitney U, Hedges' g with an approximate 95 % CI."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _compare(a, b)


def _compare(a, b):
    from scipy import stats
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    na, nb = a.size, b.size
    out = dict(n_a=na, n_b=nb, mean_a=float(a.mean()) if na else np.nan, mean_b=float(b.mean()) if nb else np.nan,
               difference=np.nan, diff_ci95_low=np.nan, diff_ci95_high=np.nan, p_welch=np.nan,
               p_mannwhitney=np.nan, hedges_g=np.nan, g_ci95_low=np.nan, g_ci95_high=np.nan)
    if not (na and nb):
        return out
    out["difference"] = out["mean_a"] - out["mean_b"]
    if na >= 2 and nb >= 2:
        va, vb = a.var(ddof=1), b.var(ddof=1)
        se = math.sqrt(va / na + vb / nb)
        if se > 0 and not _noise(se, a, b):
            df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
            h = _tcrit(df) * se
            out.update(diff_ci95_low=out["difference"] - h, diff_ci95_high=out["difference"] + h,
                       p_welch=float(stats.ttest_ind(a, b, equal_var=False).pvalue))
        sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
        if sp > 0:
            d = out["difference"] / sp
            J = 1 - 3 / (4 * (na + nb) - 9)
            g = J * d
            se_g = math.sqrt((na + nb) / (na * nb) + g * g / (2 * (na + nb)))
            out.update(hedges_g=g, g_ci95_low=g - 1.96 * se_g, g_ci95_high=g + 1.96 * se_g)
    try:
        out["p_mannwhitney"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        pass
    return out


def holm(p):
    """Holm-Bonferroni adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not ok.size:
        return out
    order = ok[np.argsort(p[ok])]
    m = ok.size
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


def within_day(ga, gb):
    """Arm a minus arm b inside each imaging day: least squares with arm and day effects, using the days that
    have both arms. ga, gb: rows of per_gel(). Equal variances are assumed (too few gels per day for more)."""
    from scipy import stats
    out = dict(within_day_difference=np.nan, within_day_ci95_low=np.nan, within_day_ci95_high=np.nan,
               within_day_n_a=0, within_day_n_b=0, p_within_day=np.nan)
    d = pd.concat([ga.assign(_x=1.0), gb.assign(_x=0.0)])
    d = d[d["date"].astype(str).isin(_days(ga) & _days(gb))]
    if d.empty:
        return out
    day = d["date"].astype(str)
    x = (d["_x"] - d["_x"].groupby(day).transform("mean")).to_numpy(float)
    y = (d["value"] - d["value"].groupby(day).transform("mean")).to_numpy(float)
    sxx = float(x @ x)
    b = float(x @ y) / sxx
    out.update(within_day_difference=b, within_day_n_a=int(d["_x"].sum()), within_day_n_b=int((1 - d["_x"]).sum()))
    df = len(d) - day.nunique() - 1
    s2 = float(((y - b * x) ** 2).sum()) / df if df > 0 else 0.0
    if s2 > 0 and not _noise(math.sqrt(s2), d["value"]):
        se = math.sqrt(s2 / sxx)
        h = _tcrit(df) * se
        out.update(within_day_ci95_low=b - h, within_day_ci95_high=b + h,
                   p_within_day=float(2 * stats.t.sf(abs(b / se), df)))
    return out


def caution(n, shared_dates=None, n_days=None):
    out = [f"fewer than {MIN_GELS} gels: p-values are not reliable"] if n < MIN_GELS else []
    if shared_dates == 0:
        out.append("the groups share no imaging day: a difference between days cannot be told from the field effect")
    elif shared_dates is not None and n_days and shared_dates < n_days:
        out.append(f"the groups share only {shared_dates} of {n_days} imaging days: use the within-day comparison")
    return "; ".join(out)


def _days(g):
    return set(g["date"].astype(str))


def arm_statistics(exp, value="y", by=()):
    """Per-arm summaries and between-arm comparisons, gels as replicates. With gels from several
    days a comparison also gets its within-day version (within_day).
    by: extra grouping columns (e.g. ['amf_freq_hz']); comparisons are made within each group, and a
    sham arm (which has no AMF settings) is compared with every group of its treated arm.
    Returns (summary DataFrame, comparisons DataFrame)."""
    gels = per_gel(exp, value, by)
    srows, crows = [], []
    if gels.empty:
        return pd.DataFrame(), pd.DataFrame()
    groups = [()] if not by else list(dict.fromkeys(tuple(r) for r in gels[list(by)].itertuples(index=False)))
    def sel(arm, grp):
        g = gels[gels["arm"] == arm]
        if by and arm not in CONTROL_ARMS:
            for c, v in zip(by, grp):
                g = g[(g[c] == v) | (g[c].isna() & pd.isna(v))]
        return g
    seen = set()
    for grp in groups:
        gl = dict(zip(by, grp))
        for arm in ARMS:
            g = sel(arm, grp)
            if g.empty or (arm in CONTROL_ARMS and arm in seen):
                continue
            if arm in CONTROL_ARMS:
                seen.add(arm)
            srows.append(dict(**({} if arm in CONTROL_ARMS else gl), arm=arm, **summarize(g["value"]),
                              gels=", ".join(g["sample"].astype(str)), caution=caution(len(g))))
        for a_arm, b_arm, what in COMPARISONS:
            ga, gb = sel(a_arm, grp), sel(b_arm, grp)
            if ga.empty or gb.empty:
                continue
            both = _days(ga) & _days(gb)
            n_days = len(_days(ga) | _days(gb))
            crows.append(dict(**gl, comparison=what, group_a=a_arm, group_b=b_arm,
                              **compare(ga["value"], gb["value"]), n_dates=n_days, shared_dates=len(both),
                              **(within_day(ga, gb) if n_days > 1 else within_day(ga[:0], gb[:0])),
                              caution=caution(min(len(ga), len(gb)), len(both), n_days)))
    summ, comp = pd.DataFrame(srows), pd.DataFrame(crows)
    if len(comp):
        for c in ("p_welch", "p_mannwhitney", "p_within_day"):
            comp[c + "_holm"] = holm(comp[c].to_numpy(float))
    return summ, comp


def run_tables(pf, metrics=KEY_METRICS, change="pct", exclude_qc=True, notes=None):
    """The 'changes', 'statistics' and 'arm comparisons' sheets of a run's workbook.
    changes: one row per After file with before / after / % change / control-corrected change of
    every key metric, and also the absolute change for the 0..1 scores (ABS_METRICS). With several
    results folders a results_folder column tells files of the same name apart.
    statistics / comparisons: long format, one block per metric. Column 'pairs': 'all pairs', and
    'same field only' when registration matched some but not all pairs to the same place in the gel.
    notes: a list that receives remarks (files left out, pairs from different fields ...)."""
    from changemap import SAME_FIELD
    base_cols = ["file", "date", "sample", "arm", "registration_status", "imaging_settings_differ", "before_files"]
    ctrl_cols = ["control_arm", "control_match", "control_n"]
    pf = pf.reset_index(drop=True).copy()
    pf["_row"] = np.arange(len(pf))              # identifies an After file, also when two folders share a name
    several = "_src" in pf and pf["_src"].astype(str).nunique() > 1
    bases, frames, stats_rows, comp_rows, seen_notes = [], [], [], [], []
    for m, label in metrics:
        kinds = [change]
        if change == "pct":
            kinds += ["diff"] if m in ABS_METRICS else ["logratio"] if m in RATIO_METRICS else []
        for kind in kinds:
            exp, nt = pair_changes(pf, m, change=kind, exclude_qc=exclude_qc)
            seen_notes += [n for n in nt if n not in seen_notes and not n.endswith("not in the data")]
            if exp.empty:
                continue
            exp = control_correct(exp)
            row = exp.set_index("_row")
            base = row[[c for c in base_cols if c in row]].copy()
            if several:
                base.insert(1, "results_folder", row["_src"])
            bases.append(base.join(row[ctrl_cols]))
            unit = {"pct": "change_pct", "diff": "change"}.get(kind, "log_ratio")
            keep = pd.DataFrame(index=row.index)
            if kind == change:
                keep[f"{m}_before"], keep[f"{m}_after"] = row["before"], row["after"]
            keep[f"{m}_{unit}"] = row["y"]
            keep[f"{m}_{unit}_minus_sham"] = row["y_corrected"]
            frames.append(keep)
            status = exp["registration_status"].fillna("") if "registration_status" in exp \
                else pd.Series("", index=exp.index)
            same = status.isin(SAME_FIELD)
            subsets = [("all pairs", exp)]
            if same.any() and not same.all():
                subsets.append(("same field only", exp[same]))
            for pairs, sub in subsets:
                s, c = arm_statistics(sub, "y")
                if len(s) and kind == "logratio":        # same numbers as a % change of the typical gel
                    _add_pct(s, ("mean", "ci95_low", "ci95_high"))
                if len(c) and kind == "logratio":
                    _add_pct(c, ("difference", "diff_ci95_low", "diff_ci95_high", "within_day_difference",
                                 "within_day_ci95_low", "within_day_ci95_high"))
                if len(s) and status.ne("").any():
                    other = per_gel(sub[status[sub.index].eq(DIFFERENT_FIELD)], "y")["arm"].value_counts()
                    s.insert(s.columns.get_loc("n_gels") + 1, "n_gels_different_field",
                             s["arm"].map(other).fillna(0).astype(int))
                for df_, out in ((s, stats_rows), (c, comp_rows)):
                    if len(df_):
                        df_.insert(0, "pairs", pairs)
                        df_.insert(0, "change", CHANGE_NAME[kind])
                        df_.insert(0, "role", "reference" if len(kinds) > 1 and kind == "pct" else "main")
                        df_.insert(0, "metric", label)
                        out.append(df_)
    if notes is not None:
        notes += seen_notes
    for out in (stats_rows, comp_rows):                  # correction over every metric of an arm / comparison
        for df_ in out:
            key = ["arm"] if "arm" in df_ else ["group_a", "group_b"]
            df_["_k"] = df_["pairs"] + "|" + df_["role"] + "|" + df_[key].astype(str).agg("|".join, axis=1)
    for out, cols in ((stats_rows, ["p_ttest_vs0", "p_wilcoxon_vs0"]), (comp_rows, ["p_welch", "p_mannwhitney", "p_within_day"])):
        if out:
            all_ = pd.concat(out, ignore_index=True)
            for c in cols:
                adj = all_.groupby("_k")[c].transform(lambda s: pd.Series(holm(s.to_numpy(float)), index=s.index))
                all_[c + "_holm_all_metrics"] = adj
            i = 0
            for k, df_ in enumerate(out):
                out[k] = all_.iloc[i:i + len(df_)].drop(columns=["_k"]).reset_index(drop=True)
                i += len(df_)
    if not frames:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    base = pd.concat(bases)
    base = base[~base.index.duplicated()].sort_index()
    changes = pd.concat([base.drop(columns=ctrl_cols), *frames, base[ctrl_cols]], axis=1).reset_index(drop=True)
    st = pd.concat(stats_rows, ignore_index=True) if stats_rows else pd.DataFrame()
    cp = pd.concat(comp_rows, ignore_index=True) if comp_rows else pd.DataFrame()
    return changes, st, cp


CHANGE_NAME = {"pct": "% of before", "diff": "after − before", "logratio": "log ratio log(after / before)"}


def pct_of_log(v):
    """A log ratio (or its CI bound) as the % change of the typical gel: 0.26 -> +30 %."""
    return float(np.expm1(v) * 100) if np.isfinite(v) else np.nan


def _add_pct(df, cols):
    for col in cols:
        df.insert(df.columns.get_loc(col) + 1, col + "_as_pct", df[col].map(pct_of_log))


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
