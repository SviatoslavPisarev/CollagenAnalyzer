"""File names that used to be misread, pairing across folders, and the cautions in the statistics."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import collagen_core as core
import gelstats as GS
from ml import correlate as CR
from ml import planner as PL


@pytest.mark.parametrize("tag,expected", [
    ("AMF_500Hz_3min", (500, 180)), ("AMF_1.5kHz_1.5min", (1500, 90)), ("AMF_1p5kHz_1p5min", (1500, 90)),
    ("AMF_500Hz_3min30s", (500, 210)), ("AMF_500Hz_3m30s", (500, 210)), ("AMF_500Hz_3-30min", (500, 210)),
    ("AMF_500Hz_3_30min", (500, 210)), ("AMF_1000Hz_1-50min", (1000, 110)), ("AMF_1500Hz_30s", (1500, 30)),
    ("AMF_500Hz_90sec", (500, 90)), ("AMF_500hz_3MIN", (500, 180)), ("AMF_1mHz_3min", (0.001, 180)),
    ("AMF_1MHz_3min", (1e6, 180)), ("AMF_500Hz_2-5min", (500, None)), ("AMF_1-5kHz_3min", (None, 180)),
    ("NC_1nM_45min_incubation_AMF_500Hz_3min", (500, 180)), ("NC_1nM_45mininc_AMF_500Hz_3min", (500, 180)),
    ("AMF_500Hz_3min_45min_incubation", (500, 180)), ("AMF_500Hz_3min_incubated", (500, 180)),
    ("AMF_1000Hz_1-50min_incubated", (1000, 110)), ("inc45min_AMF_500Hz_3min", (500, 180)),
    ("AMF_500Hz_3min_incubated_45min", (500, 180)), ("rep1-500Hz_AMF_3min", (500, 180)),
    ("AMF_500Hz_rep2-3min", (500, 180)), ("AMF_250-500Hz_3min", (None, 180)), ("sham_3min_incubated", (None, 180)),
    ("inc45min_before_AMF_500Hz_3min", (500, 180)),
    ("AMF_500Hz_3min_37.5Vpp_1.188V_22.6App_200turns_0.7mTpk", (500, 180))])
def test_amf_settings(tag, expected):
    assert core.parse_amf(f"110226_1_Collagen_3mgml_z_{tag}_1001") == expected


@pytest.mark.parametrize("tag,expected", [
    ("45min_incubation_AMF_500Hz_3min", ("incubated", 2700)), ("inc45min", ("incubated", 2700)),
    ("incubated_1h30min_AMF_500Hz_3min", ("incubated", 5400)), ("45min_incubation_z", ("incubated", 2700)),
    ("sham_3min_incubated", ("incubated", None)), ("45min_incubation_sham_3min", ("incubated", 2700)),
    ("AMF_500Hz_3min_incubated", ("incubated", None)), ("premixed_AMF_500Hz_3min", ("premixed", None))])
def test_incubation(tag, expected):
    assert core.parse_mixing(f"110226_1_{tag}_1001") == expected


@pytest.mark.parametrize("tag,condition", [
    ("AMF_500Hz_3min", "After AMF"), ("noAMF", "Before AMF"), ("no-AMF", "Before AMF"), ("without_AMF", "Before AMF"),
    ("beforeAMF", "Before AMF"), ("before_AMF", "Before AMF"), ("preAMF", "Before AMF"), ("afterAMF", "After AMF"),
    ("premixed_AMF_500Hz", "After AMF"), ("noNC_AMF_500Hz", "After AMF"), ("noAMF_sham", "After sham"),
    ("inc45min_before_AMF_500Hz_3min", "After AMF"), ("premixed_before_AMF_500Hz", "After AMF"),
    ("NC_0.5nM_incubated_45min_pre-AMF_500Hz", "After AMF"), ("inc45min_noAMF", "Before AMF"),
    ("before_AMF_500Hz", "Before AMF"), ("inc45min_z_before_AMF", "Before AMF"), ("nano-AMF_500Hz", "After AMF")])
def test_condition(tag, condition):
    assert core.parse_name(f"110226_1_{tag}_1001", "AMF")[2] == condition


def test_unclear_names_are_reported():
    def n(tag):
        return [msg for _, msg in core.name_problems(f"110226_1_{tag}_1001")]
    assert not n("Collagen_3mgml_NC_0.0259nM_inc45min_z_AMF_500Hz_3min_0.7mTpk")
    assert not n("Collagen_3mgml_z")
    assert "ambiguous" in n("AMF_500Hz_2-5min")[0]
    assert "ambiguous" in n("AMF_1-5kHz_3min")[0]
    assert "_sham_" in n("noAMF")[0]
    assert "capital T" in n("AMF_500Hz_3min_40mt")[0]
    assert not n("beforeAMF")


def _pair(src, n, s0, s1, status="registered", settings="", cond="After AMF"):
    common = dict(date="110226", sample=f"110226_{n}", nc_conc_nM=0.5, _src=src, qc_status="ok")
    return [dict(common, file=f"110226_{n}_a", condition="Before AMF", order_S_mean=s0, area_frac_pct_mean=10.0,
                 registration_status="", imaging_settings_differ=""),
            dict(common, file=f"110226_{n}_b", condition=cond, order_S_mean=s1, area_frac_pct_mean=30 * s1,
                 registration_status=status, imaging_settings_differ=settings)]


M = [("order_S", "S"), ("area_frac_pct", "density")]


def test_same_file_name_in_two_folders():
    pf = pd.DataFrame(_pair("A", 1, 0.30, 0.45) + _pair("B", 1, 0.30, 0.60))
    ch, _, _ = GS.run_tables(pf, metrics=M)
    assert len(ch) == 2 and list(ch["results_folder"]) == ["A", "B"]
    assert ch["order_S_change_pct"].tolist() == pytest.approx([50, 100])
    assert ch["area_frac_pct_change_pct"].tolist() == pytest.approx([35, 80])
    assert ch["order_S_change"].tolist() == pytest.approx([0.15, 0.30])


def test_metric_missing_in_one_gel_keeps_its_row():
    pf = pd.DataFrame(_pair("A", 1, np.nan, 0.45) + _pair("A", 2, 0.30, 0.60))
    ch, _, _ = GS.run_tables(pf, metrics=M)
    assert list(ch["sample"]) == ["110226_1", "110226_2"]
    assert np.isnan(ch["order_S_change_pct"][0]) and np.isfinite(ch["area_frac_pct_change_pct"][0])


def test_pairs_from_different_fields_are_separated():
    bad = GS.DIFFERENT_FIELD
    pf = pd.DataFrame(_pair("A", 1, .3, .4) + _pair("A", 2, .3, .5) + _pair("A", 3, .3, .9, bad, "pmt_hv"))
    notes = []
    ch, st, _ = GS.run_tables(pf, metrics=M, notes=notes)
    s = st[(st["metric"] == "S") & (st["change"] == "after − before")].set_index("pairs")
    assert s.loc["all pairs", "n_gels"] == 3 and s.loc["all pairs", "n_gels_different_field"] == 1
    assert s.loc["same field only", "n_gels"] == 2
    assert s.loc["same field only", "mean"] == pytest.approx(0.15)
    assert ch.loc[2, "registration_status"] == bad and ch.loc[2, "imaging_settings_differ"] == "pmt_hv"
    assert any("1 of 3" in n and "different field" in n for n in notes)
    assert any("different settings" in n for n in notes)


def test_small_groups_are_marked():
    rows = sum((_pair("A", i, .3, .4 + .01 * i) for i in range(1, 4)), [])
    _, st, _ = GS.run_tables(pd.DataFrame(rows), metrics=M)
    assert st["caution"].str.contains("fewer than 4").all()
    rows += _pair("A", 9, .3, .5)
    _, st, _ = GS.run_tables(pd.DataFrame(rows), metrics=M)
    assert st["caution"].eq("").all()


def test_planner_steps_fit_the_range():
    assert PL.auto_step("amf_freq_hz", 250, 1000, True) == 10            # the usual step is fine enough
    assert PL.auto_step("amf_coil_turns", 200, 500) == "200, 500"
    f, d = PL.auto_step("amf_b_peak_mT", 0.31, 0.99), PL.auto_step("nc_conc_nM", 0.0259, 0.208, True)
    sp = PL.Space([dict(key="amf_b_peak_mT", lo=.31, hi=.99, log=False, step=f),
                   dict(key="nc_conc_nM", lo=.0259, hi=.208, log=True, step=d)])
    X = sp.round(sp.from_unit(np.random.default_rng(0).random((2000, 2))))
    assert len(np.unique(X[:, 0])) >= 8 and len(np.unique(X[:, 1])) >= 8
    assert X[:, 1].min() == pytest.approx(0.0259)


def test_loo_does_not_use_the_held_out_point():
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 9, (9, 1))
    y = np.sin(X[:, 0]) + rng.normal(0, .1, 9)
    sp = PL.Space([dict(key="amf_time_min", lo=1, hi=10, log=False, step=.5)])
    y2 = y.copy()
    y2[0] += 50                                                           # changes only the held-out value
    assert PL.Model(sp, X, y).loo()[0][0] == pytest.approx(PL.Model(sp, X, y2).loo()[0][0])


# ---------------------------------------------------------------- how often a method cries wolf
def _null_gels(rng, n, cv=0.3, arms=("After AMF",), dates=("110226",)):
    """Gels where nothing happens: before and after differ only by the spread between fields of view."""
    rows, i = [], 0
    for arm in arms:
        for d in dates:
            for _ in range(n):
                i += 1
                b, a = np.exp(rng.normal(0, np.log(1 + cv ** 2) ** .5, 2))
                k = dict(date=d, sample=f"{d}_{i}", _src="A", nc_conc_nM=0.5, qc_status="ok",
                         registration_status="registered", imaging_settings_differ="")
                rows.append(dict(k, file=f"{d}_{i}_b", condition="Before AMF", area_frac_pct_mean=10 * b))
                rows.append(dict(k, file=f"{d}_{i}_a", condition=arm, area_frac_pct_mean=10 * a))
    return pd.DataFrame(rows)


def test_log_ratio_is_unbiased_where_percent_change_is_not():
    """The mean % change of gels that did not change is positive; the log ratio is not."""
    rng = np.random.default_rng(0)
    pct, log = [], []
    for _ in range(300):
        pf = _null_gels(rng, 8, cv=0.3)
        pct.append(GS.pair_changes(pf, "area_frac_pct", change="pct")[0]["y"].mean())
        log.append(GS.pair_changes(pf, "area_frac_pct", change="logratio")[0]["y"].mean())
    assert np.mean(pct) > 5                                   # ~ +9 % out of nothing
    assert abs(np.mean(log)) < 0.03                           # log ratio: centred on no change
    assert abs(GS.pct_of_log(np.mean(log))) < np.mean(pct) / 3


def _arms(rng, design, drift=1.0):
    """per-pair table with day-to-day drift and no field effect; design: (AMF gels, sham gels) of each day."""
    rows = []
    for d, ns in enumerate(design):
        m = rng.normal(0, drift)
        for arm, n in zip((GS.TREATED, GS.SHAM), ns):
            rows += [dict(date=f"d{d}", sample=f"{d}{arm}{i}", _src="", arm=arm, file="f", y=m + rng.normal())
                     for i in range(n)]
    return pd.DataFrame(rows)


def test_within_day_matches_a_linear_model():
    e = _arms(np.random.default_rng(0), [(3, 2), (1, 4), (2, 0)])
    r = GS.arm_statistics(e)[1].iloc[0]
    u = e[e["date"] != "d2"]                                    # the day without sham gels cannot help
    X = np.c_[u["arm"] == GS.TREATED, u["date"] == "d0", u["date"] == "d1"].astype(float)
    b, rss, *_ = np.linalg.lstsq(X, u["y"], rcond=None)
    se = np.sqrt(rss[0] / (len(u) - 3) * np.linalg.inv(X.T @ X)[0, 0])
    assert r["within_day_difference"] == pytest.approx(b[0])
    assert r["p_within_day"] == pytest.approx(2 * stats.t.sf(abs(b[0] / se), len(u) - 3))
    assert (r["within_day_n_a"], r["within_day_n_b"]) == (4, 6) and r["shared_dates"] == 2 and r["n_dates"] == 3


def test_within_day_comparison_survives_drift():
    rng = np.random.default_rng(1)
    welch, day = [], []
    for _ in range(300):
        r = GS.arm_statistics(_arms(rng, [(5, 1), (1, 5), (4, 1), (1, 4)]))[1].iloc[0]
        welch.append(r["p_welch"] < 0.05)
        day.append(r["p_within_day"] < 0.05)
    assert np.mean(welch) > 0.09 and np.mean(day) < 0.09


def test_arms_on_different_days_cannot_be_compared():
    r = GS.arm_statistics(_arms(np.random.default_rng(2), [(4, 0), (0, 4)]))[1].iloc[0]
    assert np.isnan(r["p_within_day"]) and "share no imaging day" in r["caution"]
    r = GS.arm_statistics(_arms(np.random.default_rng(2), [(4, 4)]))[1].iloc[0]
    assert r["caution"] == "" and np.isnan(r["p_within_day"])   # one day: Welch is enough


def test_correction_covers_all_eight_metrics():
    rng = np.random.default_rng(2)
    pf = pd.concat([_null_gels(rng, 6), _null_gels(rng, 6, arms=("After sham",), dates=("110226",))
                    .assign(sample=lambda d: d["sample"] + "s", file=lambda d: d["file"] + "s")])
    for m, _ in GS.KEY_METRICS:
        pf[m + "_mean"] = rng.uniform(.2, .6, len(pf))
    _, st, cp = GS.run_tables(pf)
    for t, p in ((st[st["arm"] == GS.TREATED], "p_ttest_vs0"), (cp, "p_welch")):
        t = t[t["role"] == "main"]
        assert t["metric"].nunique() == len(t) == 8             # one main row per metric
        assert t[p + "_holm_all_metrics"].tolist() == pytest.approx(GS.holm(t[p].to_numpy()).tolist())
    log = cp[cp["change"].str.startswith("log")].iloc[0]
    assert log["difference_as_pct"] == pytest.approx(100 * np.expm1(log["difference"]))


def test_gel_exposed_at_two_settings_is_not_assigned_to_one():
    base = dict(date="110226", sample="s1", _tiles_csv="t.csv", order_S=0.3)
    ft = pd.DataFrame([dict(base, file="b", condition="Before AMF", amf_freq_hz=np.nan),
                       dict(base, file="a1", condition="After AMF", amf_freq_hz=250.0),
                       dict(base, file="a2", condition="After AMF", amf_freq_hz=500.0)])
    assert np.isnan(CR.sample_changes(ft, ["order_S"])["amf_freq_hz"].iloc[0])


def _tiles(rng, gels, slices=8, n_tiles=16, dates=("110226",)):
    """Tile tables where the two metrics are unrelated, but tiles of one image and images of one
    stack look alike (a smooth pattern across the field that persists through depth)."""
    rows = []
    for d in dates:
        for g in range(gels):
            for cond in ("Before AMF", "After AMF"):
                base = rng.normal(0, 1, (2, n_tiles))
                for z in range(slices):
                    v = .9 * base + .44 * rng.normal(0, 1, (2, n_tiles))
                    for t in range(n_tiles):
                        rows.append(dict(file=f"{d}_{g}{cond[0]}", sample=f"{d}_{g}", date=d, condition=cond,
                                         arm="NC + AMF", _tiles_csv="t.csv", t_index=0, z_index=z, z_um=z * .5,
                                         tile_row=t, tile_col=0, area_frac_pct=v[0, t], order_S=v[1, t]))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("level,gels", [("tiles", 4), ("files", 8), ("depth", 5)])
def test_false_alarm_rate_of_the_correlation_search(level, gels):
    """Unrelated metrics must not come out 'unlikely to be chance' in much more than 5 % of runs."""
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(40):
        t, _ = CR.run(level, _tiles(rng, gels), ["area_frac_pct", "order_S"], hide_linked=False)
        hits += bool(len(t) and (t["q"] < 0.05).any())
    assert hits <= 4
    assert t["unit_of_n"].eq("gels").all()


def test_too_few_gels_cannot_reach_significance():
    """With 4 gels a perfect ranking is not enough: the smallest possible p is above 0.05."""
    rng = np.random.default_rng(4)
    rows = []
    for i, f in enumerate([250, 500, 750, 1000]):
        for cond, v in (("Before AMF", 0.0), ("After AMF", float(i))):
            for t in range(9):
                rows.append(dict(file=f"f{i}{cond[0]}", sample=f"s{i}", date="110226", condition=cond,
                                 arm="NC + AMF", _tiles_csv="t.csv", amf_freq_hz=f if cond != "Before AMF" else np.nan,
                                 t_index=0, z_index=0, z_um=0.0, tile_row=t, tile_col=0,
                                 area_frac_pct=v + rng.normal(0, .01), order_S=rng.normal(0, 1)))
    t, _ = CR.run("settings", pd.DataFrame(rows), ["area_frac_pct", "order_S"])
    top = t[t["y"] == "d_area_frac_pct"].iloc[0]
    assert top["rho"] == pytest.approx(1.0) and top["p"] > 0.05 and top["p_min"] > 0.05
    assert "too few gels" in CR.headline(t)[0]


def test_no_test_is_run_on_values_that_do_not_vary():
    """Gels holding the same number (a duplicated file, a constant metric) gave p = 1e-46 out of
    floating-point noise. Such a group now gets no p-value at all."""
    a, b = np.full(3, 0.2), np.full(3, 0.1)
    near = a.copy()
    near[0] += 1e-12
    for x in (a, near):
        c = GS.compare(x, b)
        assert np.isnan(c["p_welch"]) and np.isnan(c["diff_ci95_low"])
        assert c["difference"] == pytest.approx(0.1)          # the difference itself is still reported
        assert np.isnan(GS.summarize(x)["p_ttest_vs0"])
    real = GS.compare(np.array([.30, .20, .25]), np.array([.10, .12, .09]))
    assert real["p_welch"] < 0.05                             # ordinary data is unaffected

    def wd(vals):
        e = pd.DataFrame([dict(date=f"d{d}", sample=f"{d}{arm}{i}", _src="", arm=arm, file="f", y=v)
                          for d, row in enumerate(vals) for arm, vs in row.items() for i, v in enumerate(vs)])
        g = GS.per_gel(e)
        return GS.within_day(g[g["arm"] == GS.TREATED], g[g["arm"] == GS.SHAM])
    flat = wd([{GS.TREATED: [0.2], GS.SHAM: [0.1]}] * 3)
    assert np.isnan(flat["p_within_day"]) and flat["within_day_difference"] == pytest.approx(0.1)
    rng = np.random.default_rng(0)
    spread = wd([{GS.TREATED: list(.2 + rng.normal(0, .05, 2)), GS.SHAM: list(.1 + rng.normal(0, .05, 2))}
                 for _ in range(3)])
    assert spread["p_within_day"] < 0.05
