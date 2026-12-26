"""File names that used to be misread, pairing across folders, and the cautions in the statistics."""
import numpy as np
import pandas as pd
import pytest

import collagen_core as core
import gelstats as GS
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
