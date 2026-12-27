"""Quality check of single slices: features, rules, labels, what happens to bad slices, the model."""
import glob
import json

import numpy as np
import pandas as pd
import pytest

import collagen_core as core
import synth
from ml import sliceqc as SQ


def table(files, n=10, kind="z", seed=0):
    """Per-slice table with ordinary values; files = [(file, sample)]."""
    rng = np.random.default_rng(seed)
    rows = []
    for f, smp in files:
        for i in range(n):
            rows.append(dict(date=smp.split("_")[0], sample=smp, file=f, t_index=i if kind == "t" else 0,
                             z_index=i if kind == "z" else 0, qc_sharpness=1 - 0.05 * i + rng.normal(0, .02),
                             mean_reflectance=100 - 5 * i + rng.normal(0, 1), qc_edge_center_ratio=1 + rng.normal(0, .03),
                             qc_saturated_pct=0.01, area_frac_pct=20 + rng.normal(0, .5),
                             area_frac_pct_thr_minus10pct=22, area_frac_pct_thr_plus10pct=18, tile_cv=.3,
                             qc_bad_tiles_pct=0))
    return pd.DataFrame(rows)


def quiet(*a):
    pass


@pytest.mark.parametrize("kind", ["z", "t"])
def test_rules_find_sudden_blur_but_not_slow_decay(kind):
    per = table([("a", "120126_1")], kind=kind)
    assert SQ.assess(per, log=quiet)["slice_status"].eq("ok").all()          # sharpness halves with depth: fine
    per.loc[4, "qc_sharpness"] *= 0.3
    q = SQ.assess(per, log=quiet)
    assert list(q.index[q["slice_status"].eq("bad")]) == [4]
    assert "blurred" in q.loc[4, "slice_reasons"]


def test_hand_label_wins_both_ways():
    per = table([("a", "120126_1")])
    per.loc[4, "qc_sharpness"] *= 0.3
    q = SQ.assess(per, labels={SQ.slice_key("a", 0, 4): "ok", SQ.slice_key("a", 0, 7): "dried"}, log=quiet)
    assert list(q.index[q["slice_status"].eq("bad")]) == [7]
    assert q.loc[7, "slice_reasons"] == "labelled by hand: dried"


def test_modes():
    per = table([("a_before", "120126_1"), ("a_after", "120126_1"), ("b", "120126_2"), ("c", "120126_3")])
    lab = {SQ.slice_key("a_after", 0, z): "dried" for z in (8, 9)}
    lab.update({SQ.slice_key("c", 0, z): "dried" for z in range(10)})
    q0 = SQ.assess(per, labels=lab, log=quiet)
    keep, flags = SQ.apply_mode(q0.copy(), "report")
    assert keep.all() and not flags
    q = q0.copy()
    keep, flags = SQ.apply_mode(q, "gel")                                    # Before and After of gel 1, and gel 3
    assert keep.all() and set(flags) == {"a_before", "a_after", "c"}
    q = q0.copy()
    keep, flags = SQ.apply_mode(q, "drop")
    assert (~keep).sum() == 2 and set(flags) == {"c"}                        # nothing good left in c: kept, flagged
    assert q["used"].eq("yes").sum() == 28
    assert set(SQ.apply_mode(q0.copy(), "drop", min_good=0.9)[1]) == {"a_after", "c"}


def labelled(n_bad_gels=4):
    per = table([(f"f{g}", f"120126_{g}") for g in range(8)])
    y = np.zeros(len(per), int)
    for g in range(n_bad_gels):
        i = per.index[per["file"].eq(f"f{g}")][7:]
        per.loc[i, "qc_edge_center_ratio"] = 1.35                            # below the built-in limit of 1.5
        y[i] = 1
    return per, y


def test_model_holds_out_whole_gels(tmp_path):
    per, y = labelled()
    m = SQ.train(SQ.slice_features(per), y, per["sample"])
    assert m["cv_balanced_accuracy"] > 0.9 and min(m["cv_pred"]) >= 0
    p = SQ.save_model(str(tmp_path / "m.joblib"), m)
    q = SQ.assess(per, p, log=quiet)
    assert (q["slice_status"].eq("bad").to_numpy() == y.astype(bool)).mean() > 0.95


def test_model_from_one_bad_gel_is_not_called_tested():
    per, y = labelled(n_bad_gels=1)
    extra = per.index[per["file"].eq("f0")][5:7]                             # 5 bad slices, all from one gel
    y[extra] = 1
    m = SQ.train(SQ.slice_features(per), y, per["sample"])
    assert m["cv_balanced_accuracy"] is None and set(m["cv_pred"]) == {-1}


def test_too_few_labels_and_wrong_file(tmp_path):
    per, y = labelled(n_bad_gels=1)
    with pytest.raises(ValueError, match="at least 5"):
        SQ.train(SQ.slice_features(per), y, per["sample"])
    bad = tmp_path / "x.joblib"
    bad.write_text("junk")
    msgs = []
    q = SQ.assess(per, str(bad), log=lambda *a: msgs.append(a[0]))
    assert any("not used" in m for m in msgs) and q["slice_ml_p_problem"].isna().all()


def test_dropping_equals_never_having_the_slice(tmp_path):
    """Leaving a slice out gives the numbers of a run on the same stack without it (same threshold)."""
    a, _ = synth.stack(nz=5, seed=4, shape=(320, 320))
    name = "120126_1_Collagen_3mgml_1"
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps({SQ.slice_key(name, 0, 4): "dried"}))
    res = {}
    for k, arr, extra in (("drop", a, ["--bad-slices", "drop", "--slice-labels", str(lab)]), ("short", a[:4], [])):
        d = tmp_path / k
        d.mkdir()
        a_ = np.asarray(arr)
        a_ = np.r_[a_[:4], np.full_like(a_[4:5], a_[:4].max())] if k == "drop" else a_    # slice 5 ruined
        synth.save_tif(str(d / f"{name}.tif"), a_)
        core.main([str(d), "--averages-only", "--figures", "none", "--threshold", "0.1", "--hotspot", "none",
                   "--no-progress", "--workers", "1"] + extra)
        w = glob.glob(str(d / "*_results" / "*_summary.xlsx"))[0]
        res[k] = pd.read_excel(w, sheet_name="per file")
        if k == "drop":
            q = pd.read_excel(w, sheet_name="slice quality")
            assert len(q) == 5 and list(q["used"]) == ["yes"] * 4 + ["no"]
            assert len(pd.read_excel(w, sheet_name="per slice")) == 4
            z = np.load(glob.glob(str(d / "*_results" / "*.npz"))[0])
            hists = z[f"{name}|lt"]
        else:
            z = np.load(glob.glob(str(d / "*_results" / "*.npz"))[0])
            assert np.allclose(hists, z[f"{name}|lt"])
    for c in ("n_images", "area_frac_pct_mean", "pore_lt_mean_um_mean", "order_S_mean", "file_order_S_pooled_mean"):
        assert np.isclose(res["drop"][c][0], res["short"][c][0]), c
