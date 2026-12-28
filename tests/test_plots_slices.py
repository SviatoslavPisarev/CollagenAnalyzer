"""Results & plots: only good gels, or all gels without their bad slices (needs PySide6, skipped without it)."""
import glob
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication([])      # before page_plots: matplotlib's Qt backend needs it
import collagen_core as core  # noqa: E402
import synth  # noqa: E402
from gui import page_plots  # noqa: E402
from ml import sliceqc as SQ  # noqa: E402

FILES = {"120126_1_Collagen_3mgml_1": "ok", "120126_1_Collagen_3mgml_AMF_500Hz_2": "bad slice",
         "120126_2_Collagen_3mgml_3": "ok", "120126_2_Collagen_3mgml_AMF_500Hz_4": "ok"}
BEFORE1, AFTER1, BEFORE2, AFTER2 = FILES
BAD = {SQ.slice_key(AFTER1, 0, 1): "dried"}
KINDS = [k for k, _ in page_plots.PLOT_TYPES]


@pytest.fixture(scope="module")
def books(tmp_path_factory):
    """The same 2 gels analysed with the bad slice only listed, and with it left out by the run."""
    root = tmp_path_factory.mktemp("gels")
    lab = root / "labels.json"
    lab.write_text(json.dumps(BAD))
    out = {}
    for mode in ("report", "drop", "gel"):
        d = root / mode
        d.mkdir()
        for i, n in enumerate(FILES):
            a, _ = synth.stack(nz=4, seed=i, shape=(256, 256), kappa=i)
            if n == AFTER1:
                a[1] = synth.network(seed=50, shape=(256, 256), kappa=6, n_fibers=80)[0]
            synth.save_tif(str(d / f"{n}.tif"), a)
        core.main([str(d), "--averages-only", "--figures", "none", "--threshold", "0.1", "--hotspot", "none",
                   "--no-progress", "--workers", "1", "--bad-slices", mode, "--slice-labels", str(lab)])
        out[mode] = glob.glob(str(d / "*_results" / "*_summary.xlsx"))[0]
        q = pd.read_excel(out[mode], sheet_name="slice quality")
        assert q["slice_status"].eq("bad").sum() == 1
    return out


@pytest.fixture
def page(monkeypatch):
    QCoreApplication.setOrganizationName("CollagenAnalyzerTests")
    QCoreApplication.setApplicationName("tests")
    QSettings().clear()
    monkeypatch.setattr(page_plots, "load_labels", dict)
    p = page_plots.PlotsPage()
    p.excl_qc.setChecked(False)
    yield p
    p._timer.stop()
    p.deleteLater()
    APP.processEvents()
    QSettings().clear()


def draw(p, kind, mode="all", **choice):
    for w, v in dict(ptype=kind, slice_mode=mode, **choice).items():
        w = getattr(p, w)
        w.setCurrentIndex(w.findData(v))
    p.redraw()
    return pd.DataFrame(p.plotted)


def frame(p, kind, mode="all", **choice):
    d = draw(p, kind, mode, **choice)
    assert len(d), [t.get_text() for t in p.fig.axes[0].texts]
    return d


@pytest.mark.parametrize("kind", KINDS)
def test_leaving_out_here_equals_leaving_out_in_the_run(page, books, kind):
    """Every graph: 'without their bad slices' on a run that listed them = a run that left them out."""
    for which in ([k for k, _ in page_plots.DISTS] if kind == "dist" else [None]):
        choice = dict(dist=which) if which else dict(xaxis="collagen_mg_ml") if kind == "param" else {}
        page.clear()
        page.load_paths([books["report"]])
        listed = frame(page, kind, "all", **choice)
        here = frame(page, kind, "drop", **choice)
        page.clear()
        page.load_paths([books["drop"]])
        run = frame(page, kind, "all", **choice)
        pd.testing.assert_frame_equal(here, run, check_exact=False, rtol=1e-6)
        assert not listed.equals(here)


def test_pooled_S_of_the_good_slices(page, books):
    page.load_paths([books["report"]])
    per = page.store.per
    rows = per[per["uid"].eq(AFTER1) & per["z_index"].ne(1)]
    S = page.store.pooled(AFTER1, "S", rows)
    page.clear()
    page.load_paths([books["drop"]])
    assert np.allclose(S, page.store.pooled(AFTER1, "S"), rtol=1e-6)


def test_only_good_gels(page, books):
    page.load_paths([books["report"]])
    assert set(frame(page, "perfile", "good")["file"]) == {BEFORE2, AFTER2}
    assert "1 of 2 gel(s) have only good slices" in page.note.text() and "120126_1" in page.note.text()
    assert set(frame(page, "perfile")["file"]) == set(FILES) and "Slices:" not in page.note.text()


def test_labels_given_since_the_run_count(page, books, monkeypatch):
    page.load_paths([books["report"]])
    monkeypatch.setattr(page_plots, "load_labels", lambda: {SQ.slice_key(AFTER1, 0, 1): "ok",
                                                            SQ.slice_key(BEFORE2, 0, 0): "blurred"})
    assert set(frame(page, "perfile", "good")["file"]) == {BEFORE1, AFTER1}


def test_image_numbers_are_kept(page, books):
    page.load_paths([books["report"]])
    d = frame(page, "series", "drop", xaxis="index")
    assert list(d.loc[d["file"].eq(AFTER1), "x"]) == [0, 2, 3]


def test_gel_flagged_only_for_its_bad_slice_comes_back(page, books):
    page.load_paths([books["gel"]])
    page.excl_qc.setChecked(True)
    per = page.store.per
    own = set(per.loc[per["qc_flags"].fillna("").str.contains(";"), "uid"])       # flagged for another reason too
    if own & {BEFORE1, AFTER1}:
        pytest.skip("the synthetic files are flagged for other reasons")
    assert set(frame(page, "change")["after_file"]) == {AFTER2}
    assert set(frame(page, "change", "drop")["after_file"]) == {AFTER1, AFTER2}


def test_nothing_left_is_said_and_not_exported(page, books):
    page.load_paths([books["report"]])
    for i in range(page.tree.topLevelItemCount()):
        top = page.tree.topLevelItem(i)
        for j in range(top.childCount()):
            if top.child(j).data(0, page_plots.Qt.UserRole) in (BEFORE2, AFTER2):
                top.child(j).setCheckState(0, page_plots.Qt.Unchecked)
    assert not len(draw(page, "perfile", "good"))
    assert "No images of the ticked files are left" in page.fig.axes[0].texts[0].get_text()
