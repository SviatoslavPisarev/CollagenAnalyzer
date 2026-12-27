"""Short names of the result folders and files (long ones broke the 260-character path limit of Windows)."""
import json
import os

import collagen_core as core
import pandas as pd
import pytest
import synth

BEFORE = "102126_10_Collagen_3mgml_pseudocolorBtoW_z_1003"
AFTER = "102126_10_Collagen_3mgml_z_AMF_500Hz_3min_37.5Vpp_1.188V_22.6App_200turns_0.7mTpk_1004"


@pytest.fixture(autouse=True)
def _reset():
    yield
    core.METADATA.update(fields=[], files={})


def test_result_name():
    f = core.result_name
    assert f(BEFORE, "Before AMF") == "102126_10_1003"
    assert f(AFTER, "After AMF") == "102126_10_AMF_1004"
    assert f("112026_4_x_sham_1014", "After sham") == "112026_4_sham_1014"
    assert f("102026_1_Collagen_3mgml_other-timelaps_every1min_for_1hr_0001", "Before AMF") == "102026_1_0001"
    assert f("102126_10_1003", "Before AMF") == "102126_10_1003"
    for n in ("gel_z_AMF_1003", "102126_10_z_final", "102126_10"):       # nothing to shorten to: kept
        assert f(n, "After AMF") == n


def test_result_names_are_unique():
    d = core.result_names(["b/102126_1_b_7.nd2", "b/102126_1_a_7.nd2", "b/102126_1_a_AMF_7.nd2",
                           "b/102126_1_noAMF_8.nd2"], "AMF")
    assert d == {"102126_1_a_7": "102126_1_7", "102126_1_b_7": "102126_1_7-2", "102126_1_a_AMF_7": "102126_1_AMF_7",
                 "102126_1_noAMF_8": "102126_1_8"}


def _folder(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    for i, n in enumerate((BEFORE, AFTER)):
        a, _ = synth.stack(nz=2, seed=i, shape=(256, 256))
        synth.save_tif(str(d / f"{n}.tif"), a)
    return d


ARGS = ["--figures", "file,slices,slice_comparison", "--threshold", "0.1", "--hotspot", "none", "--no-progress",
        "--workers", "1"]


def _files(root):
    return sorted(os.path.relpath(os.path.join(p, f), root).replace(os.sep, "/") for p, _, fs in os.walk(root) for f in fs)


def _expected(n):
    return [f"{n}/{n}{x}" for x in (".png", "_slice_comparison.png", "_slice_distributions.png", "_summary.xlsx")] + \
        [f"{n}/slices/{n}_z{z:03d}.png" for z in (0, 1)]


def test_folder_run(tmp_path):
    d = _folder(tmp_path)
    core.main([str(d), *ARGS])
    res = d / "102126_results"
    got = _files(res)
    assert [f for f in got if "/" in f] == sorted(_expected("102126_10_1003") + _expected("102126_10_AMF_1004"))
    assert not any("Collagen" in f for f in got)
    per = pd.read_excel(res / "102126_summary.xlsx", sheet_name="per file")
    assert set(per["file"]) == {BEFORE, AFTER}                              # full names stay in the tables


def test_compact_and_single_file_run(tmp_path):
    d = _folder(tmp_path)
    core.main([str(d), *ARGS, "--averages-only"])
    assert {"102126_10_1003.png", "102126_10_AMF_1004.png"} <= set(_files(d / "102126_results"))
    core.main([str(d), *ARGS, "--file", AFTER])
    got = _files(d / "102126_results")
    assert set(_expected("102126_10_AMF_1004")) <= set(got) and not any("Collagen" in f for f in got)


def test_bad_slice_figures_are_redrawn_under_the_short_name(tmp_path):
    d = _folder(tmp_path)
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps({core.SQ.slice_key(AFTER, 0, 1): "dried"}))
    core.main([str(d), *ARGS, "--bad-slices", "drop", "--slice-labels", str(lab), "--min-good-slices", "0.1"])
    got = _files(d / "102126_results" / "102126_10_AMF_1004")
    assert "102126_10_AMF_1004_slice_comparison.png" not in got              # one image left: no comparison


def test_condition_set_in_the_app_wins(tmp_path):
    core.METADATA["files"] = {BEFORE: {"condition": "After AMF"}}
    assert core.result_names([BEFORE], "AMF") == {BEFORE: "102126_10_AMF_1003"}
