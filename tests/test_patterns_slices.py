"""Patterns page: only good gels, or all gels without their bad slices."""
import pandas as pd
import pytest

from ml import patterns as PT
from ml import sliceqc as SQ

BAD = {("a_after", 2), ("b", 0), ("b", 1)}


def data(files=(("a_before", "1_1"), ("a_after", "1_1"), ("b", "1_2"), ("c", "1_3"), ("d", "1_4")), n=4):
    s = pd.DataFrame([dict(date="1", sample=g, file=f, t_index=0, z_index=z, bad=(f, z) in BAD)
                      for f, g in files for z in range(n)])
    t = pd.concat([s.drop(columns="bad").assign(tile_row=0, tile_col=c, qc_status="ok", tile_flag="")
                   for c in range(3)], ignore_index=True)
    return t, s


def kept(sel):
    return set(zip(sel["file"], sel["z_index"]))


def test_all_changes_nothing():
    t, s = data()
    assert len(PT.select(t, slices=s)[0]) == len(t)


def test_drop_leaves_out_only_the_bad_slices():
    t, s = data()
    sel, notes = PT.select(t, slice_mode="drop", slices=s)
    assert kept(sel) == kept(t) - BAD and sel["file"].nunique() == 5
    assert "3 bad slice(s)" in notes[0]


def test_good_leaves_out_before_and_after_of_a_gel():
    t, s = data()
    assert set(PT.select(t, slice_mode="good", slices=s)[0]["file"]) == {"c", "d"}


def test_gel_is_not_good_when_the_run_already_dropped_its_bad_slice():
    t, s = data()
    t = t[[(f, z) not in BAD for f, z in zip(t["file"], t["z_index"])]]
    assert set(PT.select(t, slice_mode="good", slices=s)[0]["file"]) == {"c", "d"}


def test_later_labels_win():
    t, s = data()
    lab = {SQ.slice_key("a_after", 0, 2): "ok", SQ.slice_key("c", 0, 3): "dried"}
    assert set(PT.select(t, slice_mode="good", slices=s, labels=lab)[0]["file"]) == {"a_before", "a_after", "d"}
    assert kept(PT.select(t, slice_mode="drop", slices=s, labels=lab)[0]) == kept(t) - {("b", 0), ("b", 1), ("c", 3)}


def test_unchecked_files():
    t, s = data()
    s = s[s["file"] != "d"]
    sel, notes = PT.select(t, slice_mode="good", slices=s)
    assert set(sel["file"]) == {"c"} and any("never checked" in n for n in notes)
    assert "d" in set(PT.select(t, slice_mode="drop", slices=s)[0]["file"])


@pytest.mark.parametrize("flags,back", [("the gel has 1 bad image(s)", True),
                                        ("uneven edges; the gel has 1 bad image(s)", False)])
def test_files_flagged_only_for_their_gel_come_back(tmp_path, flags, back):
    t, s = data()
    t.loc[t["sample"].eq("1_1"), "qc_status"] = "check"
    csv = str(tmp_path / "120126_tiles.csv")
    t.to_csv(csv, index=False)
    with pd.ExcelWriter(str(tmp_path / "120126_summary.xlsx")) as x:
        s.assign(slice_status=s["bad"].map({True: "bad", False: "ok"})).to_excel(x, sheet_name="slice quality",
                                                                             index=False)
        pd.DataFrame(dict(file=["a_before", "a_after", "c"], qc_flags=[flags, flags, None])).to_excel(
            x, sheet_name="quality", index=False)
    sl, og = PT.load_slices(csv)
    sel = PT.select(PT.load_tiles([csv]), slice_mode="drop", slices=sl, only_gel=og)[0]
    assert ("a_after" in set(sel["file"])) == back
    assert ("a_after", 2) not in kept(sel)
    assert "a_after" not in set(PT.select(PT.load_tiles([csv]))[0]["file"])       # default: as before


def test_no_spreadsheet(tmp_path):
    sl, og = PT.load_slices(str(tmp_path / "120126_tiles.csv"))
    assert not len(sl) and not og


def test_dates_with_a_leading_zero():
    """A tile table read back from CSV has lost the 0 of 010527; the spreadsheet has not."""
    t, s = data()
    sel = PT.select(t.assign(date="10527"), slice_mode="good", slices=s.assign(date="010527"))[0]
    assert set(sel["file"]) == {"c", "d"}


def test_same_file_name_in_two_folders():
    t, s = data()
    two = pd.concat([t.assign(_src="A"), t.assign(_src="B")], ignore_index=True)
    both = pd.concat([s.assign(_src="A"), s.assign(_src="B", bad=False)], ignore_index=True)
    keep, notes = PT.slice_filter(two, "good", both)
    assert set(two[keep & two["_src"].eq("A")]["file"]) == {"c", "d"} and two[keep]["_src"].eq("B").sum() == len(t)
    assert notes[0].startswith("6 of 8 gel(s)")
    keep, _ = PT.slice_filter(two, "drop", both)
    assert (~keep).sum() == 3 * len(BAD)
