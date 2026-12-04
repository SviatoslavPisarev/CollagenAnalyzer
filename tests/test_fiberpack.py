"""Files exchanged with the iPad annotator: pack (desktop → iPad) and strokes (iPad → desktop)."""
import json

import numpy as np
import pytest

pytest.importorskip("PIL")
from ml import fiberpack as FP  # noqa: E402


def test_labels_roundtrip():
    rng = np.random.default_rng(0)
    lab = rng.integers(0, 3, (37, 53)).astype(np.uint8)
    assert np.array_equal(FP.labels_from_png(FP.labels_png(lab)), lab)


def test_pack_and_strokes(tmp_path):
    gray = (np.arange(40 * 60) % 256).reshape(40, 60).astype(np.uint8)
    lab = np.zeros((40, 60), np.uint8)
    lab[5:8, 10:30] = 1
    lab[20:25, 40:45] = 2
    e = FP.pack_entry("/data/112726_01_x.nd2", 0, 3, 0.1, gray, labels=lab, mask=gray > 100)
    assert e["id"] == "/data/112726_01_x.nd2|0|3" and e["labels"] and e["model"]
    p = FP.write_pack(tmp_path / "a.fiberpack.json", [e, FP.pack_entry("/data/b.tif", 0, 0, 0.2, gray)],
                      app_version="1.3")
    doc = json.loads(p.read_text())
    assert doc["kind"] == FP.PACK_KIND and len(doc["images"]) == 2 and doc["images"][1]["labels"] is None
    # what the iPad sends back
    s = dict(kind=FP.STROKES_KIND, version=1, images=[dict(id=e["id"], name=e["name"], key=e["key"], px=0.1, w=60,
                                                           h=40, labels=FP.labels_png(lab))])
    (tmp_path / "b.strokes.json").write_text(json.dumps(s))
    (it,) = FP.read_strokes(tmp_path / "b.strokes.json")
    assert (it["path"], it["t"], it["z"], it["px"]) == ("/data/112726_01_x.nd2", 0, 3, 0.1)
    assert np.array_equal(it["labels"], lab) and it["check"] is None
    assert len(FP.read_strokes(p)) == 1                    # a pack's own labels can be read back too


def test_rejects_other_json(tmp_path):
    (tmp_path / "x.json").write_text('{"kind": "something else"}')
    with pytest.raises(ValueError):
        FP.read_strokes(tmp_path / "x.json")


def test_nd2_planes_checked_by_fingerprint(tmp_path):
    """Strokes painted on an .nd2 opened on the iPad: the plane is checked (and found) in the real file."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from nd2synth import write_nd2
    import collagen_core as core
    rng = np.random.default_rng(1)
    fr = rng.integers(0, 4000, (12, 40, 50, 1))
    p = write_nd2(tmp_path / "x.nd2", fr, [(1, 3), (4, 4)], px=0.2)
    arr, px, _, _ = core.load_stack(str(p))
    lab = np.zeros((40, 50), np.uint8)
    lab[5:9, 5:30] = 1
    good = dict(path=str(p), t=1, z=2, px=0.0, labels=lab, check=FP.fingerprint(arr[1, 2]))
    wrong = dict(path=str(p), t=0, z=0, px=0.0, labels=lab, check=FP.fingerprint(arr[2, 3]))
    alien = dict(path=str(p), t=0, z=1, px=0.0, labels=lab, check=[1.0] * 36)
    plain = dict(path=str(p), t=0, z=1, px=0.3, labels=lab, check=None)
    FP.match_planes([good, wrong, alien, plain], lambda q: core.load_stack(q)[:2])
    assert (good["t"], good["z"], good.get("moved"), good["px"]) == (1, 2, None, 0.2)
    assert (wrong["t"], wrong["z"], wrong["moved"]) == (2, 3, True)
    assert alien["bad"] and plain["px"] == 0.3 and "bad" not in plain
