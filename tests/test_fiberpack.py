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
    (path, t, z, px, got), = FP.read_strokes(tmp_path / "b.strokes.json")
    assert (path, t, z, px) == ("/data/112726_01_x.nd2", 0, 3, 0.1) and np.array_equal(got, lab)
    assert len(FP.read_strokes(p)) == 1                    # a pack's own labels can be read back too


def test_rejects_other_json(tmp_path):
    (tmp_path / "x.json").write_text('{"kind": "something else"}')
    with pytest.raises(ValueError):
        FP.read_strokes(tmp_path / "x.json")
