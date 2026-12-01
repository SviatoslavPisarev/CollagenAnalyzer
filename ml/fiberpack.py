"""Files exchanged with the iPad annotator (annotator/index.html).

Desktop → iPad: an image pack  (*.fiberpack.json)
    {"kind": "collagen-analyzer-fiber-pack", "version": 1, "app_version", "created",
     "images": [{"id", "name", "key": {"path", "t", "z"}, "px", "w", "h",
                 "image":  PNG data URL (8-bit grey, the flattened image as shown on the Fiber model page),
                 "labels": PNG data URL or null (strokes painted so far),
                 "model":  PNG data URL or null (mask of the current model, for correcting it)}]}
iPad → desktop: strokes  (*.strokes.json)
    {"kind": "collagen-analyzer-fiber-strokes", "version": 1, "created",
     "images": [{"id", "name", "key", "px", "w", "h", "labels": PNG data URL,
                 "source": "nd2" and "check": [36 raw values] for images opened from .nd2 files on the iPad}]}
    Images opened from .nd2 files on the iPad carry only the file name as key.path; the computer finds the file
    and checks with `check` (raw values on a 6 × 6 grid, see fingerprint()) that (t, z) is the same plane.

Labels PNG: the red channel holds 100 × the label of each pixel (0 = not painted, 100 = fiber, 200 =
background); alpha is 255 everywhere. Reading rounds to the nearest of 0 / 100 / 200, so small changes by
colour management cannot change a label.
"""
import base64
import io
import json
from datetime import datetime

import numpy as np

PACK_KIND = "collagen-analyzer-fiber-pack"
STROKES_KIND = "collagen-analyzer-fiber-strokes"
VERSION = 1


def _png(arr, mode):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr), mode).save(buf, "PNG", optimize=False, compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode(url):
    from PIL import Image
    if not url:
        return None
    data = url.split(",", 1)[1] if url.startswith("data:") else url
    return Image.open(io.BytesIO(base64.b64decode(data)))


def labels_png(lab):
    lab = np.asarray(lab, np.uint8)
    rgba = np.zeros(lab.shape + (4,), np.uint8)
    rgba[..., 0] = np.clip(lab, 0, 2) * 100
    rgba[..., 3] = 255
    return _png(rgba, "RGBA")


def labels_from_png(url):
    im = _decode(url)
    if im is None:
        return None
    a = np.asarray(im.convert("RGBA"))
    lab = np.clip(np.rint(a[..., 0] / 100.0), 0, 2).astype(np.uint8)
    lab[a[..., 3] == 0] = 0
    return lab


def gray_png(gray8):
    return _png(np.asarray(gray8, np.uint8), "L")


def mask_png(mask):
    return _png(np.asarray(mask, bool).astype(np.uint8) * 255, "L")


def image_id(path, t, z):
    return f"{path}|{int(t)}|{int(z)}"


def pack_entry(path, t, z, px, gray8, labels=None, mask=None, name=None):
    import os
    h, w = np.asarray(gray8).shape
    if labels is not None and np.asarray(labels).shape != (h, w):
        labels = None
    return dict(id=image_id(path, t, z), name=name or f"{os.path.basename(path)} · t {t} · z {z}",
                key=dict(path=str(path), t=int(t), z=int(z)), px=float(px), w=int(w), h=int(h),
                image=gray_png(gray8), labels=labels_png(labels) if labels is not None and np.any(labels) else None,
                model=mask_png(mask) if mask is not None else None)


def write_pack(path, entries, app_version=""):
    doc = dict(kind=PACK_KIND, version=VERSION, app_version=app_version,
               created=datetime.now().strftime("%Y-%m-%d %H:%M"), images=entries)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))
    return path


def read_strokes(path):
    """[{path, t, z, px, labels, check, name}] from a strokes file of the iPad annotator (or a pack, for its
    labels). check is None unless the image was opened from an .nd2 file on the iPad."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("kind") not in (STROKES_KIND, PACK_KIND):
        raise ValueError("not a strokes file of the Collagen Analyzer iPad annotator")
    if int(doc.get("version", 0)) > VERSION:
        raise ValueError("this strokes file was made by a newer version; update the app")
    out = []
    for im in doc.get("images", []):
        lab = labels_from_png(im.get("labels"))
        if lab is None:
            continue
        if lab.shape != (int(im["h"]), int(im["w"])):
            raise ValueError(f"{im.get('name')}: labels have the wrong size")
        k = im["key"]
        out.append(dict(path=str(k["path"]), t=int(k["t"]), z=int(k["z"]), px=float(im.get("px") or 0),
                        labels=lab, check=im.get("check"), name=im.get("name", "")))
    return out


def fingerprint(plane):
    """Raw values on a 6 × 6 grid (same positions as the iPad annotator's ND2.fingerprint)."""
    h, w = plane.shape
    return [float(plane[int((j + .5) * h / 6), int((i + .5) * w / 6)]) for j in range(6) for i in range(6)]


def match_planes(items, load):
    """Check items with a fingerprint against the real files.

    load(path) -> (stack (T, Z, Y, X), px). For each item: ok if the plane at (t, z) has the same fingerprint;
    otherwise the plane with that fingerprint is searched in the file (item gets the new t, z and moved=True);
    if none matches, bad=True. Items get px from the file. Returns {path: (stack, px)} of the loaded files."""
    loaded = {}
    for it in items:
        if it.get("check") is None:
            continue
        if it["path"] not in loaded:
            loaded[it["path"]] = load(it["path"])
        arr, px = loaded[it["path"]]
        it["px"] = px
        want = np.asarray(it["check"], float)
        if arr.shape[2:] != it["labels"].shape:
            it["bad"] = True
            continue
        ok = lambda t, z: np.allclose(fingerprint(arr[t, z]), want, rtol=0, atol=1e-3)   # noqa: E731
        if it["t"] < arr.shape[0] and it["z"] < arr.shape[1] and ok(it["t"], it["z"]):
            continue
        hit = next(((t, z) for t in range(arr.shape[0]) for z in range(arr.shape[1]) if ok(t, z)), None)
        if hit is None:
            it["bad"] = True
        else:
            it["t"], it["z"], it["moved"] = hit[0], hit[1], True
    return loaded
