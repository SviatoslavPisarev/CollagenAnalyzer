"""Quality check of single images: the z-slices of a stack or the time points of a time-lapse.

ml/qc.py judges whole files. Here every analysed image is judged on its own, so that a stack with a few
bad slices can lose those slices instead of being averaged with them or thrown away.

An image is bad when, in this order,
  1. you labelled it by hand (your label always wins, also when it says 'ok'),
  2. a built-in rule applies (RULES), or
  3. a trained model gives it a probability of at least CUTOFF.

What then happens is a setting of the run (MODES): only list the bad images, leave them out, or leave
out every gel that has one.
"""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

MODEL_KIND = "collagen-analyzer-slice-qc"
MODEL_VERSION = 1
CUTOFF = 0.5
MIN_GOOD = 0.5                       # a file with a smaller share of good images is marked 'check'
NEIGHBOURS = 3                       # images on each side that an image is compared with

MODES = {"report": "only list them (nothing is left out)",
         "drop": "leave out the bad slices, keep the gel",
         "gel": "leave out every gel that contains a bad slice"}

OK = "ok"
BAD_LABELS = ("dried", "blurred", "other problem")
LABELS = (OK,) + BAD_LABELS

# Fiber area is used only relative to the same stack: its absolute value is a result (AMF may change it).
FEATURES = [
    ("sharpness_vs_stack", "sharpness / median of the same file"),
    ("sharpness_vs_neighbours", f"sharpness / median of the {NEIGHBOURS} images on each side"),
    ("sharpness_vs_folder", "sharpness / median of all images in the folder"),
    ("reflectance_vs_stack", "mean reflectance / median of the same file"),
    ("reflectance_vs_neighbours", f"mean reflectance / median of the {NEIGHBOURS} images on each side"),
    ("reflectance_vs_folder", "mean reflectance / median of all images in the folder"),
    ("area_vs_stack", "fiber area / median of the same file"),
    ("edge_center_ratio", "brightness of the outer band / centre"),
    ("edge_center_dev", "|log(edge_center_ratio)|: 0 = even, larger = uneven edges"),
    ("saturated_pct", "% of pixels at the maximum value"),
    ("thr_sensitivity", "(area at -10 % threshold - area at +10 %) / area"),
    ("tile_cv", "tile CV (patchiness)"),
    ("bad_tiles_pct", "% of tiles flagged dark or blurred"),
]
FEATURE_KEYS = [k for k, _ in FEATURES]

# Blur and brightness are compared with the neighbouring images, because both change slowly with depth
# in a good stack.
RULES = [
    ("sharpness_vs_neighbours", lambda v: v < 0.5, "suddenly blurred (sharpness < 0.5 x neighbouring images)"),
    ("reflectance_vs_neighbours", lambda v: v < 0.5, "suddenly dim (reflectance < 0.5 x neighbouring images)"),
    ("reflectance_vs_neighbours", lambda v: v > 2, "suddenly bright (reflectance > 2 x neighbouring images)"),
    ("edge_center_dev", lambda v: v > math.log(1.5), "uneven edges, possible drying (edge/centre brightness "
                                                      "outside 0.67-1.5)"),
    ("saturated_pct", lambda v: v > 0.5, "saturated (> 0.5 % of pixels at the maximum)"),
    ("bad_tiles_pct", lambda v: v > 20, "> 20 % of tiles dark or blurred"),
]

KEY = ["file", "t_index", "z_index"]


def slice_key(file, t, z):
    return f"{file}|{int(t)}|{int(z)}"


# ------------------------------------------------------------------------------------------- features
def _vs_neighbours(v):
    """Each value divided by the median of up to NEIGHBOURS values on each side (not itself)."""
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        nb = np.r_[v[max(i - NEIGHBOURS, 0):i], v[i + 1:i + 1 + NEIGHBOURS]]
        nb = nb[np.isfinite(nb)]
        if len(nb) >= 2 and np.median(nb) > 0:
            out[i] = v[i] / np.median(nb)
    return out


def _ratio(v, ref):
    return v / ref.where(ref > 0)


def slice_features(per):
    """FEATURES of every row of the per-slice table of one folder (same index as per)."""
    f = pd.DataFrame(index=per.index)
    by_file = per.groupby("file", sort=False)
    for name, col in (("sharpness", "qc_sharpness"), ("reflectance", "mean_reflectance")):
        v = per[col].astype(float)
        f[f"{name}_vs_stack"] = _ratio(v, by_file[col].transform("median").astype(float))
        med = v.median()
        f[f"{name}_vs_folder"] = v / med if med > 0 else np.nan
        nb = pd.Series(np.nan, index=per.index)
        for _, d in by_file:
            # neighbours in time (same depth) for a time-lapse, in depth (same time point) for a z-stack
            along, fixed = (("t_index", "z_index") if d["t_index"].nunique() > 1 else ("z_index", "t_index"))
            for _, g in d.groupby(fixed, sort=False):
                g = g.sort_values(along)
                nb.loc[g.index] = _vs_neighbours(g[col])
        f[f"{name}_vs_neighbours"] = nb
    area = per["area_frac_pct"].astype(float)
    f["area_vs_stack"] = _ratio(area, by_file["area_frac_pct"].transform("median").astype(float))
    r = per["qc_edge_center_ratio"].astype(float)
    f["edge_center_ratio"] = r
    f["edge_center_dev"] = np.abs(np.log(r.where(r > 0)))
    f["saturated_pct"] = per["qc_saturated_pct"].astype(float)
    f["thr_sensitivity"] = ((per["area_frac_pct_thr_minus10pct"] - per["area_frac_pct_thr_plus10pct"])
                            / area.where(area > 0))
    f["tile_cv"] = per["tile_cv"].astype(float)
    f["bad_tiles_pct"] = per["qc_bad_tiles_pct"].astype(float) if "qc_bad_tiles_pct" in per else np.nan
    return f[FEATURE_KEYS]


# --------------------------------------------------------------------------------------------- assess
def read_labels(path):
    """{slice_key: label} written by the app; unknown labels are ignored."""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return {str(k): v for k, v in d.items() if v in LABELS}


def assess(per, model_path=None, labels=None, log=print):
    """Judge every image of one folder. Returns the 'slice quality' table (same index as per)."""
    labels = labels or {}
    f = slice_features(per)
    q = per[[c for c in ("date", "sample", "file", "condition", "series", "t_index", "time_s", "z_index", "z_um")
             if c in per]].copy()
    p = np.full(len(per), np.nan)
    if model_path:
        try:
            m = load_model(model_path)
            p = predict(m, f)
            log(f"slice model {model_path}: trained on {m['n_ok']} ok + {m['n_problem']} bad images "
                f"from {m['n_gels']} gels")
        except Exception as e:
            log(f"  WARNING: slice model not used ({e})")
    status, reasons, hand = [], [], []
    for i, (_, row) in enumerate(f.iterrows()):
        r = q.iloc[i]
        lab = labels.get(slice_key(r["file"], r["t_index"], r["z_index"]), "")
        why = [t for k, test, t in RULES if np.isfinite(row[k]) and test(row[k])]
        if np.isfinite(p[i]) and p[i] >= CUTOFF:
            why.append(f"slice model: likely problem (p = {p[i]:.2f})")
        if lab == OK:
            why = []
        elif lab:
            why = [f"labelled by hand: {lab}"]
        status.append("bad" if why else "ok")
        reasons.append("; ".join(why))
        hand.append(lab)
    q["slice_status"], q["slice_reasons"], q["slice_label"], q["slice_ml_p_problem"] = status, reasons, hand, p
    q["used"] = "yes"
    return q.join(f)


def apply_mode(q, mode, min_good=MIN_GOOD):
    """Decide what the bad images of table q (assess) lead to. Sets q['used'] and returns
    (boolean Series: rows of the analysis to keep, {file: [flag text]})."""
    bad = q["slice_status"].eq("bad")
    keep, flags = pd.Series(True, index=q.index), {}
    if mode == "gel":
        for (_, _), g in q.groupby(["date", "sample"], sort=False):
            n = int(bad[g.index].sum())
            if n:
                for f in g["file"].unique():
                    flags.setdefault(f, []).append(f"the gel has {n} bad image(s)")
                q.loc[g.index, "used"] = "no (gel left out)"
    elif mode == "drop":
        for f, g in q.groupby("file", sort=False):
            b = bad[g.index]
            if not b.any():
                continue
            good = 1 - b.mean()
            if good < min_good:
                flags.setdefault(f, []).append(f"only {int((~b).sum())} of {len(b)} images are good")
            if good > 0:
                keep[g.index[b]] = False
                q.loc[g.index[b], "used"] = "no"
            else:                              # nothing left to average: keep the numbers, mark the file
                q.loc[g.index, "used"] = "no (file left out)"
    return keep, flags


def settings_rows(mode, model_path, n_labels, min_good):
    rows = [("bad_slices", mode, MODES[mode]),
            ("slice_rules", "; ".join(t for _, _, t in RULES), "built-in rules for single images"),
            ("slice_labels", n_labels, "images labelled by hand on this computer (a label overrides rules and model)")]
    if mode == "drop":
        rows.append(("min_good_slices", min_good, "files with a smaller share of good images are marked 'check'"))
    if model_path:
        try:
            m = load_model(model_path)
            desc = (f"trained {m['created']} on {m['n_ok']} ok + {m['n_problem']} bad images from {m['n_gels']} gels; "
                    f"cross-validated balanced accuracy (whole gels held out) {m['cv_balanced_accuracy']}")
        except Exception as e:
            desc = f"could not be read: {e}"
        rows.append(("slice_model", model_path, desc))
    return rows


# --------------------------------------------------------------------------------------------- model
def _weights(y, gels):
    """Both classes weigh the same, and so do the gels within a class: neighbouring slices are near copies,
    so a gel with 60 labelled slices must not outvote one with 5."""
    s = pd.Series(1.0, index=pd.MultiIndex.from_arrays([y, gels]))
    n_slices = s.groupby(level=[0, 1]).transform("sum").to_numpy()
    n_gels = pd.Series(gels).groupby(np.asarray(y)).transform("nunique").to_numpy()
    w = 1 / (n_slices * n_gels)
    return w * len(w) / w.sum()


def train(X, y, gels, seed=0):
    """Random forest on the FEATURES of labelled images. y: 1 = bad, 0 = ok; gels: gel of each image.
    Cross-validation holds out whole gels. cv_pred is -1 for images that could not be tested."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    X = X[FEATURE_KEYS].astype(float).reset_index(drop=True)
    y, gels = np.asarray(y, int), np.asarray(gels, str)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 < 5 or n0 < 5:
        raise ValueError(f"label at least 5 ok and 5 bad images first (have {n0} ok, {n1} bad)")

    def fit(i):
        m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed))
        return m.fit(X.iloc[i], y[i], randomforestclassifier__sample_weight=_weights(y[i], gels[i]))
    g1, g0 = len(set(gels[y == 1])), len(set(gels[y == 0]))
    pred, k = np.full(len(y), -1), min(5, g0, g1)
    if k >= 2:
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, gels):
            if len(set(y[tr])) == 2:
                pred[te] = fit(tr).predict(X.iloc[te])
    t = pred >= 0
    tested = len(set(y[t])) == 2
    model = fit(np.arange(len(y)))
    return dict(pipeline=model, features=list(FEATURE_KEYS), kind=MODEL_KIND, version=MODEL_VERSION,
                created=datetime.now().strftime("%Y-%m-%d %H:%M"), n_ok=n0, n_problem=n1,
                n_gels=len(set(gels)), n_gels_problem=g1, n_gels_ok=g0,
                cv_balanced_accuracy=round(float(balanced_accuracy_score(y[t], pred[t])), 3) if tested else None,
                cv_confusion=confusion_matrix(y[t], pred[t], labels=[0, 1]).tolist() if tested else None,
                cv_pred=pred.tolist(),
                importances=sorted(zip(FEATURE_KEYS, map(float, model[-1].feature_importances_)),
                                   key=lambda v: -v[1]))


def save_model(path, m):
    import joblib
    import sklearn
    joblib.dump({**{k: v for k, v in m.items() if k != "cv_pred"}, "sklearn_version": sklearn.__version__}, path)
    return path


def load_model(path):
    """Load a model saved by save_model. Only load model files you made yourself: the format can run code."""
    import joblib
    m = joblib.load(path)
    if not isinstance(m, dict) or m.get("kind") != MODEL_KIND:
        raise ValueError("not a Collagen Analyzer slice model")
    return m


def predict(m, feats):
    return m["pipeline"].predict_proba(feats.reindex(columns=m["features"]).astype(float))[:, 1]
