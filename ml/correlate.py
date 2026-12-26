"""Strongest correlations in the tile tables (used by the Patterns page).

Four levels. The gel is the replicate at every level: tiles, images of one stack and the Before and
After files of one gel are not independent, so they never count as separate samples.

  settings   AMF/NC settings vs the change after AMF (after − before, one value per gel; sham gels are
             left out): what drives remodeling. Changes of the tile-type shares are included once tile
             types have been found.
  files      metric vs metric, one value per gel (mean of its files).
  tiles      metric vs metric inside each image (tile by tile): ρ of every image, averaged per gel.
  depth      metric vs depth z inside each z-stack (image means): ρ of every stack, averaged per gel.

Spearman's ρ (rank correlation: any monotonic relation, robust to outliers) is used throughout.
p-values do not rely on large samples:
  settings, files   permutation test: how often does shuffling the gels give a ρ at least as large?
                    (all orders up to 8 gels, 9999 random ones above)
  tiles, depth      sign-flip test of the mean ρ per gel against 0 (all sign patterns up to 14 gels)
The smallest p that is possible with the given gels is kept (p_min): with fewer than 5 (settings, files)
or 6 gels (tiles, depth) p < 0.05 cannot be reached, however strong the correlation looks.
p-values are corrected for the number of pairs tested (Benjamini–Hochberg q). Ranking is by |ρ|;
with few samples a large |ρ| can still be chance, so q and n are shown next to it.
"""
import itertools
from functools import lru_cache

import numpy as np
import pandas as pd

from ml import patterns as PT
from ml import planner as PL

LEVELS = [("settings", "Settings vs change after AMF (per gel)"),
          ("files", "Metric vs metric (per gel)"),
          ("tiles", "Metric vs metric (inside images)"),
          ("depth", "Metric vs depth z (per z-stack)")]
# pairs that move together because of how they are measured, not because of the biology
LINKED = {frozenset(p) for p in [("area_frac_pct", "length_density_um_per_um2"),
                                  ("area_frac_pct", "pore_lt_mean_um"),
                                  ("length_density_um_per_um2", "pore_lt_mean_um"),
                                  ("area_frac_pct", "fiber_lt_mean_um"),
                                  ("order_S", "coherency"),
                                  ("mean_reflectance", "area_frac_pct")]}


def label(col):
    """Readable name of a metric, setting or type-share column."""
    if col in PT.FEAT:
        return PT.FEAT[col][1]
    if col.startswith("d_") and col[2:] in PT.FEAT:
        return "Δ " + PT.FEAT[col[2:]][1]
    if col.startswith("cluster_") and col.endswith("_change_pp"):
        return f"Δ share of type {col.split('_')[1]} (pp)"
    if col in PL.VAR:
        return PL.VAR[col][2] + (f" ({PL.VAR[col][3]})" if PL.VAR[col][3] else "")
    if col == "z_um":
        return "depth z (µm)"
    return col


def strength(r):
    a = abs(r)
    return "very strong" if a >= 0.8 else "strong" if a >= 0.6 else "moderate" if a >= 0.4 else "weak"


def bh(p):
    """Benjamini–Hochberg q-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    o = np.argsort(pv)
    m = len(pv)
    adj = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    q[ok] = out
    return q


@lru_cache(maxsize=32)
def _orders(n):
    """Permutations of n items (rows): all of them up to n = 8, else 9999 random ones and the original order."""
    if n <= 8:
        return np.array(list(itertools.permutations(range(n))))
    rng = np.random.default_rng(0)
    return np.vstack([np.arange(n), *(rng.permutation(n) for _ in range(9999))])


@lru_cache(maxsize=32)
def _signs(n):
    """Sign patterns of n values (rows): all of them up to n = 14, else 9999 random ones and all plus."""
    if n <= 14:
        return np.array(list(itertools.product((1, -1), repeat=n)))
    return np.vstack([np.ones(n, int), np.random.default_rng(0).choice((1, -1), (9999, n))])


def _spearman(x, y):
    """Spearman's rho, its permutation p-value (two-sided) and the smallest p possible with these values."""
    from scipy.stats import rankdata
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    if not norm > 0:
        return np.nan, np.nan, np.nan
    r = float((a * b).sum() / norm)
    null = np.abs(b[_orders(len(a))] @ a) / norm
    top = float(np.abs(np.sort(a) @ np.sort(b)) / norm), float(np.abs(np.sort(a) @ np.sort(b)[::-1]) / norm)
    p_min = max(float(np.mean(null >= max(top) - 1e-9)), 1 / len(null))
    return r, float(np.mean(null >= abs(r) - 1e-9)), p_min


def _rho_z(x, y):
    """Spearman's rho alone (one stack; its own p-value is not used)."""
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0])


def _sign_flip_p(v):
    """Two-sided p of mean(v) = 0 when every value could as well have the opposite sign (one value per gel)."""
    v = np.asarray(v, float)
    null = np.abs(_signs(len(v)) @ v)
    return float(np.mean(null >= abs(v.sum()) - 1e-9))


def _gel_key(df):
    """date | sample | tile table: identifies a gel. Files without a sample stand for themselves."""
    own = df["file"].astype(str) if "file" in df else pd.Series("", index=df.index)
    smp = df["sample"].astype(str) if "sample" in df else own
    date = df["date"].astype(str) if "date" in df else pd.Series("", index=df.index)
    src = df["_tiles_csv"].astype(str) if "_tiles_csv" in df else pd.Series("", index=df.index)
    return date + "|" + smp + "|" + src


def _per_gel_row(x, y, rhos, gels, linked, what):
    """One result row from the rho of every image or stack: averaged per gel, sign-flip test over the gels."""
    g = pd.Series(rhos, dtype=float).groupby(np.asarray(gels, dtype=object)).mean().to_numpy()
    m, n = float(g.mean()), len(g)
    k = int((np.sign(g) == np.sign(m)).sum()) if m else 0
    return (x, y, m, n, _sign_flip_p(g), linked, "gels", f"same sign in {k} of {n} gels ({len(rhos)} {what})",
            2 / 2 ** n if n <= 14 else 1e-4)


def _finish(rows, hide_linked):
    t = pd.DataFrame(rows, columns=["x", "y", "rho", "n", "p", "linked", "unit_of_n", "extra", "p_min"])
    if t.empty:
        return t
    if hide_linked:
        t = t[~t["linked"]]
    t = t[np.isfinite(t["rho"])].copy()
    t["q"] = bh(t["p"])
    t["strength"] = [strength(r) for r in t["rho"]]
    t["x_label"] = [label(c) for c in t["x"]]
    t["y_label"] = [label(c) for c in t["y"]]
    t = t.reindex(t["rho"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return t


# ---------------------------------------------------------------- tables
def settings_of(df):
    """The AMF/NC settings as shown values (columns named by the planner's keys)."""
    out = pd.DataFrame(index=df.index)
    for key, col, *_ in PL.VARIABLES:
        if col in df:
            out[key] = PL._value(key, df[col])
    return out


def file_table(tiles, features):
    """One row per file: the mean of each metric over its tiles, with the file's labels and settings."""
    g = tiles.groupby("file", sort=False)
    info = g[[c for c in ("date", "sample", "condition", "arm", "_tiles_csv") if c in tiles]].first()
    means = g[features].agg(lambda s: pd.to_numeric(s, errors="coerce").mean())
    sets = settings_of(g.first())
    out = info.join(means).join(sets)
    out["n_tiles"] = g.size()
    return out.reset_index()


def sample_changes(ft, features, change=None):
    """One row per sample with a Before- and an After-AMF file: after − before mean of each metric (d_<metric>),
    the sample's settings (from its After file), and the type-share changes if `change` (patterns.paired_change)
    is given."""
    key = _gel_key(ft)
    setcols = [k for k in PL.VAR if k in ft]
    rows = []
    for _, g in ft.groupby(key, sort=False):
        b = g[g["condition"].astype(str).eq("Before AMF")]
        a = g[g["condition"].astype(str).eq("After AMF")]            # sham gels had no field
        if b.empty or a.empty:
            continue
        r = dict(sample=g["sample"].iloc[0], date=g["date"].iloc[0],
                 arm=str(a["arm"].iloc[0]) if "arm" in a else "")
        for f in features:
            r["d_" + f] = float(a[f].mean() - b[f].mean())
        for k in setcols:
            v = a[k].dropna()
            r[k] = float(v.iloc[0]) if v.nunique() == 1 else np.nan   # exposed at several settings: not usable
        rows.append(r)
    ch = pd.DataFrame(rows)
    if change is not None and len(change) and len(ch):
        cc = [c for c in change.columns if c.endswith("_change_pp")]
        ch = ch.merge(change[["sample", "date"] + cc].astype({"sample": str, "date": str}),
                      on=["sample", "date"], how="left")
    return ch


# ---------------------------------------------------------------- levels
def by_settings(tiles, features, change=None, min_n=4, hide_linked=True):
    ft = file_table(tiles, features)
    ch = sample_changes(ft, features, change)
    if ch.empty:
        return _finish([], hide_linked), ch
    xs = [k for k in PL.VAR if k in ch and ch[k].nunique(dropna=True) >= 2]
    ys = ["d_" + f for f in features] + [c for c in ch.columns if c.endswith("_change_pp")]
    rows = []
    for x in xs:
        for y in ys:
            d = ch[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(d) < min_n or d[x].nunique() < 2 or d[y].nunique() < 2:
                continue
            r, p, p_min = _spearman(d[x], d[y])
            rows.append((x, y, r, len(d), p, False, "gels", f"{d[x].nunique()} levels", p_min))
    return _finish(rows, hide_linked), ch


def gel_table(ft, features):
    """One row per gel: the mean of each metric over the gel's files (Before and After together)."""
    g = ft.groupby(_gel_key(ft), sort=False)
    out = g[[c for c in ("date", "sample") if c in ft]].first().join(g[features].mean())
    out["n_files"] = g.size()
    return out.reset_index(drop=True)


def between_files(tiles, features, min_n=5, hide_linked=True):
    ft = gel_table(file_table(tiles, features), features)
    rows = []
    for i, x in enumerate(features):
        for y in features[i + 1:]:
            d = ft[[x, y]].dropna()
            if len(d) < min_n or d[x].nunique() < 3 or d[y].nunique() < 3:
                continue
            r, p, p_min = _spearman(d[x], d[y])
            rows.append((x, y, r, len(d), p, frozenset((x, y)) in LINKED, "gels", "", p_min))
    return _finish(rows, hide_linked), ft


def inside_images(tiles, features, min_tiles=15, hide_linked=True):
    """Per image Spearman matrix of the tile metrics; per pair: mean ρ over gels (images averaged per gel)."""
    keys = [c for c in ("file", "t_index", "z_index") if c in tiles]
    per, gels = {}, {}                         # (x, y) -> ρ of every image, and the gel of every image
    for _, g in tiles.groupby(keys, sort=False):
        X = g[features].apply(pd.to_numeric, errors="coerce").dropna()
        if len(X) < min_tiles:
            continue
        gel = _gel_key(g.iloc[:1]).iloc[0]
        R = X.rank().to_numpy(float)
        sd = R.std(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.corrcoef(R, rowvar=False) if len(features) > 1 else np.ones((1, 1))
        for i, x in enumerate(features):
            for j in range(i + 1, len(features)):
                if sd[i] > 0 and sd[j] > 0 and np.isfinite(C[i, j]):
                    per.setdefault((x, features[j]), []).append(C[i, j])
                    gels.setdefault((x, features[j]), []).append(gel)
    rows = []
    for (x, y), v in per.items():
        rows.append(_per_gel_row(x, y, v, gels[(x, y)], frozenset((x, y)) in LINKED, "images"))
    return _finish(rows, hide_linked), per


def with_depth(tiles, features, min_z=4, hide_linked=True):
    """Per z-stack: ρ of each metric's image mean with z; mean over gels (stacks averaged per gel)."""
    if "z_um" not in tiles:
        return _finish([], hide_linked), {}
    t = tiles.copy()
    t["z_um"] = pd.to_numeric(t["z_um"], errors="coerce")
    img = t.groupby(["file", "z_um"])[features].agg(lambda s: pd.to_numeric(s, errors="coerce").mean())
    img = img.reset_index()
    per = {}                                   # metric -> list of (file, ρ, condition)
    gel_of = _gel_key(t).groupby(t["file"]).first()
    cond = t.groupby("file")["condition"].first() if "condition" in t else pd.Series(dtype=str)
    for fname, g in img.groupby("file", sort=False):
        if g["z_um"].nunique() < min_z:
            continue
        for f in features:
            d = g[["z_um", f]].dropna()
            if len(d) >= min_z and d[f].nunique() > 1:
                per.setdefault(f, []).append((fname, _rho_z(d["z_um"], d[f]), str(cond.get(fname, ""))))
    rows = []
    for f, lst in per.items():
        ok = [(r, gel_of[name]) for name, r, _ in lst if np.isfinite(r)]
        if ok:
            rows.append(_per_gel_row("z_um", f, [r for r, _ in ok], [g for _, g in ok], False, "stacks"))
    return _finish(rows, hide_linked), (img, per)


def run(level, tiles, features, change=None, hide_linked=True):
    """Ranked table for one level, plus the data behind it (for plotting)."""
    if level == "settings":
        return by_settings(tiles, features, change, hide_linked=hide_linked)
    if level == "files":
        return between_files(tiles, features, hide_linked=hide_linked)
    if level == "tiles":
        return inside_images(tiles, features, hide_linked=hide_linked)
    if level == "depth":
        return with_depth(tiles, features, hide_linked=hide_linked)
    raise ValueError(level)


def headline(t, top=3, q_max=0.1):
    """Plain-language list of the strongest correlations (list of strings)."""
    if t is None or t.empty:
        return []
    out = []
    for _, r in t.head(top).iterrows():
        sure = ("too few gels to tell" if r["p_min"] > 0.05 else
                "unlikely to be chance" if r["q"] < 0.05 else "possibly real" if r["q"] < q_max
                else "could be chance")
        direction = "goes up" if r["rho"] > 0 else "goes down"
        out.append(f"{r['y_label']} {direction} with {r['x_label']}: ρ = {r['rho']:+.2f} ({r['strength']}, "
                   f"n = {int(r['n'])} {r['unit_of_n']}, q = {r['q']:.2g} — {sure})")
    return out
