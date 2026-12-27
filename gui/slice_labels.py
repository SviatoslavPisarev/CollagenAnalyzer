"""Quality check page, 'Single slices': look at each z-slice / time point, label it, train the slice model."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal, QRectF, QSettings, QStandardPaths
from PySide6.QtGui import QBrush, QColor, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QGraphicsPixmapItem, QGraphicsScene,
                               QGraphicsView, QHeaderView, QLabel, QMessageBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import collagen_core as core
from ml import sliceqc as SQ
from .page_fibermodel import _gray_qimage
from .page_params import Task
from .widgets import Card, button, hint, hbox
from . import style

SHEET = "slice quality"
DATE_SUMMARY = re.compile(r"^(\d{6}(-\d{6})?|other)_summary\.xlsx$")
CLEAR = ""                                             # no label: not used for training


def _data_dir():
    return QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or os.path.expanduser("~")


def labels_path():
    """All slice labels of this computer; the engine reads this file (--slice-labels)."""
    return os.path.join(_data_dir(), "slice_labels.json")


def load_labels():
    try:
        return SQ.read_labels(labels_path())
    except (OSError, ValueError, AttributeError):
        return {}


def save_labels(labels):
    os.makedirs(_data_dir(), exist_ok=True)
    tmp = labels_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(labels, fh)
    os.replace(tmp, labels_path())


def read_slices(path):
    try:
        q = pd.read_excel(path, sheet_name=SHEET, dtype={"date": str, "sample": str, "file": str})
    except ValueError as e:
        raise ValueError(f"{os.path.basename(path)} has no ‘{SHEET}’ sheet — analyse the files again with this "
                         "version of the app") from e
    for c in ("slice_reasons", "path"):
        q[c] = q[c].fillna("").astype(str)
    return q


class ImageView(QGraphicsView):
    """Image; wheel = zoom, drag = move."""

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#111"))
        self.setMinimumSize(360, 360)
        self.zoomed = False

    def set_image(self, gray):
        new = self.item.pixmap().isNull() or self.item.pixmap().height() != gray.shape[0]
        self.item.setPixmap(QPixmap.fromImage(_gray_qimage(gray)))
        self.scene().setSceneRect(QRectF(0, 0, gray.shape[1], gray.shape[0]))
        if new or not self.zoomed:                     # keep the zoom while stepping through a stack
            self.fit()

    def clear(self):
        self.item.setPixmap(QPixmap())

    def fit(self):
        self.zoomed = False
        self.resetTransform()
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self.zoomed:
            self.fit()

    def wheelEvent(self, e):
        self.zoomed = True
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)


class SlicePanel(QWidget):
    model_saved = Signal(str)

    def __init__(self, params_page, parent=None):
        super().__init__(parent)
        self.params_page = params_page
        self.q = pd.DataFrame()
        self.labels = load_labels()
        self.result, self.cv = None, {}
        self.stack = (None, None, 0, 1)                # path, array, display limits
        self.folders = []                              # extra places to look for moved images
        self._task = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        how = Card("How it works")
        how.lay.addWidget(hint(
            "1. Analyse your files once, then load the summary spreadsheets here (the last run is loaded by itself).\n"
            "2. Pick a file and click through its slices or time points. Label some good and some bad ones. Select "
            "several rows with Shift to label them together. Slices without a label are not used for training.\n"
            "3. Train and save. The model is tested on gels it has not seen.\n"
            "4. In the Outputs step, choose what happens to bad slices: only list them, leave them out, or leave out "
            "every gel that has one. Your own labels always win over the model."))
        lay.addWidget(how)

        card = Card("Slices and time points")
        self.count = QLabel("Nothing loaded")
        self.count.setStyleSheet("font-weight: 700;")
        self.count.setWordWrap(True)
        card.lay.addWidget(self.count)
        card.lay.addWidget(hbox(button("Add spreadsheets…", "primary", slot=self.add_files),
                                button("Add folder…", slot=self.add_folder,
                                       tip="Finds every mmddyy_summary.xlsx in the folder and its subfolders"),
                                button("Clear list", slot=self.clear,
                                       tip="Empties the list; your labels stay remembered")))
        self.file = QComboBox()
        self.file.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.file.setMinimumContentsLength(40)
        self.file.currentIndexChanged.connect(self.fill)
        card.lay.addWidget(hbox(QLabel("File"), self.file, stretch_end=False))
        card.lay.itemAt(card.lay.count() - 1).widget().layout().setStretch(1, 1)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Slice", "Your label", "Check", "Model p", "Sharpness", "Edge/centre"])
        for c, t in ((2, "What the last run decided; hover a cell for the reason"),
                     (3, "Probability of a problem: from the last run, or the cross-validated guess after training"),
                     (4, "Sharpness compared with the median slice of this file"),
                     (5, "Brightness of the outer band divided by the centre; drying changes it")):
            self.table.horizontalHeaderItem(c).setToolTip(t)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumSize(520, 440)
        self.table.currentCellChanged.connect(lambda r, *_: self.show_slice(r))
        split.addWidget(self.table)
        self.view = ImageView()
        split.addWidget(self.view)
        split.setSizes([560, 520])
        card.lay.addWidget(split, 1)
        self.info = hint("")
        card.lay.addWidget(self.info)
        self.find_btn = button("Find the images…", slot=self.find_images,
                               tip="Choose the folder that now holds the image files (subfolders are searched)")
        self.find_btn.setVisible(False)
        card.lay.addWidget(hbox(self.find_btn))
        row = [QLabel("Label selected as")]
        for i, lab in enumerate(SQ.LABELS + (CLEAR,)):
            key = str((i + 1) % (len(SQ.LABELS) + 1))
            row.append(button(f"{lab.capitalize() or 'No label'}  [{key}]", slot=lambda _=False, v=lab: self.set_label(v)))
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(lambda v=lab: self.set_label(v))
        card.lay.addWidget(hbox(*row))
        card.lay.addWidget(hbox(button("Label the rest of this file ok", slot=self.rest_ok,
                                       tip="Only after you looked at every slice: all slices of this file without a "
                                           "label become ok")))
        lay.addWidget(card, 1)

        tr = Card("Train and save")
        self.train_btn = button("Train slice model", "primary", slot=self.train)
        self.save_btn = button("Save slice model and use it for new runs…", slot=self.save)
        self.save_btn.setEnabled(False)
        tr.lay.addWidget(hbox(self.train_btn, self.save_btn))
        self.res = QLabel("Not trained yet.")
        self.res.setWordWrap(True)
        self.res.setTextFormat(Qt.RichText)
        self.res.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tr.lay.addWidget(self.res)
        tr.lay.addWidget(hint("Aim for bad slices from at least 5 gels. Neighbouring slices look almost the same, so "
                              "more gels help more than more slices. Only use model files (.joblib) you made yourself "
                              "or got from someone you trust."))
        lay.addWidget(tr)

    # ------------------------------------------------------------------ loading
    def add_files(self):
        ps, _ = QFileDialog.getOpenFileNames(self, "Result spreadsheets", "", "Summary spreadsheet (*.xlsx)")
        self.load(ps)

    def add_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with results")
        if d:
            ps = [p for p in glob.glob(os.path.join(d, "**", "*_summary.xlsx"), recursive=True)
                  if DATE_SUMMARY.match(os.path.basename(p))]
            if not ps:
                QMessageBox.information(self, "Add folder", "No mmddyy_summary.xlsx found in that folder.")
            self.load(ps)

    def load(self, paths, quiet=False):
        errs, parts = [], [self.q] if len(self.q) else []
        n0 = len(parts)
        for p in paths:
            try:
                parts.append(read_slices(p))
            except Exception as e:
                errs.append(f"{os.path.basename(p)}: {e}")
        if len(parts) > n0:
            q = pd.concat(parts, ignore_index=True, sort=False)
            self.q = q.drop_duplicates(subset=SQ.KEY, keep="last").reset_index(drop=True)
            self._changed()
            self._fill_files()
        if errs and not quiet:
            QMessageBox.warning(self, "Some spreadsheets were not loaded", "\n".join(errs[:10]))

    def clear(self):
        self.q = pd.DataFrame()
        self._changed()
        self._fill_files()

    def _changed(self):
        """Labels or data changed: a model trained before does not match them any more."""
        if self.result is not None:
            self.res.setText("Labels or files changed: train again.")
        self.result, self.cv = None, {}
        self.save_btn.setEnabled(False)

    def _key(self, r):
        return SQ.slice_key(r["file"], r["t_index"], r["z_index"])

    def _file_text(self, f, d):
        n_bad = int(d["slice_status"].eq("bad").sum())
        n_lab = sum(self._key(r) in self.labels for _, r in d.iterrows())
        return f"{f}   ({len(d)} images" + (f", ⚠ {n_bad} bad" if n_bad else "") + (f", ✎ {n_lab} labelled" if n_lab else "") + ")"

    def _fill_files(self):
        cur = self.file.currentData()
        self.file.blockSignals(True)
        self.file.clear()
        if len(self.q):
            for f, d in self.q.groupby("file", sort=True):
                self.file.addItem(self._file_text(f, d), f)
        self.file.setCurrentIndex(max(self.file.findData(cur), 0) if self.file.count() else -1)
        self.file.blockSignals(False)
        self.fill()

    # ------------------------------------------------------------------ table
    def _rows(self):
        f = self.file.currentData()
        if not len(self.q) or f is None:
            return self.q.iloc[:0]
        return self.q[self.q["file"].eq(f)].sort_values(["t_index", "z_index"])

    def fill(self, *_):
        keep = self.table.currentRow() if self.sender() is not self.file else 0
        d = self._rows()
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(d))
        for i, (_, r) in enumerate(d.iterrows()):
            self._fill_row(i, r, d)
        self.table.blockSignals(False)
        self._count()
        if len(d):
            self.table.setCurrentCell(min(max(keep, 0), len(d) - 1), 0)
            self.show_slice(self.table.currentRow())
        else:
            self.view.clear()
            self.info.setText("")

    def _fill_row(self, i, r, d):
        k = self._key(r)
        lab = self.labels.get(k, "")
        name = " ".join(x for x in (f"t {int(r['t_index'])}" if d["t_index"].nunique() > 1 else "",
                                    f"z {int(r['z_index'])}" if d["z_index"].nunique() > 1 else "") if x) or "image"
        if pd.notna(r.get("z_um")) and d["z_index"].nunique() > 1:
            name += f"  ({r['z_um']:.1f} µm)"
        elif pd.notna(r.get("time_s")) and d["t_index"].nunique() > 1:
            name += f"  ({r['time_s']:.0f} s)"
        cv = self.cv.get(k)
        p = cv if cv is not None else r.get("slice_ml_p_problem")
        ptxt = {0: "ok", 1: "bad", -1: "not tested"}[cv] if cv is not None else (f"{p:.2f}" if pd.notna(p) else "")
        num = lambda v: f"{v:.2f}" if pd.notna(v) else ""
        vals = [name, lab, "⚠ bad" if r["slice_status"] == "bad" else "ok", ptxt, num(r["sharpness_vs_stack"]),
                num(r["edge_center_ratio"])]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            it.setToolTip(r["slice_reasons"] if c == 2 and r["slice_reasons"] else v)
            if c == 1 and lab:
                it.setForeground(QBrush(QColor(style.OK if lab == SQ.OK else style.ERROR)))
            if c == 2 and r["slice_status"] == "bad":
                it.setForeground(QBrush(QColor(style.WARN)))
            if c == 3 and cv in (0, 1) and lab and cv != (lab != SQ.OK):
                it.setForeground(QBrush(QColor(style.ERROR)))
                it.setToolTip("The cross-validated model disagrees with your label: look at this slice again.")
            self.table.setItem(i, c, it)

    def _count(self):
        if not len(self.q):
            self.count.setText("Nothing loaded")
            return
        labs = [self.labels.get(self._key(r), "") for _, r in self.q.iterrows()]
        n = {v: labs.count(v) for v in SQ.LABELS}
        self.count.setText(f"{len(labs)} slices or time points in {self.q['file'].nunique()} file(s): "
                           + ", ".join(f"{n[v]} {v}" for v in SQ.LABELS if n[v] or v == SQ.OK)
                           + f", {labs.count('')} without a label")

    # ------------------------------------------------------------------ labels
    def _store(self, rows, label):
        for _, r in rows.iterrows():
            if label:
                self.labels[self._key(r)] = label
            else:
                self.labels.pop(self._key(r), None)
        try:
            save_labels(self.labels)
        except OSError as e:
            QMessageBox.warning(self, "Labels", f"The labels could not be saved:\n{e}")
        self._changed()
        d = self._rows()
        self.table.blockSignals(True)
        for i, (_, r) in enumerate(d.iterrows()):
            self._fill_row(i, r, d)
        self.table.blockSignals(False)
        i = self.file.currentIndex()
        if i >= 0:
            self.file.setItemText(i, self._file_text(self.file.currentData(), d))
        self._count()

    def set_label(self, label):
        sel = sorted({ix.row() for ix in self.table.selectedIndexes()})
        if not sel:
            return
        self._store(self._rows().iloc[sel], label)
        if len(sel) == 1 and sel[0] + 1 < self.table.rowCount():       # one by one: go on to the next slice
            self.table.setCurrentCell(sel[0] + 1, 0)

    def rest_ok(self):
        d = self._rows()
        if len(d):
            self._store(d[[self._key(r) not in self.labels for _, r in d.iterrows()]], SQ.OK)

    # ------------------------------------------------------------------ image
    def _path(self, r):
        p = r["path"]
        if os.path.isfile(p):
            return p
        base = re.split(r"[\\/]", p)[-1]                # the path may come from another computer
        for d in self.folders:
            hit = glob.glob(os.path.join(glob.escape(d), "**", glob.escape(base)), recursive=True) if base else []
            if hit:
                return hit[0]
        return None

    def show_slice(self, i):
        d = self._rows()
        if not 0 <= i < len(d):
            return
        r = d.iloc[i]
        path = self._path(r)
        self.find_btn.setVisible(path is None)
        if path is None:
            self.view.clear()
            self.info.setText("The image file was not found, so only the numbers are shown. If it was moved, click "
                              "‘Find the images…’.")
            return
        if self.stack[0] == path:
            self._draw(r)
        elif self._task is None or not self._task.isRunning():
            self.info.setText(f"Loading {os.path.basename(path)} …")
            self._task = Task(self._load_stack, path, self.params_page.namespace())
            self._task.ok.connect(self._loaded)
            self._task.failed.connect(lambda m: self.info.setText(f"The image could not be opened: {m}"))
            self._task.start()

    @staticmethod
    def _load_stack(path, P):
        s = core.load_stack(path, P.pixel_size, P.z_step, P.stack_axis, P.t_interval)[0]
        lo, hi = np.percentile(s[..., ::4, ::4], (0.5, 99.7))
        return path, s, float(lo), float(hi)

    def _loaded(self, r):
        self.stack = r
        self.show_slice(self.table.currentRow())        # the selection may have moved on meanwhile

    def _draw(self, r):
        _, s, lo, hi = self.stack
        t, z = int(r["t_index"]), int(r["z_index"])
        if t >= s.shape[0] or z >= s.shape[1]:
            self.view.clear()
            self.info.setText("This image file does not have this slice: it is not the file that was analysed.")
            return
        # the same brightness scale for the whole stack, so that a dim slice looks dim
        self.view.set_image(np.clip((s[t, z].astype(np.float32) - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8))
        why = r["slice_reasons"]
        self.info.setText((f"⚠ {why}. " if why else "") + "Same brightness scale for all slices of the file. Wheel = zoom, "
                          "drag = move. ↑ ↓ = other slice.")

    def find_images(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with the image files")
        if d:
            self.folders.insert(0, d)
            self.show_slice(self.table.currentRow())

    # ------------------------------------------------------------------ training
    def train(self):
        if not len(self.q):
            QMessageBox.information(self, "Train", "Load some result spreadsheets first.")
            return
        labs = np.array([self.labels.get(self._key(r), "") for _, r in self.q.iterrows()])
        use = labs != ""
        d = self.q[use]
        try:
            m = SQ.train(d, (labs[use] != SQ.OK).astype(int), d["sample"])
        except ImportError:
            QMessageBox.warning(self, "Train", "scikit-learn is not installed (pip install scikit-learn).")
            return
        except Exception as e:
            QMessageBox.warning(self, "Train", str(e))
            return
        self.result = m
        self.cv = dict(zip([self._key(r) for _, r in d.iterrows()], m["cv_pred"]))
        names = dict(SQ.FEATURES)
        text = (f"Trained on <b>{m['n_ok']} ok</b> slices from {m['n_gels_ok']} gel(s) and <b>{m['n_problem']} bad</b> "
                f"slices from {m['n_gels_problem']} gel(s).<br>")
        if m["cv_confusion"]:
            (tn, fp), (fn, tp) = m["cv_confusion"]
            acc = m["cv_balanced_accuracy"]
            verdict = "good" if acc >= 0.85 else "fair — label more gels" if acc >= 0.7 else "weak — label more gels"
            text += (f"Tested on gels the model had not seen, balanced accuracy: <b>{acc:.0%}</b> ({verdict}).<br>"
                     f"Bad slices found: {tp} of {tp + fn}; ok slices wrongly flagged: {fp} of {tn + fp}.<br>")
            if m["n_gels_problem"] < 5:
                text += "<b>Few gels with bad slices:</b> treat this as a first try.<br>"
        else:
            text += ("<b>Not tested:</b> ok and bad slices must each come from at least 2 gels. Check its decisions "
                     "yourself before you leave anything out.<br>")
        text += ("Most useful numbers:<ul>" + "".join(f"<li>{k} — {names[k]} ({v:.0%})</li>"
                                                      for k, v in m["importances"][:5]) + "</ul>")
        self.res.setText(text)
        self.save_btn.setEnabled(True)
        self.fill()

    def save(self):
        if not self.result:
            return
        start = QSettings().value("models/last_slice_path", "") or os.path.join(_data_dir(), "models", "slice_model.joblib")
        os.makedirs(os.path.dirname(start), exist_ok=True)
        p, _ = QFileDialog.getSaveFileName(self, "Save slice model", start, "Slice model (*.joblib)")
        if not p:
            return
        if not p.endswith(".joblib"):
            p += ".joblib"
        try:
            SQ.save_model(p, self.result)
        except Exception as e:
            QMessageBox.warning(self, "Save model", f"Could not save the model:\n{e}")
            return
        QSettings().setValue("models/last_slice_path", p)
        self.model_saved.emit(p)
        QMessageBox.information(self, "Slice model saved", f"Saved to\n{p}\n\nNew runs will apply it. Choose what "
                                "happens to bad slices in Outputs → Bad slices and time points.")
