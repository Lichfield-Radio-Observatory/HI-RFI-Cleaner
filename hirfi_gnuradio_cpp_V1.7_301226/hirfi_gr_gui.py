"""hirfi_gr_gui.py V1.7_301226 - HI RFI Clean, GNU Radio edition (C++ and Python engines).

Select ezCol hydrogen-line files, remove RFI with the hi_rfi_clean neural network (directly, or through a GNU Radio
flowgraph built from the hirfi_gr blocks), look at the result, and save each cleaned file under a name you choose.
The cleaning runs in the C++ engine (hi_rfi_clean.dll / libhi_rfi_clean.so) when it loads, otherwise in the Python
engine; the "Cleaning engine" box chooses, and the line under it shows which one is in use.

Run with GNU Radio's Python (radioconda):   python hirfi_gr_gui.py
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.simplefilter("ignore", RuntimeWarning)

from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: E402
from PyQt5.QtCore import Qt  # noqa: E402

import hirfi_gr  # noqa: E402
from hirfi_gr import core as H  # noqa: E402
from hirfi_gr import engine as E  # noqa: E402
from hirfi_gr import models as M  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

HAVE_GR = hirfi_gr.HAVE_GR

APP_VERSION = hirfi_gr.__version__
TITLE = f"HI RFI Clean - GNU Radio edition {APP_VERSION} (experimental)"
COLS = ["File", "Status", "Engine", "Ant flagged %", "Ref flagged %", "Bad spectra", "HI flags released", "Saved as"]


# ----------------------------------------------------------------------------------------------- processing
def process_with_gnuradio(path, outdir, opts):
    """Clean one ezCol file with a GNU Radio flowgraph: ezcol_source -> rfi_clean -> ezcol_sink, per stream."""
    from gnuradio import gr as _gr
    d = H.read_ezcol(path)
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(outdir, name + "_cleaned.txt")
    tb = _gr.top_block()
    cleaners, sinks, keep = {}, {}, []      # keep: Python blocks must stay referenced while the flowgraph runs
    for key in ("ant", "ref"):
        if len(d[key]) == 0:
            continue
        src = hirfi_gr.ezcol_source(path, key, d["nchan"])
        if opts["cpp_engine"] == "native":
            cl = E.native_block(d["nchan"], key == "ant", -1 if opts["threshold"] is None else opts["threshold"],
                                max(4096, len(d[key]) + 1), 32, 21, opts["bad_fraction"],
                                opts["protect"] if key == "ant" else "off", 7.0, az_offset=opts["az_offset"],
                                model=opts["model"])
        else:
            cl = hirfi_gr.rfi_clean(d["nchan"], key == "ant", opts["threshold"], max(4096, len(d[key]) + 1), 32, 21,
                                opts["bad_fraction"], opts["protect"] if key == "ant" else "off", 7.0,
                                    az_offset=opts["az_offset"], model_file=opts["model"] or "",
                                    engine=opts["cpp_engine"])
        sk = hirfi_gr.ezcol_sink(out, path, key, d["nchan"], opts["drop_bad"], opts["bad_fraction"])
        tb.connect(src, cl)
        tb.connect((cl, 0), (sk, 0))
        tb.connect((cl, 1), (sk, 1))
        cleaners[key], sinks[key] = cl, sk
        keep += [src, cl, sk]
    tb.run()
    del keep
    native = opts["cpp_engine"] == "native"
    info, masks = {"engine": "native" if native else "+".join(sorted({c.engine_in_use() for c in cleaners.values()}))}, {}
    if "ant" in cleaners and opts["protect"] not in ("", "off", "none"):
        info["hi_flags_released"] = int(cleaners["ant"].hi_released() if native else cleaners["ant"].hi_released)
    for key, sk in sinks.items():
        m = np.array(sk.masks, bool)
        bad = m.mean(1) > opts["bad_fraction"] if len(m) else np.zeros(0, bool)
        masks[key + "_mask"], masks[key + "_bad"] = m, bad
        info[f"{key}_flagged_pixel_pct"] = round(100 * m[~bad].mean(), 4) if (~bad).any() else 100.0
        info[f"{key}_bad_spectra"] = int(bad.sum())
    np.savez_compressed(os.path.join(outdir, name + "_rfimask.npz"), **masks)
    return info


class Worker(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, str, dict)        # row, status, info
    finished = QtCore.pyqtSignal()

    def __init__(self, jobs, opts):
        super().__init__()
        self.jobs, self.opts, self.cancel = jobs, opts, False

    def run(self):
        for row, path, outdir in self.jobs:
            if self.cancel:
                self.progress.emit(row, "cancelled", {})
                continue
            self.progress.emit(row, "processing...", {})
            t0 = time.time()
            try:
                os.makedirs(outdir, exist_ok=True)
                M.activate(self.opts["model"])
                if self.opts["engine"] == "gnuradio":
                    info = process_with_gnuradio(path, outdir, self.opts)
                else:
                    info = E.process_file(path, outdir, self.opts["threshold"], 21, self.opts["drop_bad"],
                                          self.opts["bad_fraction"], self.opts["plots"],
                                          protect=self.opts["protect"], az_offset=self.opts["az_offset"],
                                          engine=self.opts["cpp_engine"], model_key=self.opts["model"])
                info["seconds"] = round(time.time() - t0, 1)
                self.progress.emit(row, "done", info)
            except Exception as ex:
                traceback.print_exc()
                self.progress.emit(row, "error: " + str(ex)[:200], {})
        self.finished.emit()


# ----------------------------------------------------------------------------------------------- main window
class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(1400, 860)
        self.tmp = tempfile.mkdtemp(prefix="hirfi_gr_")
        self.files = []          # dicts: path, outdir, status, info, saved
        self.thread = self.worker = None
        self.settings = QtCore.QSettings("hi_rfi_clean", "hirfi_gr_gui")
        self._build()

    # -- layout
    def _build(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        split = QtWidgets.QSplitter(Qt.Horizontal)
        lay = QtWidgets.QHBoxLayout(central)
        lay.addWidget(split)

        left = QtWidgets.QWidget()
        L = QtWidgets.QVBoxLayout(left)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("Add files...", self.add_files), ("Add folder...", self.add_folder),
                         ("Remove", self.remove_selected), ("Clear", self.clear)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        L.addLayout(row)

        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.show_preview)
        L.addWidget(self.table, 3)

        box = QtWidgets.QGroupBox("Options")
        F = QtWidgets.QFormLayout(box)
        self.cpp_engine = QtWidgets.QComboBox()
        sp = {k: t for k, _, t in E.SPEEDS}
        self.cpp_engine.addItem("Auto (C++ if available, else Python)", "auto")
        self.cpp_engine.addItem(f"C++ (hi_rfi_clean library) - {sp['cpp']:.1f} s, fastest", "cpp")
        self.cpp_engine.addItem(f"Python (NumPy) - {sp['python']:.1f} s", "python")
        self.cpp_engine.addItem(f"Native C++ GNU Radio block (gr-hirfi) - {sp['native']:.1f} s, extra dependencies",
                                "native")
        if not E.available():
            self.cpp_engine.model().item(1).setEnabled(False)
        if not (HAVE_GR and E.native_built()):
            self.cpp_engine.model().item(3).setEnabled(False)
        start = self.settings.value("cpp_engine", "auto")
        if start == "native":                           # the native block is never loaded at start-up; choose it again
            start = "auto"
        self.cpp_engine.setCurrentIndex(max(0, self.cpp_engine.findData(start)))
        self._engine_index = self.cpp_engine.currentIndex()
        self.cpp_engine.setToolTip("Which implementation of the neural network cleans the data. All give identical "
                                   "flags. Times: whole 7 June 2024 file, both streams.\n" + E.SPEED_NOTE + "\n"
                                   + E.status())
        self.cpp_engine.currentIndexChanged.connect(self._show_engine)
        F.addRow("Cleaning engine", self.cpp_engine)
        self.engine_label = QtWidgets.QLabel()
        self.engine_label.setWordWrap(True)
        self.engine_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        F.addRow("Engine in use", self.engine_label)
        self.engine = QtWidgets.QComboBox()
        self.engine.addItem("Direct (hirfi_gr engine)", "direct")
        if HAVE_GR:
            self.engine.addItem("GNU Radio flowgraph (hirfi_gr blocks)", "gnuradio")
        F.addRow("Run as", self.engine)
        mrow = QtWidgets.QHBoxLayout()
        self.model = QtWidgets.QComboBox()
        reg = {m["name"]: m for m in M.registry().get("models", [])}
        dflt = M.default_name()
        if dflt:
            self.model.addItem(f"Default - {reg.get(dflt, {}).get('label', dflt)}", "")
        for n, m in reg.items():
            self.model.addItem(m.get("label", n), n)
        if not dflt:
            self.model.addItem("Built-in weights", "")
        mb = QtWidgets.QPushButton("Load file...")
        mb.clicked.connect(self.pick_model)
        mrow.addWidget(self.model, 1)
        mrow.addWidget(mb)
        F.addRow("Model", mrow)
        self.model_label = QtWidgets.QLabel()
        self.model_label.setWordWrap(True)
        F.addRow("Trained on", self.model_label)
        self.model.currentIndexChanged.connect(self._show_model)
        self._show_model()
        self.threshold = QtWidgets.QDoubleSpinBox()
        self.threshold.setRange(0.0, 0.99)
        self.threshold.setSingleStep(0.05)
        self.threshold.setDecimals(2)
        self.threshold.setSpecialValueText("calibrated (%.2f)" % H.DEFAULT_THRESHOLD if H._P is not None else "calibrated")
        self.threshold.setToolTip("Network probability needed to flag a pixel. Lower = more aggressive.")
        F.addRow("Threshold", self.threshold)
        self.protect = QtWidgets.QComboBox()
        self.protect.setEditable(True)
        self.protect.addItems(["auto", "off", "channels:120:140", "freq:1420.2:1420.6", "velocity:-150:100"])
        self.protect.setToolTip("Hydrogen protection for the antenna stream. auto = from the ezCol header's site, "
                                "pointing and frequencies (sky position); or channels:a:b, freq:f1:f2, velocity:v1:v2, off")
        F.addRow("Hydrogen protection", self.protect)
        self.az_offset = QtWidgets.QDoubleSpinBox()
        self.az_offset.setRange(-360, 360)
        self.az_offset.setSuffix(" deg")
        F.addRow("Azimuth correction", self.az_offset)
        self.bad_fraction = QtWidgets.QDoubleSpinBox()
        self.bad_fraction.setRange(0.01, 1.0)
        self.bad_fraction.setSingleStep(0.01)
        self.bad_fraction.setValue(0.08)
        F.addRow("Bad-spectrum fraction", self.bad_fraction)
        self.drop_bad = QtWidgets.QCheckBox("Remove bad spectra from the cleaned file")
        F.addRow("", self.drop_bad)
        self.plots = QtWidgets.QCheckBox("Make diagnostic plot (.png)")
        self.plots.setChecked(True)
        F.addRow("", self.plots)
        L.addWidget(box)

        prow = QtWidgets.QHBoxLayout()
        self.b_sel = QtWidgets.QPushButton("Process selected")
        self.b_all = QtWidgets.QPushButton("Process all")
        self.b_cancel = QtWidgets.QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        self.b_sel.clicked.connect(lambda: self.process(selected_only=True))
        self.b_all.clicked.connect(lambda: self.process(selected_only=False))
        self.b_cancel.clicked.connect(self.cancel)
        for b in (self.b_sel, self.b_all, self.b_cancel):
            prow.addWidget(b)
        L.addLayout(prow)
        self.bar = QtWidgets.QProgressBar()
        L.addWidget(self.bar)

        srow = QtWidgets.QHBoxLayout()
        self.b_save = QtWidgets.QPushButton("Save selected as...")
        self.b_save_all = QtWidgets.QPushButton("Save all to folder...")
        self.b_save.clicked.connect(self.save_selected)
        self.b_save_all.clicked.connect(self.save_all)
        srow.addWidget(self.b_save)
        srow.addWidget(self.b_save_all)
        L.addLayout(srow)
        self.extras = QtWidgets.QCheckBox("Also save flags (.npz) and plot (.png) with the same name")
        L.addWidget(self.extras)
        grc = QtWidgets.QPushButton("Open example flowgraph in GNU Radio Companion")
        grc.clicked.connect(self.open_grc)
        L.addWidget(grc)
        split.addWidget(left)

        right = QtWidgets.QWidget()
        R = QtWidgets.QVBoxLayout(right)
        self.fig = Figure(figsize=(8, 7), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        R.addWidget(NavigationToolbar2QT(self.canvas, self))
        R.addWidget(self.canvas)
        self.note = QtWidgets.QLabel("Add ezCol files, process them, then select a file to see it before and after "
                                     "(colours: residual z, -8 to +8 sigma).\nStatus: Experimental - the network learned "
                                     "from limited data; its flags and repairs are approximations that can be wrong. "
                                     "Check results against the raw data (DISCLAIMER.txt).")
        self.note.setWordWrap(True)
        R.addWidget(self.note)
        split.addWidget(right)
        split.setSizes([620, 780])
        self._show_engine()

    def _show_engine(self, *_):
        """Show which engine will clean the data (the 'Engine in use' line and the status bar). Choosing the native
        block first shows the warning about its extra dependencies and speed; Cancel goes back."""
        req = self.cpp_engine.currentData()
        if req == "native" and self.cpp_engine.currentIndex() != getattr(self, "_engine_index", -1):
            import flowgraph_chooser
            if not flowgraph_chooser.confirm_native(self):
                self.cpp_engine.blockSignals(True)
                self.cpp_engine.setCurrentIndex(self._engine_index)
                self.cpp_engine.blockSignals(False)
                req = self.cpp_engine.currentData()
        self._engine_index = self.cpp_engine.currentIndex()
        self.settings.setValue("cpp_engine", req)
        native_ok = req == "native" and HAVE_GR and E.native_module() is not None   # loads it only when chosen
        if req == "native" and not native_ok:
            req = "auto"
        if hasattr(self, "engine"):                     # the native block runs only inside a flowgraph
            if req == "native":
                self.engine.setCurrentIndex(max(0, self.engine.findData("gnuradio")))
            self.engine.setEnabled(req != "native")
        used = "native" if req == "native" else (E.resolve(req) if req != "cpp" or E.available() else "python")
        if used == "native":
            text = f"Native C++ GNU Radio block - {os.path.basename(os.path.dirname(E.native_module().__file__))}"
            colour, tip = "#1a7f37", E.native_module().__file__
        elif used == "cpp":
            text = f"C++ {E.cpp_version()} - {os.path.basename(E.library_path())}"
            colour, tip = "#1a7f37", E.library_path()
        else:
            why = "selected" if req == "python" else "C++ library not loaded (hover for why)"
            text = f"Python (NumPy) - {why}"
            colour, tip = ("#555555" if req == "python" else "#b35900"), E.status()
        self.engine_label.setText(f"<b style='color:{colour}'>{text}</b>")
        self.engine_label.setToolTip(tip)
        self.statusBar().showMessage(f"{TITLE}  |  engine: {text}  |  network threshold {H.DEFAULT_THRESHOLD:.3f}"
                                     + ("" if HAVE_GR else "  |  GNU Radio not found: direct processing only"))

    # -- file list
    def _add(self, paths):
        have = {f["path"] for f in self.files}
        for p in paths:
            p = os.path.abspath(p)
            if p in have or not os.path.isfile(p):
                continue
            outdir = os.path.join(self.tmp, "%03d" % len(self.files))
            self.files.append(dict(path=p, outdir=outdir, status="not processed", info={}, saved=""))
            r = self.table.rowCount()
            self.table.insertRow(r)
            self._refresh(r)

    def add_files(self):
        start = self.settings.value("in_dir", "")
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Select ezCol files", start,
                                                          "ezCol text files (*.txt);;All files (*)")
        if paths:
            self.settings.setValue("in_dir", os.path.dirname(paths[0]))
            self._add(paths)

    def add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of ezCol files", self.settings.value("in_dir", ""))
        if d:
            self.settings.setValue("in_dir", d)
            self._add(sorted(glob.glob(os.path.join(d, "*.txt"))))

    def _rows(self, selected_only=True):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return rows if selected_only else list(range(len(self.files)))

    def remove_selected(self):
        for r in reversed(self._rows()):
            self.table.removeRow(r)
            del self.files[r]

    def clear(self):
        self.table.setRowCount(0)
        self.files = []

    def _refresh(self, r):
        f = self.files[r]
        i = f["info"]
        eng = {"cpp": "C++", "python": "Python", "native": "Native C++"}
        vals = [os.path.basename(f["path"]), f["status"],
                "+".join(eng.get(x, x) for x in i["engine"].split("+")) if i.get("engine") else "",
                i.get("ant_flagged_pixel_pct", ""), i.get("ref_flagged_pixel_pct", ""),
                (i.get("ant_bad_spectra", 0) + i.get("ref_bad_spectra", 0)) if i else "",
                i.get("hi_flags_released", ""), f["saved"]]
        for c, v in enumerate(vals):
            item = QtWidgets.QTableWidgetItem(str(v))
            if c == 1 and str(v).startswith("error"):
                item.setForeground(QtGui.QBrush(QtGui.QColor("red")))
            self.table.setItem(r, c, item)

    # -- options
    def pick_model(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Model file", "", "Models (*.hirfi *.npz)")
        if p:
            self.model.addItem(os.path.basename(p), p)
            self.model.setCurrentIndex(self.model.count() - 1)

    def _show_model(self, *_):
        spec = self.model.currentData() or ""
        try:
            key, m = M.resolve(spec)
            text = (m.get("trained_on", "?") if m else ("your model file " + key if key else "built-in weights"))
            self.model.setToolTip(M.describe(spec))
        except Exception as ex:
            text = "error: " + str(ex)
        self.model_label.setText(f"<small>{text}</small>")

    def _opts(self):
        thr = self.threshold.value()
        return dict(engine=self.engine.currentData(), cpp_engine=self.cpp_engine.currentData(),
                    model=self.model.currentData() or "",
                    threshold=None if thr <= 0 else thr, protect=self.protect.currentText().strip() or "auto",
                    az_offset=self.az_offset.value(), bad_fraction=self.bad_fraction.value(),
                    drop_bad=self.drop_bad.isChecked(), plots=self.plots.isChecked())

    # -- processing
    def process(self, selected_only=True):
        rows = self._rows(selected_only)
        if not rows:
            QtWidgets.QMessageBox.information(self, TITLE, "Select one or more files first (or use Process all).")
            return
        jobs = []
        for r in rows:
            f = self.files[r]
            shutil.rmtree(f["outdir"], ignore_errors=True)
            f["info"], f["saved"] = {}, ""
            jobs.append((r, f["path"], f["outdir"]))
        self.bar.setRange(0, len(jobs))
        self.bar.setValue(0)
        self._done = 0
        self.worker = Worker(jobs, self._opts())
        self.thread = QtCore.QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.finished.connect(self.thread.quit)
        for b in (self.b_sel, self.b_all):
            b.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.thread.start()

    def on_progress(self, row, status, info):
        if row >= len(self.files):
            return
        f = self.files[row]
        f["status"], f["info"] = status, (info or f["info"])
        if status != "processing...":
            self._done += 1
            self.bar.setValue(self._done)
        self._refresh(row)
        if status == "done" and row in self._rows():
            self.show_preview()

    def on_finished(self):
        for b in (self.b_sel, self.b_all):
            b.setEnabled(True)
        self.b_cancel.setEnabled(False)
        self.statusBar().showMessage(f"Finished: {self._done} file(s). Select a file to inspect it, then save.", 10000)

    def cancel(self):
        if self.worker:
            self.worker.cancel = True

    # -- preview
    def show_preview(self):
        rows = self._rows()
        if not rows:
            return
        f = self.files[rows[0]]
        self.fig.clear()
        name = os.path.splitext(os.path.basename(f["path"]))[0]
        cleaned = os.path.join(f["outdir"], name + "_cleaned.txt")
        if f["status"] != "done" or not os.path.exists(cleaned):
            self.note.setText(f"{os.path.basename(f['path'])}: {f['status']}")
            self.canvas.draw_idle()
            return
        try:
            a, b = H.read_ezcol(f["path"]), H.read_ezcol(cleaned)
            mk = os.path.join(f["outdir"], name + "_rfimask.npz")
            masks = dict(np.load(mk)) if os.path.exists(mk) else {}
            keys = [k for k in ("ant", "ref") if len(a[k])]
            axes = self.fig.subplots(len(keys), 3, squeeze=False)
            for i, k in enumerate(keys):
                Pa = a[k] ** 2
                Pb = b[k][:len(Pa)] ** 2 if len(b[k]) == len(Pa) else None
                za = H.zscore(Pa)[0]
                axes[i][0].imshow(za.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-8, vmax=8)
                axes[i][0].set_title(f"{k.upper()} before", fontsize=9)
                m = masks.get(k + "_mask")
                if m is not None and len(m):
                    from scipy.ndimage import maximum_filter
                    show = maximum_filter(np.asarray(m, float), size=(max(1, len(m) // 300), 1))   # keep thin flags visible
                    axes[i][1].imshow(show.T, aspect="auto", origin="lower", cmap="gray_r", vmin=0, vmax=1,
                                      interpolation="nearest")
                axes[i][1].set_title(f"{k.upper()} flags ({100 * np.mean(m) if m is not None and len(m) else 0:.2f}% incl. bad)",
                                     fontsize=9)
                if Pb is not None:
                    zb = H.zscore(Pb)[0]
                    axes[i][2].imshow(zb.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-8, vmax=8)
                axes[i][2].set_title(f"{k.upper()} after", fontsize=9)
                for ax in axes[i]:
                    ax.set_xlabel("spectrum #")
                    ax.set_ylabel("channel")
            i = f["info"]
            self.note.setText(
                f"{os.path.basename(f['path'])}: antenna {i.get('ant_flagged_pixel_pct', '?')}% and reference "
                f"{i.get('ref_flagged_pixel_pct', '?')}% of pixels flagged; "
                f"{i.get('ant_bad_spectra', 0) + i.get('ref_bad_spectra', 0)} bad spectra"
                + (f"; hydrogen protection: {i['hi_protect']} ({i.get('hi_flags_released', 0)} flags released)"
                   if "hi_protect" in i else "")
                + (f"; {i['seconds']} s" if "seconds" in i else ""))
        except Exception as ex:
            self.note.setText("Preview failed: " + str(ex))
        self.canvas.draw_idle()

    # -- saving
    def _outputs(self, f):
        name = os.path.splitext(os.path.basename(f["path"]))[0]
        return {suf: os.path.join(f["outdir"], name + suf) for suf in ("_cleaned.txt", "_rfimask.npz", "_rfi.png")}

    def _save_one(self, f, target):
        out = self._outputs(f)
        shutil.copyfile(out["_cleaned.txt"], target)
        if self.extras.isChecked():
            base = os.path.splitext(target)[0]
            for suf, ext in (("_rfimask.npz", "_rfimask.npz"), ("_rfi.png", "_rfi.png")):
                if os.path.exists(out[suf]):
                    shutil.copyfile(out[suf], base + ext)
        f["saved"] = target

    def save_selected(self):
        rows = [r for r in self._rows() if self.files[r]["status"] == "done"]
        if not rows:
            QtWidgets.QMessageBox.information(self, TITLE, "Select a processed file first.")
            return
        for r in rows:
            f = self.files[r]
            stem = os.path.splitext(os.path.basename(f["path"]))[0]
            start = os.path.join(self.settings.value("out_dir", os.path.dirname(f["path"])), stem + "_cleaned.txt")
            target, _ = QtWidgets.QFileDialog.getSaveFileName(self, f"Save cleaned {os.path.basename(f['path'])} as",
                                                              start, "ezCol text files (*.txt);;All files (*)")
            if not target:
                continue
            if os.path.abspath(target) == os.path.abspath(f["path"]):
                QtWidgets.QMessageBox.warning(self, TITLE, "That is the original file - choose a different name.")
                continue
            self.settings.setValue("out_dir", os.path.dirname(target))
            self._save_one(f, target)
            self._refresh(r)

    def save_all(self):
        done = [r for r in range(len(self.files)) if self.files[r]["status"] == "done"]
        if not done:
            QtWidgets.QMessageBox.information(self, TITLE, "Nothing processed yet.")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save cleaned files to folder",
                                                       self.settings.value("out_dir", ""))
        if not d:
            return
        pattern, ok = QtWidgets.QInputDialog.getText(
            self, "File names", "Name pattern ({name} = original name without .txt):",
            text=self.settings.value("pattern", "{name}_cleaned"))
        if not ok or "{name}" not in pattern:
            if ok:
                QtWidgets.QMessageBox.warning(self, TITLE, "The pattern must contain {name}.")
            return
        self.settings.setValue("out_dir", d)
        self.settings.setValue("pattern", pattern)
        targets = {r: os.path.join(d, pattern.replace("{name}", os.path.splitext(os.path.basename(self.files[r]["path"]))[0]) + ".txt")
                   for r in done}
        clash = [t for r, t in targets.items() if os.path.abspath(t) == os.path.abspath(self.files[r]["path"])]
        if clash:
            QtWidgets.QMessageBox.warning(self, TITLE, "These names would overwrite the original files:\n" + "\n".join(clash))
            return
        exist = [t for t in targets.values() if os.path.exists(t)]
        if exist and QtWidgets.QMessageBox.question(
                self, TITLE, f"{len(exist)} file(s) already exist in that folder. Overwrite them?") != QtWidgets.QMessageBox.Yes:
            return
        for r, t in targets.items():
            self._save_one(self.files[r], t)
            self._refresh(r)
        self.statusBar().showMessage(f"Saved {len(targets)} file(s) to {d}", 10000)

    # -- GNU Radio Companion
    def open_grc(self):
        """Ask for the engine first (flowgraph_chooser): the native block's flowgraphs open only if it is chosen,
        after a warning about its extra dependencies and the measured speeds."""
        import flowgraph_chooser
        try:
            flowgraph_chooser.choose_and_open(self)
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, TITLE, str(ex))

    def closeEvent(self, ev):
        if self.worker:
            self.worker.cancel = True
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(5000)
        shutil.rmtree(self.tmp, ignore_errors=True)
        ev.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(TITLE)
    H.load_weights()
    w = Main()
    w.show()
    if len(sys.argv) > 1:
        w._add([p for a in sys.argv[1:] for p in (sorted(glob.glob(os.path.join(a, "*.txt"))) if os.path.isdir(a) else [a])])
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
