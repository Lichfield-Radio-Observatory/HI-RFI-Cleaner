"""HI RFI Cleaner - desktop program for the neural-network RFI remover.

Tabs:
  Clean          pick ezCol files or folders, clean them with the current model
  Review & teach look at one file: before / network probability / after. Drag boxes to tell the network
                 "you missed interference here" or "this is not interference" - these marks are its experience
  Train          continue training the current model (on new data and/or your marks) or train a new one
  Model          what the current model has learnt: history, data seen, marks; rename, export

Everything the network knows is kept in one .hirfi model file (see hirfi_model.py): open it, save it,
copy it to another computer.

Start:  python hi_rfi_gui.py   (or double-click "HI RFI Cleaner.bat")
Needs numpy, scipy, matplotlib (tkinter comes with Python). Training also needs PyTorch.
"""
import datetime
import glob
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
import warnings
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.widgets import RectangleSelector  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hi_rfi_clean as H  # noqa: E402
from hirfi_model import ModelPackage  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
APP = "HI RFI Cleaner"
MODELS = os.path.join(HERE, "models")
DEFAULT_MODEL = os.path.join(MODELS, "LRO-H1_default.hirfi")
SETTINGS = os.path.join(os.path.expanduser("~"), ".hi_rfi_cleaner.json")
HAVE_TORCH = importlib.util.find_spec("torch") is not None


def load_settings():
    try:
        return json.load(open(SETTINGS))
    except Exception:
        return {}


def save_settings(s):
    try:
        json.dump(s, open(SETTINGS, "w"), indent=1)
    except Exception:
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP)
        self.geometry("1280x820")
        self.minsize(1000, 650)
        self.settings = load_settings()
        self.q = queue.Queue()            # messages from worker threads -> GUI thread
        self.model = None
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Big.TButton", padding=(14, 6))
        style.configure("Head.TLabel", font=("Segoe UI", 11, "bold"))
        self._build_menu()
        self._build_header()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.clean_tab = CleanTab(self.nb, self); self.nb.add(self.clean_tab, text="  Clean files  ")
        self.review_tab = ReviewTab(self.nb, self); self.nb.add(self.review_tab, text="  Review & teach  ")
        self.train_tab = TrainTab(self.nb, self); self.nb.add(self.train_tab, text="  Train  ")
        self.model_tab = ModelTab(self.nb, self); self.nb.add(self.model_tab, text="  Model  ")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        start = self.settings.get("model")
        for p in (start, DEFAULT_MODEL):
            if p and os.path.exists(p):
                try:
                    self.set_model(ModelPackage.load(p)); break
                except Exception as e:
                    messagebox.showwarning(APP, f"Could not open model {p}:\n{e}")
        if self.model is None:
            try:
                self.set_model(ModelPackage.load(H.WEIGHTS))
            except Exception as e:
                messagebox.showerror(APP, f"No network weights found.\n{e}")
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build_menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Open model...", command=self.open_model, accelerator="Ctrl+O")
        f.add_command(label="Save model", command=self.save_model, accelerator="Ctrl+S")
        f.add_command(label="Save model as...", command=self.save_model_as)
        f.add_separator()
        f.add_command(label="Export weights for C++ (.bin)...", command=lambda: self.export("bin"))
        f.add_command(label="Export weights for Python (.npz)...", command=lambda: self.export("npz"))
        f.add_separator()
        f.add_command(label="Exit", command=self.on_close)
        m.add_cascade(label="File", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="How to use", command=self.show_help)
        h.add_command(label="About", command=lambda: messagebox.showinfo(
            APP, f"{APP}\nNeural-network RFI removal for hydrogen-line drift scans\nhi_rfi_clean {H.__version__}\nHI RFI Cleaner V1.5_301226\n\n"
            "Status: Experimental. The network learned from limited data (one small telescope), so its flags and "
            "repairs are approximations that can be wrong. Check results against the raw data. See DISCLAIMER.txt."))
        m.add_cascade(label="Help", menu=h)
        self.config(menu=m)
        self.bind_all("<Control-o>", lambda e: self.open_model())
        self.bind_all("<Control-s>", lambda e: self.save_model())

    def _build_header(self):
        fr = ttk.Frame(self, padding=(10, 8))
        fr.pack(fill="x")
        ttk.Label(fr, text="Model:", style="Head.TLabel").pack(side="left")
        self.model_lbl = ttk.Label(fr, text="-", font=("Segoe UI", 11))
        self.model_lbl.pack(side="left", padx=8)
        ttk.Button(fr, text="Save as...", command=self.save_model_as).pack(side="right", padx=3)
        ttk.Button(fr, text="Save", command=self.save_model).pack(side="right", padx=3)
        ttk.Button(fr, text="Open model...", command=self.open_model).pack(side="right", padx=3)

    # ------------------------------------------------------------------ model handling
    def set_model(self, m):
        self.model = m
        m.activate()
        if m.path and m.path.lower().endswith(".hirfi"):
            self.settings["model"] = os.path.abspath(m.path); save_settings(self.settings)
        self.refresh_model()

    def refresh_model(self):
        m = self.model
        if m is None:
            return
        name = m.manifest.get("name", "model")
        star = " *" if m.dirty else ""
        self.model_lbl.config(text=f"{name}{star}    threshold {m.threshold:.3f} · "
                                   f"{m.manifest.get('total_training_steps', 0):,} training steps · "
                                   f"{len(m.marks)} marks · {os.path.basename(m.path) if m.path else 'not saved'}")
        self.title(f"{APP} - {name}{star}")
        for t in (getattr(self, "clean_tab", None), getattr(self, "review_tab", None),
                  getattr(self, "train_tab", None), getattr(self, "model_tab", None)):
            if t is not None:
                t.model_changed()

    def confirm_discard(self):
        if self.model is not None and self.model.dirty:
            r = messagebox.askyesnocancel(APP, "The current model has unsaved changes (marks or training).\nSave it first?")
            if r is None:
                return False
            if r:
                return self.save_model()
        return True

    def open_model(self):
        if not self.confirm_discard():
            return
        p = filedialog.askopenfilename(title="Open model", initialdir=MODELS,
                                       filetypes=[("HI RFI model", "*.hirfi"), ("Weights only", "*.npz"), ("All files", "*.*")])
        if p:
            try:
                self.set_model(ModelPackage.load(p))
            except Exception as e:
                messagebox.showerror(APP, f"Could not open the model:\n{e}")

    def save_model(self):
        if self.model is None:
            return False
        if not self.model.path or not self.model.path.lower().endswith(".hirfi"):
            return self.save_model_as()
        try:
            self.model.save()
        except Exception as e:
            messagebox.showerror(APP, f"Could not save:\n{e}"); return False
        self.set_model(self.model)
        return True

    def save_model_as(self):
        if self.model is None:
            return False
        name = self.model.manifest.get("name", "model").replace(" ", "_")
        p = filedialog.asksaveasfilename(title="Save model as", initialdir=MODELS, initialfile=name + ".hirfi",
                                         defaultextension=".hirfi", filetypes=[("HI RFI model", "*.hirfi")])
        if not p:
            return False
        try:
            self.model.save(p)
        except Exception as e:
            messagebox.showerror(APP, f"Could not save:\n{e}"); return False
        self.set_model(self.model)
        return True

    def export(self, kind):
        ext = ".bin" if kind == "bin" else ".npz"
        p = filedialog.asksaveasfilename(title="Export weights", defaultextension=ext,
                                         initialfile="rfi_unet_weights" + ext, filetypes=[("weights", "*" + ext)])
        if p:
            (self.model.export_bin if kind == "bin" else self.model.export_npz)(p)
            messagebox.showinfo(APP, f"Saved {p}")

    def on_close(self):
        if self.train_tab.proc is not None:
            if not messagebox.askyesno(APP, "Training is running. Stop it and exit?"):
                return
            self.train_tab.stop(force=True)
        if not self.confirm_discard():
            return
        self.destroy()

    def show_help(self):
        w = tk.Toplevel(self); w.title("How to use"); w.geometry("760x560")
        t = tk.Text(w, wrap="word", font=("Segoe UI", 10), padx=12, pady=10)
        t.pack(fill="both", expand=True)
        t.insert("1.0", HELP); t.config(state="disabled")

    # ------------------------------------------------------------------ worker messages
    def _poll(self):
        try:
            while True:
                target, msg = self.q.get_nowait()
                target.on_message(msg)
        except queue.Empty:
            pass
        self.after(100, self._poll)


# ============================================================================ Clean tab
class CleanTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        self.stop_flag = threading.Event()
        self.worker = None
        left = ttk.Frame(self); left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="ezCol files to clean", style="Head.TLabel").pack(anchor="w")
        lf = ttk.Frame(left); lf.pack(fill="both", expand=True, pady=4)
        self.files = tk.Listbox(lf, selectmode="extended", font=("Consolas", 9))
        sb = ttk.Scrollbar(lf, command=self.files.yview); self.files.config(yscrollcommand=sb.set)
        self.files.pack(side="left", fill="both", expand=True); sb.pack(side="left", fill="y")
        bf = ttk.Frame(left); bf.pack(fill="x")
        ttk.Button(bf, text="Add files...", command=self.add_files).pack(side="left", padx=2)
        ttk.Button(bf, text="Add folder...", command=self.add_folder).pack(side="left", padx=2)
        ttk.Button(bf, text="Remove", command=self.remove).pack(side="left", padx=2)
        ttk.Button(bf, text="Clear", command=lambda: self.files.delete(0, "end")).pack(side="left", padx=2)

        right = ttk.Frame(self, padding=(16, 0, 0, 0)); right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="Settings", style="Head.TLabel").pack(anchor="w")
        g = ttk.Frame(right); g.pack(fill="x", pady=4)
        ttk.Label(g, text="Output folder").grid(row=0, column=0, sticky="w")
        self.out = tk.StringVar(value=app.settings.get("outdir", os.path.join(os.path.expanduser("~"), "rfi_cleaned")))
        ttk.Entry(g, textvariable=self.out, width=48).grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(g, text="...", width=3, command=self.pick_out).grid(row=0, column=2)
        self.use_cal = tk.BooleanVar(value=True)
        self.cal_chk = ttk.Checkbutton(g, text="Use the model's calibrated threshold", variable=self.use_cal, command=self._thr_state)
        self.cal_chk.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(g, text="Threshold").grid(row=2, column=0, sticky="w")
        self.thr = tk.DoubleVar(value=0.8)
        self.thr_scale = ttk.Scale(g, from_=0.3, to=0.99, variable=self.thr, command=lambda v: self.thr_lbl.config(text=f"{float(v):.2f}"))
        self.thr_scale.grid(row=2, column=1, sticky="we", padx=4)
        self.thr_lbl = ttk.Label(g, text="0.80", width=5); self.thr_lbl.grid(row=2, column=2)
        ttk.Label(g, text="lower = flags more, higher = flags less", foreground="#666").grid(row=3, column=1, sticky="w")
        self.plots = tk.BooleanVar(value=True); self.drop = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="Save a before/after picture for each file", variable=self.plots).grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(g, text="Leave out badly affected spectra instead of repairing them", variable=self.drop).grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Label(g, text="Hydrogen protection").grid(row=6, column=0, sticky="w", pady=(8, 0))
        self.protect = tk.StringVar(value=app.settings.get("protect", "auto"))
        ttk.Combobox(g, textvariable=self.protect, width=30,
                     values=["auto", "off", "velocity:-150:150", "channels:100:160", "freq:1420.0:1420.8"]
                     ).grid(row=6, column=1, sticky="w", padx=4, pady=(8, 0))
        ttk.Label(g, text="auto: the band where Galactic HI can be, from each file's header; there only strong (>7 sigma) "
                          "flags are kept", foreground="#666", wraplength=420).grid(row=7, column=1, sticky="w")
        ttk.Label(g, text="Estimate missing spectra").grid(row=8, column=0, sticky="w", pady=(8, 0))
        fg = ttk.Frame(g); fg.grid(row=8, column=1, sticky="w", padx=4, pady=(8, 0))
        self.fill = tk.IntVar(value=app.settings.get("fill_gaps", 0)); self.extend = tk.IntVar(value=app.settings.get("extend", 0))
        ttk.Label(fg, text="gaps up to").pack(side="left")
        ttk.Spinbox(fg, from_=0, to=50, width=4, textvariable=self.fill).pack(side="left", padx=3)
        ttk.Label(fg, text="spectra;  extrapolate").pack(side="left")
        ttk.Spinbox(fg, from_=0, to=20, width=4, textvariable=self.extend).pack(side="left", padx=3)
        ttk.Label(fg, text="at each end (0 = off)").pack(side="left")
        g.columnconfigure(1, weight=1)
        bf = ttk.Frame(right); bf.pack(fill="x", pady=10)
        self.run_btn = ttk.Button(bf, text="Clean files", style="Big.TButton", command=self.run); self.run_btn.pack(side="left")
        self.stop_btn = ttk.Button(bf, text="Stop", command=self.stop_flag.set, state="disabled"); self.stop_btn.pack(side="left", padx=6)
        ttk.Button(bf, text="Open output folder", command=self.open_out).pack(side="left", padx=6)
        self.pb = ttk.Progressbar(right, mode="determinate"); self.pb.pack(fill="x")
        self.log = tk.Text(right, height=18, font=("Consolas", 9), state="disabled"); self.log.pack(fill="both", expand=True, pady=6)
        for f in app.settings.get("clean_files", []):
            if os.path.exists(f):
                self.files.insert("end", f)
        self._thr_state()

    def model_changed(self):
        self.cal_chk.config(text=f"Use the model's calibrated threshold ({self.app.model.threshold:.3f})")

    def _thr_state(self):
        self.thr_scale.config(state="disabled" if self.use_cal.get() else "normal")

    def add_files(self):
        for f in filedialog.askopenfilenames(title="ezCol files", filetypes=[("ezCol text", "*.txt"), ("All files", "*.*")]):
            self.files.insert("end", os.path.normpath(f))

    def add_folder(self):
        d = filedialog.askdirectory(title="Folder of ezCol files")
        if d:
            for f in sorted(glob.glob(os.path.join(d, "*.txt"))):
                self.files.insert("end", os.path.normpath(f))

    def remove(self):
        for i in reversed(self.files.curselection()):
            self.files.delete(i)

    def pick_out(self):
        d = filedialog.askdirectory(title="Output folder")
        if d:
            self.out.set(os.path.normpath(d))

    def open_out(self):
        d = self.out.get()
        if os.path.isdir(d):
            os.startfile(d) if hasattr(os, "startfile") else subprocess.Popen(["xdg-open", d])

    def write(self, s):
        self.log.config(state="normal"); self.log.insert("end", s + "\n"); self.log.see("end"); self.log.config(state="disabled")

    def run(self):
        files = list(self.files.get(0, "end"))
        if not files:
            messagebox.showinfo(APP, "Add some ezCol files first."); return
        out = self.out.get().strip()
        self.app.settings.update(outdir=out, clean_files=files, protect=self.protect.get().strip() or "auto",
                                 fill_gaps=int(self.fill.get()), extend=int(self.extend.get()))
        save_settings(self.app.settings)
        thr = self.app.model.threshold if self.use_cal.get() else float(self.thr.get())
        self.stop_flag.clear(); self.run_btn.config(state="disabled"); self.stop_btn.config(state="normal")
        self.pb.config(maximum=len(files), value=0)
        self.write(f"Cleaning {len(files)} file(s) with model '{self.app.model.manifest.get('name')}', threshold {thr:.3f}")
        self.app.model.activate()
        self.worker = threading.Thread(target=self._work, args=(files, out, thr, self.plots.get(), self.drop.get(),
                                                                     self.protect.get().strip() or "auto", int(self.fill.get()),
                                                                     int(self.extend.get())), daemon=True)
        self.worker.start()

    def _work(self, files, out, thr, plots, drop, protect="auto", fill=0, extend=0):
        import csv
        rows = []
        for k, f in enumerate(files):
            if self.stop_flag.is_set():
                self.app.q.put((self, ("log", "stopped"))); break
            try:
                info = H.process_file(f, out, thr, 21, drop, 0.08, plots, protect=protect, fill_max=fill, extend=extend)
                rows.append(info)
                msg = (f"{os.path.basename(f)}: antenna {info.get('ant_flagged_pixel_pct', 0):.3f}% flagged, "
                       f"reference {info.get('ref_flagged_pixel_pct', 0):.3f}%, bad spectra "
                       f"{info.get('ant_bad_spectra', 0) + info.get('ref_bad_spectra', 0)}")
                if info.get("hi_flags_released"):
                    msg += f", {info['hi_flags_released']} weak flags on hydrogen released"
                est = info.get("ant_spectra_estimated", 0) + info.get("ref_spectra_estimated", 0)
                if est:
                    msg += f", {est} missing spectra estimated"
            except Exception as e:
                msg = f"{os.path.basename(f)}: FAILED - {e}"
            self.app.q.put((self, ("log", msg)))
            self.app.q.put((self, ("progress", k + 1)))
        if rows:
            os.makedirs(out, exist_ok=True)
            keys = sorted({k for r in rows for k in r}, key=lambda x: (x != "file", x))
            with open(os.path.join(out, "rfi_summary.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
        self.app.q.put((self, ("done", out)))

    def on_message(self, msg):
        kind, val = msg
        if kind == "log":
            self.write(val)
        elif kind == "progress":
            self.pb.config(value=val)
        elif kind == "done":
            self.write(f"Finished. Cleaned files, masks and pictures are in {val}")
            self.run_btn.config(state="normal"); self.stop_btn.config(state="disabled")


# ============================================================================ Review & teach tab
class ReviewTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=6)
        self.app = app
        self.data = None; self.res = {}; self.path = None
        top = ttk.Frame(self); top.pack(fill="x")
        ttk.Button(top, text="Open ezCol file...", command=self.open_file).pack(side="left")
        self.file_lbl = ttk.Label(top, text="no file", width=60); self.file_lbl.pack(side="left", padx=8)
        ttk.Label(top, text="Stream:").pack(side="left")
        self.stream = tk.StringVar(value="ant")
        for k, t in (("ant", "Antenna"), ("ref", "Reference")):
            ttk.Radiobutton(top, text=t, value=k, variable=self.stream, command=self.draw).pack(side="left", padx=2)
        ttk.Button(top, text="Re-analyse", command=self.analyse).pack(side="left", padx=10)
        self.status = ttk.Label(top, text="", foreground="#333"); self.status.pack(side="left", padx=8)

        teach = ttk.Frame(self, padding=(0, 6)); teach.pack(fill="x")
        ttk.Label(teach, text="Teach the network:", style="Head.TLabel").pack(side="left")
        self.mode = tk.StringVar(value="look")
        for k, t in (("look", "Look / zoom"), ("rfi", "Drag a box: missed interference"), ("clean", "Drag a box: NOT interference")):
            ttk.Radiobutton(teach, text=t, value=k, variable=self.mode, command=self._mode).pack(side="left", padx=6)
        ttk.Button(teach, text="Learn from my marks now...", command=self.learn_now).pack(side="right")

        body = ttk.PanedWindow(self, orient="horizontal"); body.pack(fill="both", expand=True)
        figf = ttk.Frame(body); body.add(figf, weight=5)
        self.fig = Figure(figsize=(10, 6.2), dpi=90)
        self.axes = [self.fig.add_subplot(3, 1, i + 1) for i in range(3)]
        for a in self.axes[1:]:
            a.sharex(self.axes[0]); a.sharey(self.axes[0])
        self.canvas = FigureCanvasTkAgg(self.fig, master=figf)
        NavigationToolbar2Tk(self.canvas, figf).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.selectors = [RectangleSelector(a, self.on_box, useblit=True, button=[1], minspanx=1, minspany=1,
                                            spancoords="data", interactive=False) for a in self.axes]
        for s in self.selectors:
            s.set_active(False)
        side = ttk.Frame(body, padding=(6, 0)); body.add(side, weight=2)
        ttk.Label(side, text="Marks (the model's experience)", style="Head.TLabel").pack(anchor="w")
        cols = ("label", "file", "spectra", "channels", "learnt")
        self.tree = ttk.Treeview(side, columns=cols, show="headings", height=20)
        for c, w in zip(cols, (60, 110, 80, 70, 50)):
            self.tree.heading(c, text=c); self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True)
        bf = ttk.Frame(side); bf.pack(fill="x", pady=4)
        ttk.Button(bf, text="Delete mark", command=self.delete_mark).pack(side="left")
        ttk.Label(side, wraplength=330, foreground="#555", text=(
            "Red box = interference the network missed. Green box = something it flagged that is not "
            "interference (for example hydrogen). Marks are stored in the model file with the data under "
            "them, then learnt in the Train tab (or with 'Learn from my marks now'). Save the model to keep them.")).pack(anchor="w")
        self._placeholder()

    def model_changed(self):
        self.tree.delete(*self.tree.get_children())
        for m in self.app.model.marks:
            self.tree.insert("", "end", iid=m["id"], values=(
                "RFI" if m["label"] == "rfi" else "not RFI", m.get("file", ""), f"{m['file_rows'][0]}-{m['file_rows'][1]}",
                f"{m['chans'][0]}-{m['chans'][1]}", "yes" if m.get("learnt") else "no"))
        self.draw_marks()

    def _placeholder(self):
        for a in self.axes:
            a.clear(); a.set_xticks([]); a.set_yticks([])
        self.axes[1].text(0.5, 0.5, "Open an ezCol file to see what the network finds", ha="center", va="center",
                          transform=self.axes[1].transAxes, fontsize=12, color="#666")
        self.canvas.draw_idle()

    def _mode(self):
        on = self.mode.get() != "look"
        for s in self.selectors:
            s.set_active(on)
        if on:
            self.status.config(text="drag a box on any panel" + (" (switch off zoom/pan in the toolbar first)" if self.canvas.toolbar.mode else ""))

    def open_file(self):
        p = filedialog.askopenfilename(title="ezCol file", initialdir=self.app.settings.get("review_dir", ""),
                                       filetypes=[("ezCol text", "*.txt"), ("All files", "*.*")])
        if not p:
            return
        self.app.settings["review_dir"] = os.path.dirname(p); save_settings(self.app.settings)
        self.path = p
        self.file_lbl.config(text=os.path.basename(p))
        self.analyse()

    def analyse(self):
        if not self.path:
            return
        self.status.config(text="analysing... (a few seconds per stream)")
        self.app.model.activate()
        threading.Thread(target=self._work, args=(self.path,), daemon=True).start()

    def _work(self, path):
        try:
            d = H.read_ezcol(path)
            res = {}
            for key in ("ant", "ref"):
                if len(d[key]) < 8:
                    continue
                P = d[key] ** 2
                cleaned, mask, prob, bad = H.clean_waterfall(P, sky_stream=(key == "ant"))
                g = H.gain_track(P)
                zb, _ = H.zscore(P / g[:, None]); za, _ = H.zscore(cleaned / g[:, None])
                res[key] = dict(P=P, mask=mask, prob=prob, bad=bad, zb=zb, za=za)
            self.app.q.put((self, ("done", (path, d, res))))
        except Exception as e:
            self.app.q.put((self, ("error", f"{e}\n{traceback.format_exc()}")))

    def on_message(self, msg):
        kind, val = msg
        if kind == "error":
            self.status.config(text="failed"); messagebox.showerror(APP, val[:2000]); return
        path, d, res = val
        if path != self.path:
            return
        self.data, self.res = d, res
        if self.stream.get() not in res and res:
            self.stream.set(next(iter(res)))
        self.draw()

    def draw(self):
        key = self.stream.get()
        if key not in self.res:
            return
        v = self.res[key]
        for a in self.axes:
            a.clear()
        ext = (-0.5, len(v["P"]) - 0.5, -0.5, v["P"].shape[1] - 0.5)
        kw = dict(aspect="auto", origin="lower", interpolation="nearest", extent=ext)
        self.axes[0].imshow(np.clip(v["zb"], -8, 8).T, cmap="RdBu_r", vmin=-8, vmax=8, **kw)
        self.axes[1].imshow(v["prob"].T, cmap="magma", vmin=0, vmax=1, **kw)
        if v["mask"].any():
            self.axes[1].contour(v["mask"].T.astype(float), levels=[0.5], colors="cyan", linewidths=0.6, extent=ext, origin="lower")
        self.axes[2].imshow(np.clip(v["za"], -8, 8).T, cmap="RdBu_r", vmin=-8, vmax=8, **kw)
        names = ("before: residual (sigma)", "network RFI probability (cyan = flagged)", "after cleaning: residual (sigma)")
        for a, t in zip(self.axes, names):
            a.set_title(t, fontsize=9, loc="left"); a.set_ylabel("channel", fontsize=8); a.tick_params(labelsize=7)
        self.axes[2].set_xlabel("spectrum number", fontsize=8)
        self.fig.tight_layout()
        self.status.config(text=f"{key}: {100 * v['mask'].mean():.3f}% of pixels flagged, {int(v['bad'].sum())} bad spectra, "
                                f"threshold {self.app.model.threshold:.3f}")
        self.draw_marks()

    def draw_marks(self):
        if not self.res or not self.path:
            return
        for a in self.axes:
            for p in list(a.patches):
                p.remove()
        base = os.path.basename(self.path)
        for m in self.app.model.marks:
            if m.get("file") != base or m.get("stream") != self.stream.get():
                continue
            r0, r1 = m["file_rows"]; c0, c1 = m["chans"]
            col = "red" if m["label"] == "rfi" else "lime"
            for a in self.axes:
                a.add_patch(Rectangle((r0 - 0.5, c0 - 0.5), r1 - r0, c1 - c0, fill=False, ec=col, lw=1.5, ls="--" if m.get("learnt") else "-"))
        self.canvas.draw_idle()

    def on_box(self, e1, e2):
        label = self.mode.get()
        if label == "look" or not self.res:
            return
        key = self.stream.get()
        r0, r1 = sorted((int(round(e1.xdata)), int(round(e2.xdata)))); c0, c1 = sorted((int(round(e1.ydata)), int(round(e2.ydata))))
        base = os.path.basename(self.path)
        for m in self.app.model.marks:
            if (m.get("file") == base and m.get("stream") == key and m["label"] == label
                    and m["file_rows"] == [r0, r1 + 1] and m["chans"] == [c0, c1 + 1]):
                self.status.config(text="that exact mark is already in the model"); return
        for m in self.app.model.marks:
            if m.get("file") == base and m.get("stream") == key and m["label"] != label:
                (a0, a1), (b0, b1) = m["file_rows"], m["chans"]
                if a0 <= r1 and r0 < a1 and b0 <= c1 and c0 < b1:
                    if not messagebox.askyesno(APP, "This box overlaps a mark with the opposite meaning, so the two "
                                                    "would contradict each other where they overlap.\nAdd it anyway?"):
                        return
                    break
        try:
            self.app.model.add_mark(label, self.res[key]["P"], (r0, r1 + 1), (c0, c1 + 1), file=self.path, stream=key)
        except Exception as e:
            messagebox.showwarning(APP, str(e)); return
        self.app.refresh_model()
        self.status.config(text=f"mark added: {'missed interference' if label == 'rfi' else 'not interference'}, "
                                f"spectra {r0}-{r1}, channels {c0}-{c1}. Save the model to keep it.")

    def delete_mark(self):
        for iid in self.tree.selection():
            self.app.model.remove_mark(iid)
        self.app.refresh_model()

    def learn_now(self):
        if not any(not m.get("learnt") for m in self.app.model.marks):
            messagebox.showinfo(APP, "There are no new marks to learn. Drag some boxes first."); return
        self.app.nb.select(self.app.train_tab)
        self.app.train_tab.preset_marks_only()


# ============================================================================ Train tab
class TrainTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        self.proc = None; self.out = None; self.hist = []
        left = ttk.Frame(self); left.pack(side="left", fill="y")
        ttk.Label(left, text="What to do", style="Head.TLabel").pack(anchor="w")
        self.kind = tk.StringVar(value="continue")
        ttk.Radiobutton(left, text="Continue training the current model", value="continue", variable=self.kind, command=self._kind).pack(anchor="w")
        ttk.Radiobutton(left, text="Train a new model from scratch", value="new", variable=self.kind, command=self._kind).pack(anchor="w")
        ttk.Label(left, text="Data to learn from", style="Head.TLabel").pack(anchor="w", pady=(12, 0))
        self.use_marks = tk.BooleanVar(value=True); self.marks_only = tk.BooleanVar(value=False)
        self.marks_chk = ttk.Checkbutton(left, text="My marks", variable=self.use_marks); self.marks_chk.pack(anchor="w")
        ttk.Checkbutton(left, text="Only my marks (quick, no data folder)", variable=self.marks_only, command=self._kind).pack(anchor="w")
        ttk.Label(left, text="Folders of ezCol files (synthetic interference is added to them):").pack(anchor="w", pady=(6, 0))
        self.folders = tk.Listbox(left, height=5, width=52, font=("Consolas", 9)); self.folders.pack(fill="x")
        for f in app.settings.get("train_folders", ["D:/LRO-H1-test-data/data"]):
            if os.path.isdir(f):
                self.folders.insert("end", f)
        bf = ttk.Frame(left); bf.pack(fill="x", pady=2)
        ttk.Button(bf, text="Add folder...", command=self.add_folder).pack(side="left")
        ttk.Button(bf, text="Remove", command=lambda: [self.folders.delete(i) for i in reversed(self.folders.curselection())]).pack(side="left", padx=4)
        g = ttk.Frame(left); g.pack(fill="x", pady=(12, 0))
        ttk.Label(g, text="Training steps").grid(row=0, column=0, sticky="w")
        self.steps = tk.IntVar(value=1000)
        ttk.Spinbox(g, from_=50, to=50000, increment=250, textvariable=self.steps, width=8).grid(row=0, column=1, sticky="w", padx=4)
        self.eta = ttk.Label(g, text="", foreground="#666"); self.eta.grid(row=0, column=2, sticky="w")
        ttk.Label(g, text="Name of the trained model").grid(row=1, column=0, sticky="w", pady=4)
        self.name = tk.StringVar(); ttk.Entry(g, textvariable=self.name, width=30).grid(row=1, column=1, columnspan=2, sticky="w", padx=4)
        ttk.Label(left, wraplength=400, foreground="#555", text=(
            "The result is saved as a NEW model file in the 'models' folder and opened; the current model file "
            "is never overwritten, so you can always go back to it. Continuing uses a gentle learning rate so "
            "what the network already knows is kept. About 0.4 s per step with 3 helper processes; "
            "1000 steps to learn new data, 200-500 to learn a few marks.")).pack(anchor="w", pady=10)
        bf = ttk.Frame(left); bf.pack(fill="x")
        self.start_btn = ttk.Button(bf, text="Start training", style="Big.TButton", command=self.start); self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bf, text="Stop (keeps what was learnt)", command=self.stop, state="disabled"); self.stop_btn.pack(side="left", padx=6)
        if not HAVE_TORCH:
            self.start_btn.config(state="disabled")
            ttk.Label(left, foreground="#a00", wraplength=400, text="Training needs PyTorch, which is not installed. "
                      "Install it with:  pip install torch   (cleaning and reviewing work without it).").pack(anchor="w", pady=6)

        right = ttk.Frame(self, padding=(16, 0, 0, 0)); right.pack(side="left", fill="both", expand=True)
        self.pb = ttk.Progressbar(right, mode="determinate"); self.pb.pack(fill="x")
        self.fig = Figure(figsize=(6, 3), dpi=90); self.ax = self.fig.add_subplot(111); self.ax2 = self.ax.twinx()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right); self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.log = tk.Text(right, height=12, font=("Consolas", 9), state="disabled"); self.log.pack(fill="both", expand=False, pady=6)
        self.steps.trace_add("write", lambda *a: self._eta())
        self._kind(); self._eta(); self._plot()

    def model_changed(self):
        n = sum(1 for m in self.app.model.marks if not m.get("learnt"))
        self.marks_chk.config(text=f"My marks ({len(self.app.model.marks)} in this model, {n} not yet learnt)")
        if not self.name.get() or self.name.get().endswith(")"):
            self.name.set(self.app.model.manifest.get("name", "model").split(" (")[0] + " (" + datetime.date.today().isoformat() + ")")

    def _kind(self):
        if self.marks_only.get():
            self.kind.set("continue"); self.use_marks.set(True)

    def _eta(self):
        try:
            n = int(self.steps.get())
        except Exception:
            return
        self.eta.config(text=f"about {max(1, round(n * 0.42 / 60))} min")

    def preset_marks_only(self):
        self.kind.set("continue"); self.use_marks.set(True); self.marks_only.set(True); self.steps.set(300)

    def add_folder(self):
        d = filedialog.askdirectory(title="Folder of ezCol files")
        if d:
            self.folders.insert("end", os.path.normpath(d))

    def write(self, s):
        self.log.config(state="normal"); self.log.insert("end", s + "\n"); self.log.see("end"); self.log.config(state="disabled")

    def start(self):
        app = self.app
        folders = list(self.folders.get(0, "end"))
        cont = self.kind.get() == "continue"
        if cont and not app.model.torch_state and not app.model.weights:
            messagebox.showerror(APP, "The current model cannot be trained further."); return
        if self.marks_only.get() and not app.model.marks:
            messagebox.showinfo(APP, "This model has no marks yet. Use the Review & teach tab first."); return
        if not self.marks_only.get() and not folders:
            messagebox.showinfo(APP, "Add a folder of ezCol files to learn from."); return
        app.settings["train_folders"] = folders; save_settings(app.settings)
        os.makedirs(MODELS, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.name.get().split(" (")[0])[:40] or "model"
        self.out = os.path.join(MODELS, f"{safe}_{stamp}.hirfi")
        cmd = [sys.executable, "-u", os.path.join(HERE, "train_rfi_unet.py"), "--steps", str(int(self.steps.get())),
               "--out", self.out, "--name", self.name.get() or safe]
        if cont:
            init = os.path.join(MODELS, f".training_start_{stamp}.hirfi")
            m = app.model
            if not self.use_marks.get():                # leave marks out of this run but keep them in the model
                keep = (m.marks, m.mark_data); m.marks, m.mark_data = [], {}
                try:
                    m.save_copy(init)
                finally:
                    m.marks, m.mark_data = keep
            else:
                m.save_copy(init)
            cmd += ["--init", init]
            self.init_tmp = init
        else:
            self.init_tmp = None
        if self.marks_only.get():
            cmd += ["--marks-only"]
        else:
            for f in folders:
                cmd += ["--data", f]
        self.hist = []; self._plot()
        self.write("starting: " + " ".join(os.path.basename(c) if i < 3 else c for i, c in enumerate(cmd)))
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = dict(os.environ, PYTHONUTF8="1", NTHREADS=str(max(1, (os.cpu_count() or 4) // 2)))
        self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace", creationflags=flags, env=env)
        self.start_btn.config(state="disabled"); self.stop_btn.config(state="normal")
        self.pb.config(value=0, maximum=int(self.steps.get()))
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc):
        for line in proc.stdout:
            self.app.q.put((self, ("line", line.rstrip())))
        proc.wait()
        self.app.q.put((self, ("exit", proc.returncode)))

    def stop(self, force=False):
        if self.proc is None:
            return
        if force:
            self.proc.kill(); return
        open(self.out + ".stop", "w").close()
        self.write("stopping after the current step - the model learnt so far will be saved ...")
        self.stop_btn.config(state="disabled")

    def on_message(self, msg):
        kind, val = msg
        if kind == "line":
            if val.startswith("@@"):
                try:
                    p = json.loads(val[2:])
                except Exception:
                    return
                st = p.get("stage")
                if st == "loading":
                    self.pb.config(maximum=p["total"], value=p["done"])
                elif st == "train":
                    self.pb.config(maximum=p["steps"], value=p["step"])
                    self.hist.append(p); self._plot()
                elif st == "calibrate":
                    self.write("calibrating the flag threshold on held-out data ...")
                elif st == "done":
                    self.result = p
            elif "Warning" not in val and not val.startswith("  warnings.warn"):
                self.write(val)
        elif kind == "exit":
            self.proc = None
            self.start_btn.config(state="normal" if HAVE_TORCH else "disabled"); self.stop_btn.config(state="disabled")
            for f in (getattr(self, "init_tmp", None), (self.out or "") + ".stop"):
                if f and os.path.exists(f):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            if val == 0 and self.out and os.path.exists(self.out):
                new = ModelPackage.load(self.out)
                old = self.app.model
                # marks made while training ran (or left out of this run) are not in the new file: carry them over
                for m in old.marks:
                    if m["id"] in old.mark_data:
                        new.import_mark(m, old.mark_data[m["id"]])
                if new.dirty:
                    new.save()
                self.app.set_model(new)
                s = new.manifest["sessions"][-1]
                self.write(f"Done. New model saved as {self.out} and opened. Threshold {new.threshold:.3f}.")
                messagebox.showinfo(APP, f"Training finished.\n\nThe new model is saved as\n{self.out}\nand is now the current model.\n\n"
                                         f"Validation: recall {s['validation']['recall']:.2f}, precision {s['validation']['precision']:.2f}\n"
                                         f"(previous session: see the Model tab). If it is worse, open your previous model again.")
            else:
                self.write(f"training ended with an error (exit code {val}) - see the messages above")

    def _plot(self):
        self.ax.clear(); self.ax2.clear()
        if self.hist:
            s = [h["step"] for h in self.hist]
            self.ax.plot(s, [h["loss"] for h in self.hist], color="#888", lw=1, label="loss")
            self.ax2.plot(s, [h["recall"] for h in self.hist], color="tab:blue", label="recall")
            self.ax2.plot(s, [h["precision"] for h in self.hist], color="tab:green", label="precision")
            self.ax2.set_ylim(0, 1); self.ax2.legend(loc="lower right", fontsize=8)
        self.ax.set_xlabel("step", fontsize=8); self.ax.set_ylabel("loss", fontsize=8); self.ax2.set_ylabel("validation", fontsize=8)
        self.ax.set_title("Training progress", fontsize=9)
        self.fig.tight_layout(); self.canvas.draw_idle()


# ============================================================================ Model tab
class ModelTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.app = app
        top = ttk.Frame(self); top.pack(fill="x")
        ttk.Label(top, text="Name").grid(row=0, column=0, sticky="w")
        self.name = tk.StringVar(); ttk.Entry(top, textvariable=self.name, width=50).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(top, text="Notes").grid(row=1, column=0, sticky="nw", pady=4)
        self.notes = tk.Text(top, height=3, width=80, font=("Segoe UI", 9)); self.notes.grid(row=1, column=1, sticky="w", padx=4, pady=4)
        bf = ttk.Frame(top); bf.grid(row=0, column=2, rowspan=2, sticky="n", padx=10)
        ttk.Button(bf, text="Apply name/notes", command=self.apply).pack(fill="x", pady=1)
        ttk.Button(bf, text="Save model", command=app.save_model).pack(fill="x", pady=1)
        ttk.Button(bf, text="Export for C++ (.bin)", command=lambda: app.export("bin")).pack(fill="x", pady=1)
        body = ttk.PanedWindow(self, orient="horizontal"); body.pack(fill="both", expand=True, pady=6)
        self.info = tk.Text(body, font=("Consolas", 9), wrap="none"); body.add(self.info, weight=3)
        ff = ttk.Frame(body); body.add(ff, weight=2)
        self.fig = Figure(figsize=(5, 4), dpi=90); self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=ff); self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def model_changed(self):
        m = self.app.model
        self.name.set(m.manifest.get("name", ""))
        self.notes.delete("1.0", "end"); self.notes.insert("1.0", m.manifest.get("notes", ""))
        self.info.config(state="normal"); self.info.delete("1.0", "end")
        self.info.insert("1.0", m.summary() + "\n\nFiles seen in training:\n  " + "\n  ".join(m.manifest.get("files_seen", [])))
        self.info.config(state="disabled")
        self.ax.clear()
        log = m.train_log
        if log:
            x = [r.get("total_step", r["step"]) for r in log]
            self.ax.plot(x, [r["recall"] for r in log], ".", ms=3, label="recall", color="tab:blue")
            self.ax.plot(x, [r["precision"] for r in log], ".", ms=3, label="precision", color="tab:green")
            b = 0
            for s in m.manifest.get("sessions", [])[:-1]:
                b += s.get("steps", 0); self.ax.axvline(b, color="#aaa", lw=0.8, ls="--")
            self.ax.set_ylim(0, 1); self.ax.legend(fontsize=8)
        self.ax.set_title("Validation during all training sessions\n(dashed: start of a new session)", fontsize=9)
        self.ax.set_xlabel("total training step", fontsize=8)
        self.fig.tight_layout(); self.canvas.draw_idle()

    def apply(self):
        m = self.app.model
        m.manifest["name"] = self.name.get().strip() or "model"
        m.manifest["notes"] = self.notes.get("1.0", "end").strip()
        m.dirty = True
        self.app.refresh_model()


HELP = """HI RFI Cleaner - how to use

THE MODEL
Everything the neural network has learnt lives in one .hirfi model file: its weights, the flag threshold
calibrated for it, the history of every training session (which data, how many steps, how well it did),
and your marks. Open, save and copy it like a document (File menu, or the buttons at the top). To use the
same network on another computer, copy the .hirfi file and open it there. 'Export for C++' writes the
weights for the C++ library (HiRfi::Cleaner::loadWeights).

CLEAN FILES
Add ezCol files or a whole folder, choose an output folder and press 'Clean files'. For every file you get
<name>_cleaned.txt (same layout, interference replaced), <name>_rfimask.npz (flags and probabilities),
optionally <name>_rfi.png (before / network / after), and rfi_summary.csv for all files.
The calibrated threshold gives about 0.02% false flags; lower it to flag more, raise it to flag less.
Hydrogen protection (default 'auto'): from each file's header (site, pointing, frequencies) the program works
out, spectrum by spectrum, the velocities where Galactic hydrogen can be; there only strong flags (> 7 sigma)
are kept, so bright, changing hydrogen is not mistaken for interference. 'off' turns it off; or give your own
band as velocity:v1:v2 (km/s), channels:a:b or freq:f1:f2 (MHz).
Estimate missing spectra: spectra missing in short time gaps (up to the number you set) are estimated from their
neighbours, and a few can be extrapolated before the first and after the last. Longer gaps are left empty.
Every estimated spectrum is listed in <name>_estimated_spectra.json.

REVIEW & TEACH
Open one file to see the residual waterfall before cleaning, the network's RFI probability (flags outlined in
cyan) and the result. Zoom with the toolbar. If the network missed interference, pick
'Drag a box: missed interference' and drag a box round it; if it flagged something that is not
interference (hydrogen, a gain jump), pick 'Drag a box: NOT interference'. Each box is stored in the model
with the data under it - this is the network's experience. Then 'Learn from my marks now' (a few minutes)
or include them in a longer training run. Dashed boxes have already been learnt.

TRAIN
Continue training the current model on new data folders and/or your marks, or train a new model from
scratch (about 30 minutes for 4000 steps). The result is saved as a new file in the 'models' folder, so
earlier models are never lost - if a new one is worse, just open the previous one again. Training needs
PyTorch (pip install torch); cleaning does not.
"""


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
