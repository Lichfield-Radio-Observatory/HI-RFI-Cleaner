# HI RFI Cleaner tools - V1.1_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Portable model file for the HI RFI network: one .hirfi file carries everything the network has learned.

A .hirfi file is an ordinary ZIP archive (rename it to .zip to look inside):

  manifest.json         name, notes, architecture, calibrated threshold, full training history
                        (every session: date, steps, data used, validation scores), files seen
  weights.npz           network weights for cleaning (numpy only - no PyTorch needed)
  model.pt              PyTorch state, used to continue training (optional)
  train_log.json        loss / recall / precision / false-flag rate during every training session
  experience/marks.json the corrections you made while reviewing data ("this is RFI", "this is not RFI")
  experience/marks.npz  the data under each mark (so the marks travel with the model and can be
                        learnt from on another computer, without the original files)
  replay.npz            replay memory: a sample of real data segments the network was trained on, so it
                        can keep training anywhere (with your marks) without forgetting old skills
  weights.bin           the same weights for the C++ library (HiRfi::Cleaner::loadWeights)

Copy the .hirfi file to another computer, open it in the GUI (or `hi_rfi_clean.py --model file.hirfi`),
and the network carries on exactly where it left off.
"""
import datetime as _dt
import io
import json
import os
import struct
import zipfile

import numpy as np

FORMAT = "hirfi-model"
FORMAT_VERSION = 1
BLOCKS = ["e1", "e2", "e3", "d2", "d1"]
PARTS = ["c1.weight", "c1.bias", "b1.weight", "b1.bias", "b1.running_mean", "b1.running_var",
         "c2.weight", "c2.bias", "b2.weight", "b2.bias", "b2.running_mean", "b2.running_var"]


def now():
    return _dt.datetime.now().isoformat(timespec="seconds")


class ModelPackage:
    """In-memory model: weights (numpy dict), optional torch state bytes, manifest, log, marks."""

    def __init__(self):
        self.path = None
        self.weights = {}            # name -> float32 array (no 'threshold')
        self.threshold = 0.5
        self.torch_state = None      # bytes of torch.save(state_dict) or None
        self.manifest = dict(format=FORMAT, format_version=FORMAT_VERSION, name="unnamed model", notes="",
                             created=now(), modified=now(), architecture=dict(inputs=3, widths=[12, 24, 48]),
                             threshold=0.5, threshold_rule="0.02% false flags on held-out clean pixels",
                             total_training_steps=0, sessions=[], files_seen=[])
        self.train_log = []
        self.marks = []              # list of dicts (see add_mark)
        self.mark_data = {}          # mark id -> float32 power snippet (rows, channels)
        self.extras = {}             # other files kept as-is (evaluation.json, plots)
        self.replay = {}             # 'train'/'val' -> float32 (n, rows, channels) power segments
        self.dirty = False

    # ------------------------------------------------------------------ loading / saving
    @classmethod
    def load(cls, path):
        """Open a .hirfi package, or wrap a bare weights .npz (rfi_unet_weights.npz)."""
        m = cls()
        if zipfile.is_zipfile(path) and not path.lower().endswith(".npz"):
            with zipfile.ZipFile(path) as z:
                names = set(z.namelist())
                man = json.loads(z.read("manifest.json"))
                if man.get("format") != FORMAT:
                    raise ValueError(f"{os.path.basename(path)} is not a HI RFI model file")
                if man.get("format_version", 1) > FORMAT_VERSION:
                    raise ValueError("this model file was written by a newer version of the program")
                m.manifest.update(man)
                m._set_weights(dict(np.load(io.BytesIO(z.read("weights.npz")))))
                if "model.pt" in names:
                    m.torch_state = z.read("model.pt")
                if "train_log.json" in names:
                    m.train_log = json.loads(z.read("train_log.json"))
                if "experience/marks.json" in names:
                    m.marks = json.loads(z.read("experience/marks.json"))
                if "experience/marks.npz" in names:
                    d = np.load(io.BytesIO(z.read("experience/marks.npz")))
                    m.mark_data = {k: d[k] for k in d.files}
                if "replay.npz" in names:
                    d = np.load(io.BytesIO(z.read("replay.npz")))
                    m.replay = {k: d[k].astype(np.float32) for k in d.files}   # may be stored as float16
                for n in names:
                    if n.startswith("extras/"):
                        m.extras[n[7:]] = z.read(n)
        else:
            m._set_weights(dict(np.load(path)))
            m.manifest["name"] = os.path.splitext(os.path.basename(path))[0]
        m.path = path
        m.dirty = False
        return m

    @classmethod
    def from_files(cls, weights_npz, torch_pt=None, train_log=None, name="model", notes="", extras=()):
        m = cls.load(weights_npz)
        m.path = None
        m.manifest["name"] = name; m.manifest["notes"] = notes
        if torch_pt and os.path.exists(torch_pt):
            m.torch_state = open(torch_pt, "rb").read()
        if train_log and os.path.exists(train_log):
            m.train_log = json.load(open(train_log))
        for e in extras:
            if os.path.exists(e):
                m.extras[os.path.basename(e)] = open(e, "rb").read()
        m.dirty = True
        return m

    def save(self, path=None):
        path = path or self.path
        if not path:
            raise ValueError("no file name given")
        self.manifest["modified"] = now()
        self.manifest["threshold"] = float(self.threshold)
        self.manifest["marks"] = len(self.marks)
        tmp = path + ".tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json", json.dumps(self.manifest, indent=1))
            z.writestr("weights.npz", self.weights_npz_bytes())
            z.writestr("weights.bin", self.weights_bin_bytes())
            if self.torch_state:
                z.writestr("model.pt", self.torch_state)
            z.writestr("train_log.json", json.dumps(self.train_log))
            z.writestr("experience/marks.json", json.dumps(self.marks, indent=1))
            b = io.BytesIO(); np.savez_compressed(b, **self.mark_data); z.writestr("experience/marks.npz", b.getvalue())
            if self.replay:
                b = io.BytesIO(); np.savez_compressed(b, **self.replay); z.writestr("replay.npz", b.getvalue())
            for k, v in self.extras.items():
                z.writestr("extras/" + k, v)
            z.writestr("README.txt", __doc__)
        os.replace(tmp, path)                     # never leaves a half-written model behind
        self.path = path
        self.dirty = False
        return path

    def save_copy(self, path):
        """Write the model to another file without changing which file this model is linked to."""
        keep = (self.path, self.dirty, dict(self.manifest))
        try:
            self.save(path)
        finally:
            self.path, self.dirty = keep[0], keep[1]
            self.manifest.update(keep[2])
        return path

    # ------------------------------------------------------------------ weights
    def _set_weights(self, raw):
        raw = dict(raw)
        if "threshold" in raw:
            self.threshold = float(raw.pop("threshold"))
            self.manifest["threshold"] = self.threshold
        self.weights = {k: v.astype(np.float32) for k, v in raw.items() if "num_batches" not in k}
        w = self.weights
        if "e1.c1.weight" in w:
            self.manifest["architecture"] = dict(inputs=int(w["e1.c1.weight"].shape[1]),
                                                 widths=[int(w[f"{b}.c1.weight"].shape[0]) for b in ("e1", "e2", "e3")])

    def weights_npz_bytes(self):
        b = io.BytesIO(); np.savez(b, threshold=np.array(self.threshold), **self.weights); return b.getvalue()

    def weights_bin_bytes(self):
        names = [f"{b}.{p}" for b in BLOCKS for p in PARTS] + ["out.weight", "out.bias"]
        flat = np.concatenate([self.weights[n].ravel() for n in names]).astype("<f4")
        a = self.manifest["architecture"]
        return (b"HIRF" + struct.pack("<6i", 1, a["inputs"], *a["widths"], flat.size)
                + struct.pack("<f", self.threshold) + flat.tobytes())

    def export_bin(self, path):
        open(path, "wb").write(self.weights_bin_bytes())

    def export_npz(self, path):
        open(path, "wb").write(self.weights_npz_bytes())

    def activate(self):
        """Make hi_rfi_clean use this model for cleaning."""
        import hi_rfi_clean as H
        H.set_model(self.weights, self.threshold)

    # ------------------------------------------------------------------ experience (marks)
    def add_mark(self, label, power, rows, chans, file="", stream="ant", note="", context=60):
        """Remember a correction. label 'rfi' (the network missed interference here) or 'clean'
        (the network flagged something that is not interference, e.g. hydrogen). power: the whole
        stream (time, channel) linear power; rows/chans: (start, stop) of the marked box.
        The box plus `context` spectra either side is stored, so it can be learnt from later."""
        assert label in ("rfi", "clean")
        T = len(power)
        r0, r1 = max(0, int(rows[0])), min(T, int(rows[1]))
        c0, c1 = max(0, int(chans[0])), min(power.shape[1], int(chans[1]))
        if r1 <= r0 or c1 <= c0:
            raise ValueError("empty mark")
        s0, s1 = max(0, r0 - context), min(T, r1 + context)
        mid = "m%04d" % (max([int(x["id"][1:]) for x in self.marks] + [0]) + 1)
        self.mark_data[mid] = np.asarray(power[s0:s1], np.float32)
        self.marks.append(dict(id=mid, label=label, file=os.path.basename(file), stream=stream,
                               rows=[r0 - s0, r1 - s0], chans=[c0, c1], file_rows=[r0, r1],
                               note=note, added=now(), learnt=False))
        self.dirty = True
        return mid

    def import_mark(self, mark, data):
        """Copy a mark (and its stored data) from another model; returns the new id, or None if already present."""
        key = (mark.get("file"), mark.get("stream"), tuple(mark["file_rows"]), tuple(mark["chans"]), mark["label"])
        for m in self.marks:
            if (m.get("file"), m.get("stream"), tuple(m["file_rows"]), tuple(m["chans"]), m["label"]) == key:
                return None
        mid = "m%04d" % (max([int(x["id"][1:]) for x in self.marks] + [0]) + 1)
        self.marks.append(dict(mark, id=mid, learnt=False))
        self.mark_data[mid] = np.asarray(data, np.float32)
        self.dirty = True
        return mid

    def remove_mark(self, mid):
        self.marks = [m for m in self.marks if m["id"] != mid]
        self.mark_data.pop(mid, None)
        self.dirty = True

    # ------------------------------------------------------------------ description
    def summary(self):
        m = self.manifest
        lines = [f"Name: {m.get('name')}", f"Notes: {m.get('notes') or '-'}",
                 f"Created: {m.get('created')}    Last saved: {m.get('modified')}",
                 f"File: {self.path or '(not saved yet)'}",
                 f"Network: U-Net, {m['architecture']['inputs']} input planes, widths {m['architecture']['widths']}, "
                 f"{sum(v.size for v in self.weights.values()):,} weights",
                 f"Flag threshold: {self.threshold:.3f}  ({m.get('threshold_rule')})",
                 f"Can continue training: {'yes' if self.torch_state else 'no (no PyTorch state in this file)'}",
                 f"Total training steps: {m.get('total_training_steps', 0):,}",
                 f"Files seen in training: {len(m.get('files_seen', []))}",
                 f"Replay memory: {sum(len(v) for v in self.replay.values())} real data segments "
                 f"({len(self.replay.get('train', []))} training, {len(self.replay.get('val', []))} validation)",
                 f"Your marks (experience): {len(self.marks)}  "
                 f"({sum(x['label'] == 'rfi' for x in self.marks)} missed RFI, "
                 f"{sum(x['label'] == 'clean' for x in self.marks)} false flags; "
                 f"{sum(1 for x in self.marks if not x.get('learnt'))} not yet learnt)", "", "Training history:"]
        for i, s in enumerate(m.get("sessions", [])):
            v = s.get("validation", {})
            lines.append(f"  {i + 1}. {s.get('date', '?')[:16].replace('T', ' ')}  {s.get('kind', '?'):<9} {s.get('steps', 0):>6} steps  "
                         f"{s.get('n_files', '?')} files  {s.get('n_marks', 0)} marks  "
                         f"recall(p>0.5) {v.get('recall', float('nan')):.2f}  precision {v.get('precision', float('nan')):.2f}  "
                         f"threshold {s.get('threshold', float('nan')):.3f}")
            if s.get("data"):
                lines.append(f"       data: {s['data']}")
        if not m.get("sessions"):
            lines.append("  (none recorded)")
        return "\n".join(lines)
