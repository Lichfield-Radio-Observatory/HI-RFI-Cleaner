"""flowgraph_chooser.py V1.7_301226 - choose the cleaning engine BEFORE GNU Radio Companion opens, then open the
example flowgraphs made for that engine.

  C++ engine (ctypes)     examples hirfi_clean_file / hirfi_live_demo, with their "engine" parameter set to cpp
  Python engine           the same examples, with engine = python
  Native C++ block        hirfi_clean_file_native / hirfi_live_demo_native (gr-hirfi). These, and the native block's
                          definition, are given to GRC ONLY when this option is chosen, after a warning about the extra
                          dependencies and the measured speeds.

The examples for the C++ and Python engines are written to examples/chosen/ (copies with the engine set; the
originals are not changed). Run with GNU Radio's Python (the GRC launcher .bat does this):
    python flowgraph_chooser.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from PyQt5 import QtWidgets  # noqa: E402
from PyQt5.QtCore import Qt  # noqa: E402

import hirfi_gr  # noqa: E402
from hirfi_gr import engine as E  # noqa: E402

VERSION = "V1.7_301226"
EX = os.path.join(HERE, "examples")
NATIVE_PY = os.path.join(HERE, "native", "Lib", "site-packages")
NATIVE_GRC = os.path.join(HERE, "native", "share", "gnuradio", "grc", "blocks")


def grc_exe():
    for base in (os.environ.get("CONDA_PREFIX", ""), sys.prefix, r"C:\ProgramData\radioconda",
                 os.path.expanduser(r"~\radioconda")):
        for sub in ("Scripts", os.path.join("Library", "bin"), "bin"):
            p = os.path.join(base, sub, "gnuradio-companion.exe" if os.name == "nt" else "gnuradio-companion")
            if base and os.path.exists(p):
                return p
    return None


def engine_flowgraphs(engine):
    """Copies of the two examples with the engine parameter set (examples/chosen/<name>_<engine>.grc)."""
    out_dir = os.path.join(EX, "chosen")
    os.makedirs(out_dir, exist_ok=True)
    label = {"cpp": "C++ engine", "python": "Python engine"}[engine]
    out = []
    for name in ("hirfi_clean_file", "hirfi_live_demo"):
        s = open(os.path.join(EX, name + ".grc"), encoding="utf-8").read()
        i = s.index("- name: engine")
        j = s.index("    value: auto", i)
        s = s[:j] + f"    value: {engine}" + s[j + len("    value: auto"):]
        s = s.replace(f"    id: {name}\n", f"    id: {name}_{engine}\n", 1)
        s = s.replace("    title: HI RFI Clean - ", f"    title: HI RFI Clean ({label}) - ", 1)
        p = os.path.join(out_dir, f"{name}_{engine}.grc")
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(s)
        out.append(p)
    return out


def launch(choice, files=None):
    """Open GRC for this choice ('cpp', 'python' or 'native'). Returns the Popen, or raises."""
    exe = grc_exe()
    if not exe:
        raise RuntimeError("GNU Radio Companion (radioconda) was not found.")
    env = dict(os.environ)
    env.pop("GR_PREFIX", None)                          # use radioconda's own block library (see README)
    blocks = [os.path.join(HERE, "grc")]
    py = [HERE]
    if choice == "native":
        blocks.append(NATIVE_GRC)
        py.append(NATIVE_PY)
        files = files or [os.path.join(EX, "hirfi_clean_file_native.grc"), os.path.join(EX, "hirfi_live_demo_native.grc")]
    else:
        files = files or engine_flowgraphs(choice)
    env["GRC_BLOCKS_PATH"] = os.pathsep.join(blocks)
    env["PYTHONPATH"] = os.pathsep.join(py + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return subprocess.Popen([exe] + list(files), env=env)


class Chooser(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"HI RFI Clean - choose the flowgraph engine ({VERSION})")
        self.choice = None
        L = QtWidgets.QVBoxLayout(self)
        L.addWidget(QtWidgets.QLabel("<b>Which engine should the example flowgraphs use?</b><br>"
                                     "All three give identical RFI flags. Times: whole 7 June 2024 file, both streams."))
        cpp_ok, native_ok = E.available(), E.native_built() and hirfi_gr.HAVE_GR
        speeds = {k: t for k, _, t in E.SPEEDS}
        self.group = QtWidgets.QButtonGroup(self)
        opts = [("cpp", f"C++ engine (hi_rfi_clean.dll via ctypes) - {speeds['cpp']:.1f} s - fastest", cpp_ok,
                 "" if cpp_ok else E.status()),
                ("python", f"Python engine (NumPy) - {speeds['python']:.1f} s", True, ""),
                ("native", f"Native C++ GNU Radio block (gr-hirfi) - {speeds['native']:.1f} s - not faster; "
                           "extra dependencies", native_ok,
                 "" if native_ok else "not built: run gr-hirfi\\build_windows.bat (see README)")]
        self.buttons = {}
        for key, text, ok, why in opts:
            b = QtWidgets.QRadioButton(text + ("" if ok else f"   [unavailable: {why}]"))
            b.setEnabled(ok)
            self.group.addButton(b)
            self.buttons[key] = b
            L.addWidget(b)
        (self.buttons["cpp"] if cpp_ok else self.buttons["python"]).setChecked(True)
        note = QtWidgets.QLabel(E.SPEED_NOTE)
        note.setWordWrap(True)
        note.setStyleSheet("color: #555555")
        L.addWidget(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Open | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        L.addWidget(bb)
        self.resize(720, 280)

    def accept(self):
        key = next(k for k, b in self.buttons.items() if b.isChecked())
        if key == "native" and not confirm_native(self):
            return
        self.choice = key
        super().accept()


def confirm_native(parent=None):
    """Warning about the native block's extra dependencies and speed. True = go ahead."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Warning)
    box.setWindowTitle("Native C++ block - extra dependencies")
    box.setText("<b>The native C++ GNU Radio block needs extra dependencies and is not faster.</b>")
    box.setInformativeText(E.NATIVE_WARNING.replace("\n", "<br>"))
    box.setTextFormat(Qt.RichText)
    box.setStandardButtons(QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel)
    box.button(QtWidgets.QMessageBox.Ok).setText("Use the native block")
    box.setDefaultButton(QtWidgets.QMessageBox.Cancel)
    return box.exec_() == QtWidgets.QMessageBox.Ok


def choose_and_open(parent=None):
    """Show the chooser; open GRC with the chosen engine's flowgraphs. Returns the choice, or None if cancelled."""
    d = Chooser(parent)
    if d.exec_() != QtWidgets.QDialog.Accepted or not d.choice:
        return None
    launch(d.choice)
    return d.choice


def main():
    if len(sys.argv) > 1:                              # files given: open them as they are, with every block available
        launch("native" if E.native_built() else "cpp", sys.argv[1:])
        return 0
    app = QtWidgets.QApplication(sys.argv)  # noqa: F841
    try:
        choose_and_open()
    except Exception as ex:
        QtWidgets.QMessageBox.critical(None, "HI RFI Clean", str(ex))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
