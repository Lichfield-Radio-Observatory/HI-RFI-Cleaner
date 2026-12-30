"""install_gnuradio.py V1.7_301226 - make the HI RFI Clean blocks available in GNU Radio Companion.

Run it with GNU Radio's Python (radioconda), from this folder:
    C:\\ProgramData\\radioconda\\python.exe install_gnuradio.py            (install)
    C:\\ProgramData\\radioconda\\python.exe install_gnuradio.py --remove   (uninstall)

What it does (nothing needs administrator rights, and nothing outside your user profile is changed):
  1. copies the three block definitions (grc/*.yml) to %USERPROFILE%\\.local\\state\\gnuradio,
     a folder GNU Radio Companion always searches;
  2. writes hirfi_gr.pth into this Python's per-user site-packages, so "import hirfi_gr" finds this folder.
"""
import glob
import os
import shutil
import site
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GRC_USER = os.path.join(os.path.expanduser("~"), ".local", "state", "gnuradio")
PTH = os.path.join(site.getusersitepackages(), "hirfi_gr.pth")
NATIVE_PY = os.path.join(HERE, "native", "Lib", "site-packages")           # the native C++ block, if built
NATIVE_GRC = os.path.join(HERE, "native", "share", "gnuradio", "grc", "blocks")


def main():
    remove = "--remove" in sys.argv
    ymls = glob.glob(os.path.join(HERE, "grc", "*.block.yml")) + glob.glob(os.path.join(NATIVE_GRC, "*.block.yml"))
    if remove:
        for y in ymls:
            t = os.path.join(GRC_USER, os.path.basename(y))
            if os.path.exists(t):
                os.remove(t)
                print("removed", t)
        if os.path.exists(PTH):
            os.remove(PTH)
            print("removed", PTH)
        return
    try:
        import gnuradio  # noqa: F401
    except ImportError:
        print("Warning: this Python has no GNU Radio. Run the script with GNU Radio's python.exe (radioconda).")
    os.makedirs(GRC_USER, exist_ok=True)
    for y in ymls:
        shutil.copy2(y, GRC_USER)
        print("block definition ->", os.path.join(GRC_USER, os.path.basename(y)))
    os.makedirs(os.path.dirname(PTH), exist_ok=True)
    with open(PTH, "w") as fh:
        fh.write(HERE + "\n")
        if os.path.isdir(os.path.join(NATIVE_PY, "gnuradio", "hirfi")):
            fh.write(NATIVE_PY + "\n")
    print("python path      ->", PTH, "(points to", HERE + ")")
    sys.path.insert(0, HERE)
    import hirfi_gr
    print("OK: hirfi_gr", hirfi_gr.__version__, "imports; open GNU Radio Companion and look for the [HI RFI Clean] category.")
    print("cleaning engine  ->", hirfi_gr.engine.status())
    if os.path.isdir(os.path.join(NATIVE_PY, "gnuradio", "hirfi")):
        sys.path.insert(0, NATIVE_PY)
        import gnuradio
        gnuradio.__path__.append(os.path.join(NATIVE_PY, "gnuradio"))
        from gnuradio import hirfi  # noqa: F401
        print("native C++ block ->", NATIVE_PY, "(HI RFI Clean (native C++) in GRC)")
    else:
        print("native C++ block -> not built (optional: gr-hirfi\\build_windows.bat)")
    if not hirfi_gr.engine.available():
        print("                    (the Python engine will be used; see README_gnuradio.md to build the C++ library)")
    if os.environ.get("GR_PREFIX") and os.path.normcase(os.environ["GR_PREFIX"]) != os.path.normcase(sys.prefix):
        print("\nNote: the Windows variable GR_PREFIX is set to", os.environ["GR_PREFIX"])
        print("so this GNU Radio Companion loads that installation's block library, which can generate code this")
        print("GNU Radio cannot run (Qt GUI blocks). Start GRC with 'GNU Radio Companion (HI RFI Clean).bat' to avoid it.")


if __name__ == "__main__":
    main()
