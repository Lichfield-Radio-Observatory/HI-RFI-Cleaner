"""finish_install.py V1.2_121226 - after 'cmake --install': put gnuradio-hirfi.dll next to the Python module, so
"from gnuradio import hirfi" finds it without changing PATH, and check that the module imports.
Usage (build_windows.bat does this):  python finish_install.py <install prefix>"""
import glob
import os
import shutil
import sys

prefix = os.path.abspath(sys.argv[1])
mod = os.path.join(prefix, "Lib", "site-packages", "gnuradio", "hirfi")
for dll in glob.glob(os.path.join(prefix, "bin", "*.dll")):
    shutil.copy2(dll, mod)
sys.path.insert(0, os.path.join(prefix, "Lib", "site-packages"))
import gnuradio  # noqa: E402
gnuradio.__path__.append(os.path.join(prefix, "Lib", "site-packages", "gnuradio"))
from gnuradio import hirfi  # noqa: E402
b = hirfi.rfi_clean_native(256, True, -1, 4096, 32, 21, 0.08, "auto", 7.0, *[float("nan")] * 6, 0.0, "")
print("OK: gnuradio.hirfi imports from", mod, "- built-in model threshold", round(b.model_threshold(), 3))
