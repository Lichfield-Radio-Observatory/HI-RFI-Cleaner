"""hirfi_gr V1.7_301226 - GNU Radio blocks for the neural-network hydrogen-line RFI cleaner (hi_rfi_clean).

Blocks (also in GNU Radio Companion under "HI RFI Clean"):
  ezcol_source  - reads one stream (antenna or reference) of an ezCol file as power spectra (vectors)
  rfi_clean     - removes RFI from a stream of power spectra (live or from file) with the neural network
  ezcol_sink    - writes the cleaned spectra back into an ezCol file of the same layout

The cleaning runs in the C++ engine (hi_rfi_clean.dll / libhi_rfi_clean.so, through ctypes - see engine.py) or in
the Python engine (hi_rfi_clean.py, bundled in hirfi_gr/core); both give the same flags. engine.status() says which
C++ library was found.
"""
import os
import sys

__version__ = "V1.7_301226"

_HERE = os.path.dirname(os.path.abspath(__file__))


def _find_core():
    for d in (os.path.join(_HERE, "core"),                       # bundled copy (release package)
              os.path.normpath(os.path.join(_HERE, "..", ".."))):  # development: hi_rfi_clean/ folder
        if os.path.exists(os.path.join(d, "hi_rfi_clean.py")):
            return d
    raise ImportError("hi_rfi_clean.py not found (expected in hirfi_gr/core)")


CORE_DIR = _find_core()
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)
import hi_rfi_clean as core  # noqa: E402

from . import engine, models  # noqa: E402,F401

try:                                                    # the package default model (models/models.json)
    models.activate("")
except Exception as _ex:                                # reported again when cleaning starts
    MODEL_ERROR = str(_ex)

try:                                                    # the blocks need GNU Radio; the engines do not
    from .blocks import ezcol_source, rfi_clean, ezcol_sink  # noqa: E402,F401
    HAVE_GR = True
except ImportError as _ex:                              # e.g. testing the engines with a plain Python
    HAVE_GR = False
    GR_IMPORT_ERROR = str(_ex)
