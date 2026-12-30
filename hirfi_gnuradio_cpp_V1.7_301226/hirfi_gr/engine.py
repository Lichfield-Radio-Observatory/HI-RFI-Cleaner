"""hirfi_gr/engine.py V1.7_301226 - choose between the C++ cleaner (hi_rfi_clean.dll / libhi_rfi_clean.so, through its
C API with ctypes) and the Python/NumPy cleaner (hirfi_gr/core/hi_rfi_clean.py).

Both give the same flags and repaired values (checked by test_engines.py). The C++ one is faster and needs no SciPy
at cleaning time; the Python one is always there and is used automatically when the library cannot be loaded.

    engine = "auto"    C++ if the library loads, otherwise Python
             "cpp"     C++; falls back to Python (with a warning) if the library cannot be loaded
             "python"  Python only

Set the environment variable HIRFI_NO_CPP=1 to switch the C++ engine off (e.g. to compare or to test the fallback).

Where the library is looked for (first found wins):
    environment variable HIRFI_CPP_LIB (full path of the .dll / .so / .dylib)
    <package>/cpp/build/...            (your own CMake build:  cmake -S cpp -B cpp/build && cmake --build cpp/build --config Release)
    <package>/cpp/windows/hi_rfi_clean.dll   (the ready-built 64-bit Windows library shipped in the package)
"""
import ctypes
import os
import struct
import sys
import tempfile
import threading
import warnings

import numpy as np

VERSION = "V1.7_301226"
ENGINES = ("auto", "cpp", "python")

_HERE = os.path.dirname(os.path.abspath(__file__))
_lock = threading.Lock()
_lib = None              # ctypes.CDLL once loaded
_lib_path = None
_lib_error = None        # why it could not be loaded
_tried = False
_handles = {}            # model key -> C handle
_warned = set()


def _core():
    from . import core
    return core


# ------------------------------------------------------------------------------------------------ loading
def _candidates():
    env = os.environ.get("HIRFI_CPP_LIB")
    if env:
        yield env
    if sys.platform.startswith("win"):
        names = ["hi_rfi_clean.dll", "libhi_rfi_clean.dll"]
    elif sys.platform == "darwin":
        names = ["libhi_rfi_clean.dylib", "libhi_rfi_clean.so"]
    else:
        names = ["libhi_rfi_clean.so", "hi_rfi_clean.so"]
    for root in (os.path.join(_HERE, "..", "cpp"),            # release package: <package>/cpp
                 os.path.join(_HERE, "..", "..", "cpp")):     # development: hi_rfi_clean/cpp
        root = os.path.normpath(root)
        for sub in ("build/Release", "build", "build/RelWithDebInfo", "windows" if sys.platform.startswith("win") else "lib", ""):
            for n in names:
                yield os.path.join(root, sub, n)


def _declare(lib):
    c_p, c_i, c_d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    dp, ub, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_float)
    lib.hirfi_create.restype, lib.hirfi_create.argtypes = c_p, [ctypes.c_char_p]
    lib.hirfi_destroy.restype, lib.hirfi_destroy.argtypes = None, [c_p]
    lib.hirfi_version.restype, lib.hirfi_version.argtypes = ctypes.c_char_p, []
    lib.hirfi_default_threshold.restype, lib.hirfi_default_threshold.argtypes = c_d, [c_p]
    lib.hirfi_hi_band.restype = c_i
    lib.hirfi_hi_band.argtypes = [c_i, c_i, ctypes.c_char_p, c_d, c_d, c_d, c_d, c_d, c_d, dp, ub]
    lib.hirfi_clean_ex.restype = c_i
    lib.hirfi_clean_ex.argtypes = [c_p, dp, c_i, c_i, c_i, c_d, c_i, c_d, c_i, ub, c_d, dp, ub, ub, fp,
                                   ctypes.POINTER(c_i)]


def load():
    """Load the C++ library once. Returns True if it is usable."""
    global _lib, _lib_path, _lib_error, _tried
    with _lock:
        if _tried:
            return _lib is not None
        _tried = True
        if os.environ.get("HIRFI_NO_CPP", "").strip() not in ("", "0"):
            _lib_error = "switched off by the environment variable HIRFI_NO_CPP"
            return False
        errors = []
        for p in _candidates():
            if not os.path.isfile(p):
                continue
            try:
                lib = ctypes.CDLL(os.path.abspath(p))
            except OSError as ex:
                errors.append(f"{p}: {ex}")
                continue
            if not hasattr(lib, "hirfi_clean_ex"):
                errors.append(f"{p}: too old (no hirfi_clean_ex - needs the C API V1.2 or later)")
                continue
            _declare(lib)
            h = lib.hirfi_create(None)
            if not h:
                errors.append(f"{p}: could not create a cleaner (no built-in weights?)")
                continue
            _handles[""] = h
            _lib, _lib_path = lib, os.path.abspath(p)
            return True
        _lib_error = "; ".join(errors) if errors else "hi_rfi_clean library not found (see README_gnuradio.md)"
        return False


def available():
    return load()


def library_path():
    load()
    return _lib_path


def cpp_version():
    return _lib.hirfi_version().decode() if load() else None


def status():
    """One line for a GUI / log: which C++ library is loaded, or why not."""
    if load():
        return f"C++ engine {cpp_version()}, C API V1.2 ({_lib_path})"
    return f"C++ engine not available: {_lib_error}"


def resolve(engine="auto"):
    """The engine that will actually run: 'cpp' or 'python'."""
    engine = (engine or "auto").lower()
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, not {engine!r}")
    if engine == "python":
        return "python"
    if load():
        return "cpp"
    if engine == "cpp" and "fallback" not in _warned:
        _warned.add("fallback")
        warnings.warn("hirfi_gr: C++ engine requested but " + status() + " - using the Python engine")
    return "python"


# ------------------------------------------------------------------------------------------------ choice texts
# Measured on this project's Windows laptop (8 threads, other work running), 7 June 2024 file (1305 + 1304 spectra
# x 256 channels), whole file flowgraph source -> cleaner -> sink, both streams. Same flags from all three.
SPEEDS = [("cpp", "C++ engine (hi_rfi_clean.dll via ctypes)", 10.9),
          ("python", "Python engine (NumPy)", 13.9),
          ("native", "Native C++ GNU Radio block (gr-hirfi)", 12.9)]

SPEED_NOTE = ("Whole 7 June 2024 file through the file flowgraph (both streams): C++ engine 10.9 s, native C++ block "
              "12.9 s, Python engine 13.9 s. All three give identical flags. The native block is NOT faster: it is "
              "multi-threaded (22.9 s on one thread), but its Visual Studio build runs the network about half as fast "
              "per thread as the clang-built hi_rfi_clean.dll, and much of the time is outside the network.")

NATIVE_WARNING = (
    "The native C++ block needs extra pieces that the other two engines do not:\n\n"
    "\u2022 The ready-built native\\ folder of this package (gnuradio-hirfi.dll and the gnuradio.hirfi Python module). "
    "It is built for 64-bit Windows and radioconda's GNU Radio 3.10.12 only; another GNU Radio version needs a rebuild.\n"
    "\u2022 The OpenMP runtime vcomp140.dll (radioconda already has it).\n"
    "\u2022 To rebuild it (gr-hirfi\\build_windows.bat): Visual Studio 2022 or its free Build Tools with \"Desktop "
    "development with C++\", CMake 3.16+, and about 15 MB of header files fetched into gr-hirfi\\deps: Boost 1.86 "
    "headers and CMake files (conda-forge) and pybind11 2.13.6. Radioconda itself is not changed.\n"
    "\u2022 The ezCol File Source and Sink blocks are still Python, so the example flowgraphs still need Python; "
    "C++-only (GRC \"C++\" output) flowgraphs are untested.\n\n"
    "Speed: " + SPEED_NOTE)


# ------------------------------------------------------------------------------------------------ native block
_native = None


def native_built():
    """True if the native block looks built (its module is on disk). Does NOT load it: the native block is loaded
    only when it is actually chosen."""
    import glob
    d = os.path.normpath(os.path.join(_HERE, "..", "native", "Lib", "site-packages", "gnuradio", "hirfi"))
    if _native:
        return True
    if glob.glob(os.path.join(d, "hirfi_python*")):
        return True
    import importlib.util
    try:
        return importlib.util.find_spec("gnuradio.hirfi") is not None
    except Exception:
        return False


def native_module():
    """gnuradio.hirfi (the native C++ block from gr-hirfi), or None if it is not built / cannot be imported.
    Looks in <package>/native/Lib/site-packages if it is not already on the Python path."""
    global _native
    if _native is not None:
        return _native or None
    _native = False
    try:
        import gnuradio
        d = os.path.normpath(os.path.join(_HERE, "..", "native", "Lib", "site-packages", "gnuradio"))
        if os.path.isdir(os.path.join(d, "hirfi")) and d not in gnuradio.__path__:
            gnuradio.__path__.append(d)
        from gnuradio import hirfi
        if hasattr(hirfi, "rfi_clean_native"):
            _native = hirfi
    except Exception:
        pass
    return _native or None


def native_block(vlen, sky_stream=True, threshold=-1.0, block_len=4096, context=32, window=21, bad_fraction=0.08,
                 protect="auto", strong=7.0, lat=float("nan"), lon=float("nan"), az=float("nan"), el=float("nan"),
                 fmin=float("nan"), fmax=float("nan"), az_offset=0.0, model=""):
    """A gnuradio.hirfi.rfi_clean_native block with the same arguments as hirfi_gr.rfi_clean (model: '' = the
    default model in models/, a name, or a file)."""
    from . import models
    m = native_module()
    if m is None:
        raise RuntimeError("the native C++ block (gnuradio.hirfi) is not built - see gr-hirfi/build_windows.bat")
    thr = -1.0 if threshold is None or threshold < 0 else float(threshold)
    return m.rfi_clean_native(int(vlen), bool(sky_stream), thr, int(block_len), int(context), int(window),
                              float(bad_fraction), str(protect or "off"), float(strong), lat, lon, az, el, fmin, fmax,
                              float(az_offset), models.bin_path(model))


# ------------------------------------------------------------------------------------------------ models
_BLOCKS = ["e1", "e2", "e3", "d2", "d1"]
_PARTS = ["c1.weight", "c1.bias", "b1.weight", "b1.bias", "b1.running_mean", "b1.running_var",
          "c2.weight", "c2.bias", "b2.weight", "b2.bias", "b2.running_mean", "b2.running_var"]


def _write_bin(weights, threshold, path):
    """The network weights the Python core is using, in the .bin form HiRfi::Cleaner::loadWeights reads
    (same layout as cpp/export_weights.py)."""
    names = [f"{b}.{p}" for b in _BLOCKS for p in _PARTS] + ["out.weight", "out.bias"]
    flat = np.concatenate([np.asarray(weights[n], np.float32).ravel() for n in names])
    widths = [weights[f"{b}.c1.weight"].shape[0] for b in ("e1", "e2", "e3")]
    inp = weights["e1.c1.weight"].shape[1]
    with open(path, "wb") as fh:
        fh.write(b"HIRF")
        fh.write(struct.pack("<6i", 1, inp, *widths, flat.size))
        fh.write(struct.pack("<f", threshold))
        fh.write(flat.astype("<f4").tobytes())


def _handle(model_key):
    """C handle for a model: a models.json name -> its .bin file (the same weights as its .npz); a model file ->
    the weights now active in the Python core; '' (no models folder) -> the weights compiled into the library."""
    if model_key in _handles:
        return _handles[model_key]
    from . import models
    m = models.info(model_key)
    if m and m.get("bin"):
        h = _lib.hirfi_create(m["bin"].encode("mbcs" if sys.platform.startswith("win") else "utf-8"))
        if not h:
            raise RuntimeError(f"the C++ engine could not load {m['bin']}")
        _handles[model_key] = h
        return h
    H = _core()
    P = H.load_weights()
    fd, path = tempfile.mkstemp(prefix="hirfi_model_", suffix=".bin")
    os.close(fd)
    try:
        _write_bin(P, H.DEFAULT_THRESHOLD, path)
        h = _lib.hirfi_create(path.encode("mbcs" if sys.platform.startswith("win") else "utf-8"))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if not h:
        raise RuntimeError("the C++ engine could not load this model's weights")
    _handles[model_key] = h
    return h


# ------------------------------------------------------------------------------------------------ cleaning
def _ptr(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def _nan(hdr, k):
    v = hdr.get(k) if hdr else None
    return float("nan") if v is None else float(v)


def hi_band_cpp(nt, nchan, protect, hdr=None, times=None, az_offset=0.0):
    """Hydrogen band from the C++ library (same rules as hi_rfi_clean.hi_band)."""
    hdr = dict(hdr or {})
    if "az" in hdr:
        hdr["az"] = float(hdr["az"]) + float(az_offset)
    band = np.zeros((nt, nchan), np.uint8)
    jd = None
    if times is not None and len(times) == nt:
        jd = np.ascontiguousarray(_core().iso_to_jd(times), np.float64)
    n = _lib.hirfi_hi_band(nt, nchan, str(protect).encode(), _nan(hdr, "lat"), _nan(hdr, "lon"), _nan(hdr, "az"),
                           _nan(hdr, "el"), _nan(hdr, "fmin"), _nan(hdr, "fmax"),
                           None if jd is None else _ptr(jd, ctypes.c_double), _ptr(band, ctypes.c_ubyte))
    if n < 0:
        raise ValueError(f"protect {protect}: not enough information in the header for this setting")
    return band.astype(bool)


def clean_stream(P, threshold=None, window=21, bad_fraction=0.08, sky_stream=True, protect="off", hdr=None,
                 times=None, az_offset=0.0, strong=None, edge=0, engine="auto", model_key=""):
    """Clean one stream of power spectra P (time, channel), exactly as hi_rfi_clean.process_file does.
    model_key: '' = the default model in models/models.json, a model name, or a .hirfi / .npz path; both engines
    use the same model.
    Returns dict: cleaned, mask, bad, prob, released (hydrogen flags given back), hi_protect (text), engine, model."""
    from . import models
    H = _core()
    model_key = models.activate(model_key)
    P = np.ascontiguousarray(P, np.float64)
    thr = H.DEFAULT_THRESHOLD if threshold is None or threshold < 0 else float(threshold)
    strong = H.STRONG_SIGMA if strong is None else float(strong)
    use_hi = sky_stream and str(protect or "off").lower() not in ("", "off", "none") and len(P) >= 8
    used = resolve(engine)
    out = dict(engine=used, released=0, hi_protect="off", model=model_key)
    if used == "cpp":
        T, F = P.shape
        band = None
        if use_hi:
            band = hi_band_cpp(T, F, protect, hdr, times, az_offset)
            out["hi_protect"] = f"{protect} (C++ band, {int(band.sum())} pixels)"
            if not band.any():
                band = None
        cleaned = np.empty_like(P)
        mask = np.empty((T, F), np.uint8)
        bad = np.empty(T, np.uint8)
        prob = np.empty((T, F), np.float32)
        h = _handle(model_key)
        args = (h, _ptr(P, ctypes.c_double), T, F, int(bool(sky_stream)), thr, int(window), float(bad_fraction),
                int(edge))
        tail = (_ptr(cleaned, ctypes.c_double), _ptr(mask, ctypes.c_ubyte), _ptr(bad, ctypes.c_ubyte),
                _ptr(prob, ctypes.c_float))
        rel = ctypes.c_int(0)
        b8 = None if band is None else np.ascontiguousarray(band, np.uint8)
        n = _lib.hirfi_clean_ex(*args, None if b8 is None else _ptr(b8, ctypes.c_ubyte), strong, *tail,
                                ctypes.byref(rel))
        out["released"] = int(rel.value)
        if n < 0:
            raise RuntimeError("the C++ engine failed on this block of spectra")
        out.update(cleaned=cleaned, mask=mask.astype(bool), bad=bad.astype(bool), prob=prob)
        return out
    cleaned, mask, prob, bad = H.clean_waterfall(P, thr, window, bad_fraction, edge, sky_stream=sky_stream)
    if use_hi:
        band, desc = H.hi_band(len(P), P.shape[1], protect, hdr=hdr, times=times, az_offset=az_offset)
        out["hi_protect"] = desc
        if band.any():
            n0 = int(mask.sum())
            g = H.gain_track(P)
            z, _ = H.zscore(P / g[:, None], window)
            mask = H.protect_hi(mask, z, band, bad, strong)
            out["released"] = n0 - int(mask.sum())
            cleaned = H.repair(P / g[:, None], mask, window) * g[:, None]
    out.update(cleaned=cleaned, mask=mask, bad=bad, prob=prob)
    return out


def process_file(path, outdir, threshold=None, window=21, drop_bad=False, bad_fraction=0.08, plots=True,
                 protect="auto", az_offset=0.0, strong=None, engine="auto", model_key=""):
    """Clean one ezCol file with the chosen engine; writes the same files as hi_rfi_clean.process_file
    (<name>_cleaned.txt, <name>_rfimask.npz, <name>_rfi.png). Returns the info dict (with 'engine')."""
    from . import models
    H = _core()
    model_key = models.activate(model_key)
    if resolve(engine) == "python":
        info = H.process_file(path, outdir, threshold, window, drop_bad, bad_fraction, plots,
                              protect=protect, az_offset=az_offset,
                              **({} if strong is None else {"strong": strong}))
        info["engine"], info["model"] = "python", model_key
        return info
    d = H.read_ezcol(path)
    hdr = H.parse_ezcol_header(d["header"])
    name = os.path.splitext(os.path.basename(path))[0]
    res, clean_volt, drop, info = {}, {}, set(), dict(file=os.path.basename(path), engine="cpp", model=model_key)
    for key in ("ant", "ref"):
        V = d[key]
        if len(V) == 0:
            continue
        P = V ** 2
        r = clean_stream(P, threshold, window, bad_fraction, key == "ant", protect if key == "ant" else "off", hdr,
                         d["t_" + key], az_offset, strong, engine="cpp", model_key=model_key)
        mask, bad = r["mask"], r["bad"]
        if key == "ant" and r["hi_protect"] != "off":
            info["hi_protect"] = r["hi_protect"]
            info["hi_flags_released"] = r["released"]
        res[key] = dict(mask=mask, prob=r["prob"], bad=bad, P=P, cleaned=r["cleaned"])
        clean_volt[key] = (np.sqrt(np.maximum(r["cleaned"], 0)), mask)
        if drop_bad:
            drop |= set(d[key + "_idx"][bad].tolist())
        info[f"{key}_spectra"] = len(V)
        info[f"{key}_flagged_pixel_pct"] = round(100 * mask[~bad].mean(), 4) if (~bad).any() else 100.0
        info[f"{key}_bad_spectra"] = int(bad.sum())
    os.makedirs(outdir, exist_ok=True)
    H.write_ezcol(os.path.join(outdir, name + "_cleaned.txt"), d, clean_volt, drop)
    np.savez_compressed(os.path.join(outdir, name + "_rfimask.npz"),
                        **{f"{k}_mask": v["mask"] for k, v in res.items()},
                        **{f"{k}_prob": v["prob"].astype(np.float16) for k, v in res.items()},
                        **{f"{k}_bad": v["bad"] for k, v in res.items()},
                        **{f"t_{k}": np.array(d["t_" + k]) for k in res})
    if plots:
        try:
            H._plot(res, os.path.join(outdir, name + "_rfi.png"), name, window)
        except Exception as ex:                                     # plotting is optional
            print("   (plot skipped:", ex, ")")
    return info
