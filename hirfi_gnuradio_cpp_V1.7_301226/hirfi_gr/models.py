"""hirfi_gr/models.py V1.7_301226 - the trained networks shipped with hirfi_gr, kept in ONE place (<package>/models)
for both engines.

models/models.json lists the models and names the default. Each model folder holds
    rfi_unet_weights.npz   the weights + calibrated threshold, read by the Python engine
    rfi_unet_weights.bin   the same weights for the C++ engine (made by cpp/export_weights.py)

A model can be chosen by
    ''                 the default in models.json
    a name             e.g. 'LRO-H1_V1.1' (see names())
    a file path        a .hirfi model (HI RFI Cleaner GUI) or a weights .npz; the C++ engine gets its weights
                       from the Python side when cleaning starts

To add a model: make a new folder with the two files (python cpp/export_weights.py <weights.npz> writes the .bin),
add an entry to models.json, and set "default" to its name if it should be used when nothing is chosen.
"""
import json
import os
import threading

VERSION = "V1.7_301226"

_HERE = os.path.dirname(os.path.abspath(__file__))
_lock = threading.Lock()
_active = None           # key of the model now loaded in the Python core


def models_dir():
    env = os.environ.get("HIRFI_MODELS_DIR")
    for d in ([env] if env else []) + [os.path.join(_HERE, "..", "models")]:
        if d and os.path.isfile(os.path.join(d, "models.json")):
            return os.path.normpath(d)
    return None


def registry():
    d = models_dir()
    if not d:
        return {"default": "", "models": []}
    with open(os.path.join(d, "models.json"), encoding="utf-8") as fh:
        return json.load(fh)


def names():
    return [m["name"] for m in registry().get("models", [])]


def default_name():
    return registry().get("default", "")


def info(name):
    """The models.json entry of a model, with full paths to its files (npz, bin) added."""
    for m in registry().get("models", []):
        if m["name"] == name:
            m = dict(m)
            folder = os.path.join(models_dir(), m.get("folder", name))
            m["npz"] = os.path.join(folder, m.get("npz_file", "rfi_unet_weights.npz"))
            b = os.path.join(folder, m.get("bin_file", "rfi_unet_weights.bin"))
            m["bin"] = b if os.path.isfile(b) else None
            return m
    return None


def resolve(spec=""):
    """-> (key, entry-or-None). key is the model name, or the file path for a model file."""
    spec = (spec or "").strip()
    if not spec:
        spec = default_name()
        if not spec:
            return "", None                       # no models folder: weights next to hi_rfi_clean.py
    m = info(spec)
    if m:
        return m["name"], m
    if os.path.isfile(spec):
        return os.path.abspath(spec), None
    raise FileNotFoundError(f"model {spec!r}: not in models.json ({', '.join(names()) or 'none'}) and not a file")


def activate(spec=""):
    """Load this model into the Python core (once) and return its key, which the C++ engine uses to load the
    same model (engine.clean_stream(..., model_key=key))."""
    global _active
    from . import core as H
    key, m = resolve(spec)
    with _lock:
        if key != _active:
            if m:
                H.use_model_file(m["npz"])
            elif key:
                H.use_model_file(key)
            else:
                H.load_weights()
            _active = key
        H.load_weights()
    return key


def bin_path(spec=""):
    """The C++ weights file (.bin) for a model, for the native block gnuradio.hirfi.rfi_clean_native:
    '' = default model, a name from models.json, a .bin file, or a .hirfi / .npz file (converted to a temporary .bin).
    Returns '' (= the weights compiled into the block) when there is no models folder."""
    spec = (spec or "").strip()
    if spec.lower().endswith(".bin") and os.path.isfile(spec):
        return os.path.abspath(spec)
    key, m = resolve(spec)
    if m and m.get("bin"):
        return m["bin"]
    if not key:
        return ""
    activate(spec)                                  # a model file: write the weights it holds as a .bin
    import tempfile
    from . import core as H, engine as E
    fd, path = tempfile.mkstemp(prefix="hirfi_model_", suffix=".bin")
    os.close(fd)
    E._write_bin(H.load_weights(), H.DEFAULT_THRESHOLD, path)
    return path


def describe(spec=""):
    key, m = resolve(spec)
    if m:
        return f"{m.get('label', m['name'])}: trained on {m.get('trained_on', '?')}"
    return f"model file {key}" if key else "built-in weights"
