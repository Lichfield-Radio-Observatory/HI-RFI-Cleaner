"""Build the single-file hline_rfi.py: the template + the core functions of hi_rfi_clean.py (copied
unchanged, so the algorithm is identical to the tested tool) + the network weights of a model.

Usage: python build_hline_rfi.py [model.hirfi]     (default: ../hi_rfi_clean/models/LRO-H1_default.hirfi)
"""
import ast, base64, io, os, sys, textwrap, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "..", "hi_rfi_clean", "hi_rfi_clean.py")
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "hi_rfi_clean", "models", "LRO-H1_default.hirfi")
FUNCS = ["read_ezcol", "write_ezcol", "sky_model", "zscore", "freq_residual", "net_input", "_conv", "_bn_relu",
         "_block", "_pool", "_up", "unet_prob", "classical_flags", "detect", "make_mask", "clean_waterfall",
         "gain_track", "repair", "_plot", "parse_ezcol_header", "iso_to_jd", "_precess_to_j2000",
         "radec_to_galactic", "sky_position", "_sun_vector", "vlsr_correction", "hi_velocity_window", "_parse_range",
         "hi_band", "protect_hi", "find_gaps", "fill_gaps", "jd_to_iso", "write_ezcol_with_inserts"]
VERSION = "V1.1_121226"

src = open(CORE, encoding="utf8").read()
tree = ast.parse(src)
found = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
missing = [f for f in FUNCS if f not in found]
if missing:
    sys.exit(f"core functions not found: {missing}")
core = "\n\n\n".join(found[f] for f in FUNCS)
with zipfile.ZipFile(MODEL) as z:
    w = dict(np.load(io.BytesIO(z.read("weights.npz"))))
b = io.BytesIO(); np.savez_compressed(b, **w)
blob = "\n".join(textwrap.wrap(base64.b64encode(b.getvalue()).decode(), 100))
t = open(os.path.join(HERE, "hline_rfi_template.py"), encoding="utf8").read()
out = t.replace("# @@CORE@@", core).replace('"@@WEIGHTS@@"', '"""\n' + blob + '\n"""').replace("@@VERSION@@", VERSION)
open(os.path.join(HERE, "hline_rfi.py"), "w", encoding="utf8", newline="\n").write(out)
print("wrote hline_rfi.py", round(len(out) / 1e3), "kB, threshold", float(w.get("threshold", np.nan)))
