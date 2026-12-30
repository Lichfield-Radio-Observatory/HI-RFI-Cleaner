"""V1.1_121226 - Write Python reference results for check_vs_python.exe.

Usage:  python make_reference.py EZCOL_FILE [more files]   ->  ref_<name>_<ant|ref>.bin

Each .bin: int32 T, int32 F, int32 sky, then T*F float64 power, T*F float32 prob, T*F uint8 mask,
T uint8 bad, T*F float64 cleaned (all little-endian), from hi_rfi_clean.py (the version in ..).
"""
import os, struct, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import hi_rfi_clean as H  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)

for path in sys.argv[1:]:
    d = H.read_ezcol(path)
    name = os.path.splitext(os.path.basename(path))[0]
    for key in ("ant", "ref"):
        if len(d[key]) == 0:
            continue
        P = d[key].astype(float) ** 2
        sky = key == "ant"
        cleaned, mask, prob, bad = H.clean_waterfall(P, sky_stream=sky)
        out = os.path.join(HERE, f"ref_{name}_{key}.bin")
        with open(out, "wb") as fh:
            fh.write(struct.pack("<3i", P.shape[0], P.shape[1], int(sky)))
            fh.write(P.astype("<f8").tobytes()); fh.write(prob.astype("<f4").tobytes())
            fh.write(mask.astype(np.uint8).tobytes()); fh.write(bad.astype(np.uint8).tobytes())
            fh.write(cleaned.astype("<f8").tobytes())
        print(out, P.shape, f"{mask.mean() * 100:.4f}% flagged")
