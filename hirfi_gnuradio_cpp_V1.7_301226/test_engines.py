"""test_engines.py V1.7_301226 - check that the C++ engine (hi_rfi_clean.dll / .so) and the Python engine give identical
results, the way the two example flowgraphs use them.

Run with GNU Radio's Python (radioconda), from this folder:
    C:\\ProgramData\\radioconda\\python.exe test_engines.py [ezCol files ...]
Without file names it uses the example flowgraphs' file (7 June 2024) and 4 January 2024 (bright hydrogen) from
D:\\LRO-H1-test-data\\data, if they exist.

For each file:
  1. direct      - for EVERY model in models/models.json, each stream cleaned by both engines: flags, bad spectra, hydrogen flags released, repaired values
  2. file graph  - as examples/hirfi_clean_file.grc (source -> rfi_clean, block 4096 -> sink, both streams):
                   the two cleaned ezCol files must be byte-for-byte identical
  3. live graph  - as examples/hirfi_live_demo.grc (antenna stream, rfi_clean in overlapping blocks of 256):
                   the flag streams must be identical
(2 and 3 use the default model.) If the native C++ block (gr-hirfi) is built, 2 and 3 are also run with it, and it
must match the Python engine in the same way.
Prints PASS (exit 0) or FAIL (exit 1).
"""
import os
import sys
import tempfile
import time
import filecmp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hirfi_gr  # noqa: E402
from hirfi_gr import core as H, engine as E, models as M  # noqa: E402

DATA = r"D:\LRO-H1-test-data\data"
DEFAULT = ["LRO-H1(Ptarmigan)_ezCol_SAWB_240607_00_El_70-3_Az_163.txt",
           "LRO-H1(Ptarmigan)_ezCol_SAWB_240104_15_El_73-0_Az_17.txt"]


def direct(path, model=""):
    d = H.read_ezcol(path)
    hdr = H.parse_ezcol_header(d["header"])
    ok = True
    for k in ("ant", "ref"):
        if len(d[k]) == 0:
            continue
        P = d[k] ** 2
        r, t = {}, {}
        for e in ("cpp", "python"):
            t0 = time.time()
            r[e] = E.clean_stream(P, None, 21, 0.08, k == "ant", "auto" if k == "ant" else "off", hdr, d["t_" + k],
                                  0.0, engine=e, model_key=model)
            t[e] = time.time() - t0
        a, b = r["cpp"], r["python"]
        nd = int((a["mask"] != b["mask"]).sum())
        bd = int((a["bad"] != b["bad"]).sum())
        same = a["mask"] == b["mask"]
        dc = float(np.max(np.abs(a["cleaned"] - b["cleaned"])[same] / np.maximum(np.abs(b["cleaned"][same]), 1e-30)))
        dp = float(np.abs(a["prob"] - b["prob"]).max())
        good = nd == 0 and bd == 0 and a["released"] == b["released"] and dc < 1e-9
        ok &= good
        print(f"  direct {k} [{model or 'default'}]: {P.shape[0]}x{P.shape[1]}  flags C++ {int(a['mask'].sum())} / Python {int(b['mask'].sum())}"
              f"  differing flags {nd}  bad-spectrum diffs {bd}  HI released {a['released']} / {b['released']}"
              f"  max rel. repaired diff {dc:.1e}  max |dprob| {dp:.1e}  time C++ {t['cpp']:.1f}s Python {t['python']:.1f}s"
              f"  {'OK' if good else 'DIFFERENT'}")
    return ok


def _cleaner(n, sky, block_len, protect, engine):
    if engine == "native":
        return E.native_block(n, sky, -1, block_len, 32, 21, 0.08, protect, 7.0)
    return hirfi_gr.rfi_clean(n, sky, -1, block_len, 32, 21, 0.08, protect, 7.0, engine=engine)


def _used(cl, engine):
    return "native" if engine == "native" else cl.engine_in_use()


def file_graph(path, out, engine):
    """examples/hirfi_clean_file.grc, built in Python."""
    from gnuradio import gr
    d = H.read_ezcol(path)
    tb = gr.top_block()
    keep, cls = [], []
    for k in ("ant", "ref"):
        if len(d[k]) == 0:
            continue
        src = hirfi_gr.ezcol_source(path, k, d["nchan"], "power")
        cl = _cleaner(d["nchan"], k == "ant", 4096, "auto" if k == "ant" else "off", engine)
        sk = hirfi_gr.ezcol_sink(out, path, k, d["nchan"], False, 0.08)
        tb.connect(src, cl)
        tb.connect((cl, 0), (sk, 0))
        tb.connect((cl, 1), (sk, 1))
        keep += [src, cl, sk]
        cls.append(cl)
    tb.run()
    return {_used(c, engine) for c in cls}


def live_graph(path, engine, block_len=256):
    """examples/hirfi_live_demo.grc without the Qt displays (and without the throttle): antenna stream."""
    from gnuradio import gr, blocks
    d = H.read_ezcol(path)
    n = d["nchan"]
    tb = gr.top_block()
    src = hirfi_gr.ezcol_source(path, "ant", n, "power")
    cl = _cleaner(n, True, block_len, "auto", engine)
    s0, s1 = blocks.vector_sink_f(n), blocks.vector_sink_f(n)
    tb.connect(src, cl)
    tb.connect((cl, 0), s0)
    tb.connect((cl, 1), s1)
    tb.run()
    return np.array(s0.data()).reshape(-1, n), np.array(s1.data()).reshape(-1, n), _used(cl, engine)


def main():
    files = sys.argv[1:] or [os.path.join(DATA, f) for f in DEFAULT if os.path.exists(os.path.join(DATA, f))]
    if not files:
        print("No ezCol files given and the default test files were not found.")
        return 2
    print("hirfi_gr", hirfi_gr.__version__, "|", E.status())
    print("models:", ", ".join(M.names()) or "none", "| default:", M.default_name() or "built-in")
    nm = E.native_module()
    print("native C++ block:", nm.__file__ if nm else "not built")
    if not E.available():
        print("FAIL: the C++ engine is not available, so there is nothing to compare.")
        return 1
    ok = True
    tmp = tempfile.mkdtemp(prefix="hirfi_test_")
    for path in files:
        print(os.path.basename(path))
        for name in M.names() or [""]:
            ok &= direct(path, name)
        if not hirfi_gr.HAVE_GR:
            print("  (GNU Radio not found: flowgraph tests skipped)")
            continue
        engines = ["cpp", "python"] + (["native"] if E.native_module() else [])
        outs = {}
        for e in engines:
            outs[e] = os.path.join(tmp, f"{e}_{os.path.basename(path)}")
            t0 = time.time()
            used = file_graph(path, outs[e], e)
            print(f"  file graph, engine {e}: ran {sorted(used)} in {time.time() - t0:.1f}s")
            ok &= used == {e}
        for e in engines:
            if e == "python":
                continue
            same = filecmp.cmp(outs[e], outs["python"], shallow=False)
            ok &= same
            print(f"  file graph: cleaned file {e} vs python {'byte-for-byte identical' if same else 'DIFFERENT'}")
        r = {e: live_graph(path, e) for e in engines}
        c1, m1, _ = r["python"]
        for e in engines:
            if e == "python":
                continue
            c0, m0, u0 = r[e]
            nd = int((m0 != m1).sum()) if m0.shape == m1.shape else -1
            dc = float(np.max(np.abs(c0 - c1) / np.maximum(np.abs(c1), 1e-30))) if c0.shape == c1.shape else float("inf")
            good = nd == 0 and u0 == e and dc < 1e-6
            ok &= good
            print(f"  live graph (block 256), {e} vs python: {len(m0)} spectra, flags {int(m0.sum())} / {int(m1.sum())}, "
                  f"differing flags {nd}, max rel. cleaned diff {dc:.1e} (float32 stream)  {'OK' if good else 'DIFFERENT'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
