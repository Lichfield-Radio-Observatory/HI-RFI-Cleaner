"""hline_rfi.py - stand-alone neural-network RFI removal for hydrogen-line (21 cm) data.

One file, no other files needed (the trained network is built in). Needs numpy and scipy;
matplotlib for the optional pictures; astropy only for FITS files.

Works on any series of spectra taken one after another (a drift scan, a tracking run, a
waterfall), in these formats:

  * ezCol files (Easy Radio Astronomy): antenna and reference streams, kept byte-for-byte except
    the cleaned values
  * text / CSV tables, one spectrum per row (optionally with time columns first), or one spectrum
    per column with --spectra-in-columns
  * a folder of single-spectrum files (frequency, power columns - e.g. one file per integration):
    the files are stacked in name order and cleaned together
  * NumPy .npy / .npz arrays, shape (time, channel) or (time, n, channel)
  * FITS images (time x channel) and FITS tables with one spectrum per row

Usage:
  python hline_rfi.py INPUT [INPUT ...] -o OUTPUT_FOLDER [options]

  --units auto|power|voltage|db   what the numbers are (auto: voltage for ezCol, power otherwise)
  --reference                    the data are a reference / cold-load stream (no hydrogen protection)
  --threshold P                  network probability needed to flag (default: calibrated, ~0.8)
  --blank                        write NaN for flagged values instead of repaired values
  --spectra-in-columns           text tables: each column is a spectrum
  --label-cols N                 text tables: number of leading non-spectrum columns (time, etc.)
  --value-col N                  single-spectrum files: which column holds the power (default 1 = second)
  --model FILE                   use another trained network (.hirfi from the HI RFI Cleaner GUI, or .npz)
  --no-plots                     don't draw before/after pictures

Hydrogen-line protection (sky data): inside the band where Galactic HI can be, only strong flags are kept
(bright HI changes as the sky drifts past and can look like interference to the network):
  --protect auto|off|channels:a:b|freq:f1:f2|velocity:v1:v2
                                 auto (default): ezCol files - the HI window of every spectrum from the header
                                 (site, pointing, frequencies); other data - -180..+180 km/s if the channel
                                 frequencies are known (--freq-range, a frequency column, FITS WCS), else off
  --strong S                     flags inside the band are kept only above S sigma (default 7)
  --freq-range F1:F2             frequency of the first and last channel, MHz (tables and arrays)
  --az-offset DEG                pointing correction added to the ezCol header azimuth

Missing data (estimated only where that is reasonable; every estimate is listed in <name>_estimated.json):
  --fill-gaps N                  estimate spectra missing in time gaps of up to N spectra (needs time stamps:
                                 ezCol, or a time column in a table); longer gaps are reported, not filled
  --extend N                     also extrapolate N spectra before the first and after the last
  --fill-noise                   give estimated spectra noise like their neighbours (default: smooth)
  --fill-missing                 estimate missing values (NaN / blank) instead of leaving them missing

From Python:
  import hline_rfi
  cleaned, mask, info = hline_rfi.clean_array(data, units="power")   # data: (time, channel)

Outputs per input: <name>_cleaned.<same format>, <name>_rfimask.npz (flags, probability, bad
spectra), <name>_rfi.png, and rfi_summary.csv for the run.

The network was trained on LRO-H1 data (256 channels of 9.4 kHz, ~1 spectrum per 10 s). It is
convolutional, so it runs on any channel count and time step, but on very different data check
the pictures; the HI RFI Cleaner GUI can teach it your instrument's interference.
"""
import argparse
import base64
import csv
import glob
import io
import os
import re
import sys
import warnings
import zipfile

import numpy as np
from scipy.ndimage import median_filter, binary_dilation

warnings.simplefilter("ignore", RuntimeWarning)
__version__ = "@@VERSION@@"
DEFAULT_THRESHOLD = 0.5
SPIKE_SIGMA = 7.0
STEADY_PERSIST = 0.8
MIN_SPECTRA = 8
F_HI = 1420.405751768          # MHz
C_KMS = 299792.458
STRONG_SIGMA = 7.0
LSR_APEX = (270.95939, 30.00467)
_P = None

# =====================================================================================================
# Core algorithm - copied unchanged from hi_rfi_clean.py by build_hline_rfi.py
# =====================================================================================================
# @@CORE@@


# =====================================================================================================
# Built-in network weights (LRO-H1 default model) and model loading
# =====================================================================================================
_WEIGHTS_B64 = (
"@@WEIGHTS@@"
)


def _set(raw):
    global _P, DEFAULT_THRESHOLD
    raw = dict(raw)
    if "threshold" in raw:
        DEFAULT_THRESHOLD = float(raw.pop("threshold"))
    _P = {k: np.asarray(v, np.float32) for k, v in raw.items() if "num_batches" not in k}


def load_weights(path=None):
    """Network weights: the built-in ones, or a .hirfi model file / weights .npz if a path is given."""
    if path:
        if zipfile.is_zipfile(path) and not path.lower().endswith(".npz"):
            with zipfile.ZipFile(path) as z:
                _set(np.load(io.BytesIO(z.read("weights.npz"))))
        else:
            _set(np.load(path))
    elif _P is None:
        _set(np.load(io.BytesIO(base64.b64decode("".join(_WEIGHTS_B64.split())))))
    return _P


# =====================================================================================================
# General cleaning of an array
# =====================================================================================================
def to_power(V, units):
    if units == "voltage":
        return np.asarray(V, float) ** 2
    if units == "db":
        return 10.0 ** (np.asarray(V, float) / 10.0)
    return np.asarray(V, float)


def from_power(P, units, like=None):
    if units == "voltage":
        out = np.sqrt(np.maximum(P, 0))
        if like is not None:                      # keep the sign of the original values
            out = np.where(np.asarray(like) < 0, -out, out)
        return out
    if units == "db":
        return 10.0 * np.log10(np.maximum(P, 1e-300))
    return P


def clean_array(data, units="power", sky=True, threshold=None, window=21, bad_fraction=0.08, blank=False, band=None,
                strong=STRONG_SIGMA, fill_missing=False):
    """Clean a (time, channel) array of spectra in time order.
    units: 'power' (linear), 'voltage' (RMS voltage, power = v^2) or 'db'.
    sky: True for sky / antenna data (narrow hydrogen features are protected), False for reference.
    band: optional (time, channel) boolean array, True where Galactic HI may be (see hi_band): inside it only flags
          stronger than `strong` sigma are kept (sky data only).
    fill_missing: estimate missing (NaN) values from their neighbours instead of leaving them missing.
    Returns (cleaned array in the same units, flag mask, info dict with 'prob', 'bad', 'flagged_pct').
    A 3-D array (time, n, channel) is cleaned one slice at a time."""
    V = np.asarray(data, float)
    if V.ndim == 3:
        outs = [clean_array(V[:, i], units, sky, threshold, window, bad_fraction, blank, band, strong, fill_missing)
                for i in range(V.shape[1])]
        info = dict(prob=np.stack([o[2]["prob"] for o in outs], 1), bad=np.stack([o[2]["bad"] for o in outs], 1),
                    notes=sorted({n for o in outs for n in o[2]["notes"]}),
                    hi_flags_released=sum(o[2].get("hi_flags_released", 0) for o in outs))
        mask = np.stack([o[1] for o in outs], 1)
        info["flagged_pct"] = float(mask.mean() * 100)
        return np.stack([o[0] for o in outs], 1), mask, info
    if V.ndim != 2:
        raise ValueError(f"expected a (time, channel) array, got shape {V.shape}")
    T, Fn = V.shape
    notes = []
    if T < MIN_SPECTRA or Fn < 16:
        notes.append(f"too small to clean ({T} spectra x {Fn} channels; need >= {MIN_SPECTRA} x 16)")
        return V.copy(), np.zeros(V.shape, bool), dict(prob=np.zeros(V.shape, np.float32), bad=np.zeros(T, bool),
                                                       flagged_pct=0.0, notes=notes)
    if T < 64:
        notes.append(f"only {T} spectra: works best with 64 or more")
    load_weights()
    missing = ~np.isfinite(V)
    if missing.any():                             # fill gaps for the analysis; they stay missing in the output
        notes.append(f"{int(missing.sum())} missing values")
        col = np.nanmedian(np.where(missing, np.nan, V), axis=0)
        V = np.where(missing, np.where(np.isfinite(col), col, 0.0)[None, :], V)
    P = to_power(V, units)
    off = 0.0
    if not (P > 0).all():                         # baseline-subtracted / calibrated data: shift to positive
        off = -float(P.min()) + max(float(np.median(np.abs(P))), 1e-12)
        notes.append("data contain zero or negative values: shifted by a constant for the analysis")
    Pp = P + off
    cl, mask, prob, bad = clean_waterfall(Pp, threshold, window, bad_fraction, sky_stream=sky)
    released = 0
    redo = False
    g = gain_track(Pp)
    if sky and band is not None and np.shape(band) == mask.shape and np.any(band):
        z, _ = zscore(Pp / g[:, None], window)
        n0 = int(mask.sum())
        mask = protect_hi(mask, z, np.asarray(band, bool), bad, strong)
        released = n0 - int(mask.sum())
        redo = released > 0
    fillm = missing & bool(fill_missing)
    if fillm.any():
        notes.append(f"{int(fillm.sum())} missing values estimated from their neighbours")
        redo = True
    if redo:
        cl = repair(Pp / g[:, None], mask | fillm, window) * g[:, None]
    out = from_power(cl - off, units, like=V)
    out = np.where(mask | fillm, out, V)          # unflagged values exactly as given
    repaired = out.copy()
    if blank:
        out = np.where(mask, np.nan, out)
    out[missing & ~fillm] = np.nan
    return out, mask, dict(prob=prob, bad=bad, flagged_pct=float(mask.mean() * 100), notes=notes,
                           power=Pp, repaired_power=to_power(repaired, units) + off, hi_flags_released=released,
                           repaired=repaired)


# =====================================================================================================
# Text tables and single-spectrum files
# =====================================================================================================
_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(nan|inf)$", re.I)


def _isnum(t):
    return bool(_NUM.match(t.strip()))


def _delimiter(lines):
    sample = [l for l in lines[:400] if l.strip() and not l.lstrip().startswith(("#", "%", "!", ";"))]
    for d in (",", "\t", ";"):
        if sum(d in l for l in sample) > 0.8 * max(len(sample), 1):
            return d
    return None


def _tokens(line, delim):
    """Split a line into tokens, remembering where each sits so it can be replaced in place."""
    if delim is None:
        parts = re.split(r"(\s+)", line)
        return parts, [i for i, p in enumerate(parts) if p and not p.isspace()]
    parts = line.split(delim)
    return parts, list(range(len(parts)))


def _join(parts, delim):
    return "".join(parts) if delim is None else delim.join(parts)


def _fmt_like(orig, val):
    s = orig.strip()
    if not np.isfinite(val):
        return orig.replace(s, "nan")
    m = re.match(r"^[+-]?\d*\.?(\d*)[eE]", s)
    if m:
        new = f"{val:.{max(len(m.group(1)), 6)}e}"
    elif "." in s:
        d = len(s.split(".")[1])
        new = f"{val:.{d}f}"
        if abs(val) > 0 and float(new) == 0:
            new = f"{val:.9g}"
    else:
        new = f"{val:.9g}"
    return orig.replace(s, new)


def _strict_mono(x):
    d = np.diff(x)
    return len(x) > 2 and (np.all(d > 0) or np.all(d < 0))


def read_table(path, spectra_in_columns=False, label_cols=None, value_col=1):
    """Parse a text table. Returns dict(kind='table'|'spectrum', ...)."""
    with open(path, "r", errors="replace") as fh:
        lines = fh.read().splitlines()
    delim = _delimiter(lines)
    rows = []                                     # (line index, parts, token indices, leading labels)
    for i, l in enumerate(lines):
        if not l.strip() or l.lstrip().startswith(("#", "%", "!")):
            continue
        parts, idx = _tokens(l, delim)
        toks = [parts[j].strip() for j in idx]
        while toks and toks[-1] == "":            # trailing delimiter
            toks.pop(); idx = idx[:-1]
        lead = 0
        while lead < len(toks) and not _isnum(toks[lead]):
            lead += 1
        if len(toks) - lead >= 2 and all(_isnum(t) for t in toks[lead:]):
            rows.append((i, parts, idx, lead))
    if not rows:
        raise ValueError("no numeric rows found")
    widths = {}
    for r in rows:
        k = (len(r[2]) - r[3], r[3]); widths[k] = widths.get(k, 0) + 1
    (nnum, lead), _ = max(widths.items(), key=lambda kv: kv[1])
    rows = [r for r in rows if len(r[2]) - r[3] == nnum and r[3] == lead]
    A = np.array([[float(r[1][r[2][lead + j]].strip()) for j in range(nnum)] for r in rows])
    base = dict(path=path, lines=lines, delim=delim, rows=rows, lead=lead, A=A)
    if nnum <= 7 and len(rows) >= 16 and not spectra_in_columns:
        vc = value_col if value_col < nnum else nnum - 1
        return dict(base, kind="spectrum", values=A[:, vc], cols=[lead + vc], x=A[:, 0])
    if spectra_in_columns:
        k = 1 if label_cols is None and _strict_mono(A[:, 0]) else (label_cols or 0)
        return dict(base, kind="table", values=A[:, k:].T, cols=list(range(lead + k, lead + nnum)), transposed=True,
                    labels=k)
    if label_cols is None:                        # numeric time columns first? (strictly monotonic)
        k = 0
        while k < min(2, nnum - 8) and _strict_mono(A[:, k]):
            k += 1
    else:
        k = label_cols
    return dict(base, kind="table", values=A[:, k:], cols=list(range(lead + k, lead + nnum)), transposed=False, labels=k)


def table_times(t):
    """Time stamps of a (non-transposed) table, for filling gaps: the first numeric label column, or a leading
    date/time text column. Returns (times as float, kind 'num'|'iso') or (None, None)."""
    if t["kind"] != "table" or t.get("transposed"):
        return None, None
    if t.get("labels", 0) >= 1 and _strict_mono(t["A"][:, 0]):
        return t["A"][:, 0].astype(float), "num"
    if t["lead"] >= 1:
        try:
            first = [r[1][r[2][0]].strip() for r in t["rows"]]
            tt = np.array([x.replace("Z", "") for x in first], dtype="datetime64[ms]")
            sec = (tt - tt[0]).astype("timedelta64[ms]").astype(float) / 1e3
            if _strict_mono(sec):
                t["_t0"] = tt[0]
                return sec, "iso"
        except Exception:
            pass
    return None, None


def write_table(t, path, newvals, changed, inserts=None):
    """Write a parsed table / spectrum file with only the changed numbers replaced.
    inserts: estimated rows [(time, values)] for a table with time stamps (see table_times)."""
    lines = list(t["lines"])
    vals = newvals.T if t.get("transposed") else newvals
    chg = changed.T if t.get("transposed") else changed
    if t["kind"] == "spectrum":
        vals, chg = vals[:, None], chg[:, None]
    for ri, (i, parts, idx, lead) in enumerate(t["rows"]):
        if not chg[ri].any():
            continue
        parts = list(parts)
        for cj, col in enumerate(t["cols"]):
            if chg[ri, cj]:
                parts[idx[col]] = _fmt_like(parts[idx[col]], float(vals[ri, cj]))
        lines[i] = _join(parts, t["delim"])
    if inserts:
        tt, kind = table_times(t)
        after = {}
        for tv, vals in sorted(inserts, key=lambda x: x[0]):
            ri = int(np.searchsorted(tt, tv, side="right")) - 1          # row it follows (-1: before the first)
            i, parts, idx, lead = t["rows"][max(ri, 0)]
            parts = list(parts)
            if kind == "num":
                A = t["A"]
                for c in range(t.get("labels", 0)):                       # every numeric label column, linearly
                    col = A[:, c]
                    if _strict_mono(col):
                        k0 = min(max(ri, 0), len(tt) - 2)
                        v = col[k0] + (col[k0 + 1] - col[k0]) * (tv - tt[k0]) / (tt[k0 + 1] - tt[k0])
                        parts[idx[lead + c]] = _fmt_like(parts[idx[lead + c]], float(v))
            else:
                ts = str(t["_t0"] + np.timedelta64(int(round(tv * 1e3)), "ms"))
                old = parts[idx[0]].strip()
                ts = ts[:len(old)] if len(old) >= 19 else ts[:19]
                parts[idx[0]] = parts[idx[0]].replace(old, ts)
            for cj, col in enumerate(t["cols"]):
                parts[idx[col]] = _fmt_like(parts[idx[col]], float(vals[cj]))
            after.setdefault(t["rows"][ri][0] if ri >= 0 else -1, []).append(_join(parts, t["delim"]))
        out = []
        first = t["rows"][0][0]
        for i, l in enumerate(lines):
            if i == first:
                out += after.get(-1, [])
            out.append(l)
            out += after.get(i, [])
        lines = out
    with open(path, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


# =====================================================================================================
# File handling
# =====================================================================================================
def _is_ezcol(path):
    try:
        with open(path, "r", errors="replace") as fh:
            head = [fh.readline() for _ in range(40)]
    except OSError:
        return False
    if any(l.startswith("from ezCol") for l in head):
        return True
    return sum(bool(re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\S*\s+\S+(\s+\S+){7,}", l)) for l in head) >= 3


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


class Job:
    """One thing to clean: a set of named streams plus a function that writes the result.
    band: {label: (time, channel) HI band}; times: {label: time stamps (any unit, increasing)}."""
    def __init__(self, name, streams, write, band=None, times=None, protect_note=""):
        self.name, self.streams, self.write = name, streams, write      # streams: [(label, V, units, sky)]
        self.band, self.times, self.protect_note = band or {}, times or {}, protect_note


def _freqs_from_args(a, n):
    r = _parse_range(getattr(a, "freq_range", None))
    return None if r is None else np.linspace(r[0], r[1], n)


def _to_mhz(x):
    """A frequency axis in Hz, kHz, MHz or GHz -> MHz (None if it does not look like one near 1420 MHz)."""
    x = np.asarray(x, float)
    for scale in (1e-6, 1e-3, 1.0, 1e3):
        f = x * scale
        if 1300 < np.median(f) < 1550:
            return f
    return None


def _band_for(a, V, freqs=None, hdr=None, times=None):
    if a.reference:
        return None, ""
    shape = np.shape(V)
    try:
        band, desc = hi_band(shape[0], shape[-1], a.protect, freqs=freqs, hdr=hdr, times=times,
                             az_offset=a.az_offset)
    except ValueError as e:
        print("    note:", e)
        return None, f"off ({e})"
    return (band if band.any() else None), desc


def jobs_for(path, a):
    """Turn an input path into cleaning jobs."""
    ext = os.path.splitext(path)[1].lower()
    units = lambda default: default if a.units == "auto" else a.units
    if ext == ".npy":
        V = np.load(path)
        def w(out, masks, extra):
            np.save(os.path.join(a.out, job.name + "_cleaned.npy"), out[0].astype(V.dtype if V.dtype.kind == "f" else float))
        b, desc = _band_for(a, V, _freqs_from_args(a, V.shape[-1]))
        job = Job(_stem(path), [("data", V, units("power"), not a.reference)], w, {"data": b}, protect_note=desc)
        return [job]
    if ext == ".npz":
        z = dict(np.load(path))
        keys = [k for k, v in z.items() if v.ndim in (2, 3) and v.shape[0] >= MIN_SPECTRA and v.shape[-1] >= 16
                and v.dtype.kind in "fiu"]
        if not keys:
            raise ValueError("no (time, channel) arrays in this .npz")
        def w(out, masks, extra):
            zz = dict(z)
            for k, o in zip(keys, out):
                zz[k] = o.astype(z[k].dtype if z[k].dtype.kind == "f" else float)
            np.savez_compressed(os.path.join(a.out, job.name + "_cleaned.npz"), **zz)
        bands = {}
        for k in keys:
            bands[k], desc = _band_for(a, z[k], _freqs_from_args(a, z[k].shape[-1]))
        job = Job(_stem(path), [(k, z[k], units("power"), not a.reference) for k in keys], w, bands, protect_note=desc)
        return [job]
    if ext in (".fits", ".fit", ".fts"):
        from astropy.io import fits
        hd = fits.open(path)
        streams, where, fits_freq = [], [], {}
        for h, hdu in enumerate(hd):
            if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU)) and hdu.data is not None and hdu.data.ndim in (2, 3):
                streams.append((f"hdu{h}", np.asarray(hdu.data, float), units("power"), not a.reference)); where.append((h, None))
                hh = hdu.header
                if "FREQ" in str(hh.get("CTYPE1", "")).upper() and "CDELT1" in hh:
                    n1 = hdu.data.shape[-1]
                    fr = (hh.get("CRVAL1", 0) + (np.arange(n1) + 1 - hh.get("CRPIX1", 1)) * hh["CDELT1"])
                    fits_freq[f"hdu{h}"] = _to_mhz(fr)
            elif isinstance(hdu, fits.BinTableHDU):
                for c in hdu.columns.names:
                    d = hdu.data[c]
                    if getattr(d, "ndim", 0) == 2 and d.shape[0] >= MIN_SPECTRA and d.shape[1] >= 16 and d.dtype.kind == "f":
                        streams.append((f"hdu{h}:{c}", np.asarray(d, float), units("power"), not a.reference)); where.append((h, c))
        if not streams:
            raise ValueError("no spectra found in this FITS file")
        def w(out, masks, extra):
            for (h, c), o, m in zip(where, out, masks):
                if c is None:
                    hd[h].data = o.astype(hd[h].data.dtype)
                else:
                    hd[h].data[c] = o.astype(hd[h].data[c].dtype)
                mh = fits.ImageHDU(m.astype(np.uint8), name="RFIMASK")
                mh.header["SRCHDU"] = (h, "HDU the mask belongs to"); mh.header["SRCCOL"] = (c or "", "table column")
                hd.append(mh)
            hd[0].header["HISTORY"] = f"RFI removed by hline_rfi.py {__version__} (neural network)"
            hd.writeto(os.path.join(a.out, job.name + "_cleaned.fits"), overwrite=True)
        bands, desc = {}, ""
        for (lab, V, *_ ) in streams:
            fr = fits_freq.get(lab)
            bands[lab], desc = _band_for(a, V, fr if fr is not None else _freqs_from_args(a, V.shape[-1]))
        job = Job(_stem(path), streams, w, bands, protect_note=desc)
        return [job]
    if _is_ezcol(path):
        d = read_ezcol(path)
        streams = [(k, d[k], units("voltage"), k == "ant" and not a.reference) for k in ("ant", "ref") if len(d[k])]
        hdr = parse_ezcol_header(d["header"])
        def w(out, masks, extra):
            cv = {k: (o, m) for (k, *_), o, m in zip(streams, out, masks)}
            ins = []
            for k, (lab, *_r) in enumerate(streams):
                for tv, vals in extra.get(lab, {}).get("inserts", []):
                    ins.append((jd_to_iso(jd0 + tv / 86400)[0], "A" if lab == "ant" else "R", vals))
            fn = os.path.join(a.out, job.name + "_cleaned.txt")
            write_ezcol_with_inserts(fn, d, cv, ins) if ins else write_ezcol(fn, d, cv)
        times, bands, desc = {}, {}, ""
        jd0 = None
        for k in ("ant", "ref"):
            if len(d[k]):
                jd = iso_to_jd(d["t_" + k])
                jd0 = jd[0] if jd0 is None else min(jd0, jd[0])
        for k in ("ant", "ref"):
            if len(d[k]):
                times[k] = (iso_to_jd(d["t_" + k]) - jd0) * 86400
        if len(d["ant"]) and not a.reference:
            bands["ant"], desc = _band_for(a, d["ant"], hdr=hdr, times=d["t_ant"])
        job = Job(_stem(path), streams, w, bands, times, desc)
        return [job]
    t = read_table(path, a.spectra_in_columns, a.label_cols, a.value_col)
    if t["kind"] == "spectrum":
        return [("spectrum", t)]                  # grouped with the other files of its folder later
    def w(out, masks, extra):
        write_table(t, os.path.join(a.out, job.name + "_cleaned" + os.path.splitext(path)[1]), out[0], masks[0],
                    extra.get("data", {}).get("inserts"))
    b, desc = _band_for(a, t["values"], _freqs_from_args(a, np.shape(t["values"])[-1]))
    tt, _k = table_times(t)
    job = Job(_stem(path), [("data", t["values"], units("power"), not a.reference)], w, {"data": b},
              {} if tt is None else {"data": tt}, desc)
    return [job]


def spectrum_group_job(items, a, name):
    """Single-spectrum files (one per integration), stacked in name order and cleaned together."""
    items = sorted(items, key=lambda t: t["path"])
    n = {}
    for t in items:
        n[len(t["values"])] = n.get(len(t["values"]), 0) + 1
    nb = max(n, key=n.get)
    skipped = [t["path"] for t in items if len(t["values"]) != nb]
    items = [t for t in items if len(t["values"]) == nb]
    V = np.array([t["values"] for t in items])
    if len(items) > 2 and items[0]["x"][0] > items[0]["x"][-1]:
        pass                                      # descending frequency: fine, the network does not mind
    def w(out, masks, extra):
        for t, o, m in zip(items, out[0], masks[0]):
            write_table(t, os.path.join(a.out, _stem(t["path"]) + "_cleaned" + os.path.splitext(t["path"])[1]), o, m)
    fr = _to_mhz(items[0]["x"]) if len(items[0]["x"]) == nb else None
    if fr is None:
        fr = _freqs_from_args(a, nb)
    b, desc = _band_for(a, V, fr)
    job = Job(name, [("data", V, "power" if a.units == "auto" else a.units, not a.reference)], w, {"data": b},
              protect_note=desc)
    job.skipped = skipped
    return job


def expand(inputs):
    files = []
    for x in inputs:
        if os.path.isdir(x):
            files += sorted(f for f in glob.glob(os.path.join(x, "*")) if os.path.isfile(f)
                            and os.path.splitext(f)[1].lower() in (".txt", ".csv", ".tsv", ".dat", ".asc", ".npy", ".npz",
                                                                   ".fits", ".fit", ".fts", ".spe", ".spec"))
        else:
            files += sorted(glob.glob(x)) or [x]
    return files


def run(a):
    os.makedirs(a.out, exist_ok=True)
    load_weights(a.model)
    thr = DEFAULT_THRESHOLD if a.threshold is None else a.threshold
    print(f"hline_rfi {__version__}: threshold {thr:.3f}" + (f", model {a.model}" if a.model else ", built-in network"))
    jobs, spectra, summary = [], {}, []
    for f in expand(a.inputs):
        if "_cleaned" in os.path.basename(f) or "_rfimask" in os.path.basename(f):
            continue
        try:
            for j in jobs_for(f, a):
                if isinstance(j, tuple):
                    spectra.setdefault(os.path.dirname(os.path.abspath(f)), []).append(j[1])
                else:
                    jobs.append(j)
        except Exception as e:
            print(f"  skipped {os.path.basename(f)}: {e}")
    for folder, items in spectra.items():
        if len(items) < MIN_SPECTRA:
            print(f"  {len(items)} single-spectrum file(s) in {folder}: need at least {MIN_SPECTRA} to clean (they are cleaned together)")
            continue
        jobs.append(spectrum_group_job(items, a, os.path.basename(folder.rstrip("\\/")) + "_spectra"))
    used = set()
    for j in jobs:                                # unique output names (ant.npy and ant.fits -> ant, ant_fits)
        base, n = j.name, 1
        while j.name.lower() in used:
            n += 1; j.name = f"{base}_{n}"
        used.add(j.name.lower())
    for k, j in enumerate(jobs):
        print(f"[{k + 1}/{len(jobs)}] {j.name}")
        outs, masks, res, row = [], [], {}, dict(input=j.name)
        extra, estimated = {}, {}
        if j.protect_note:
            print(f"    hydrogen protection: {j.protect_note}")
            row["hi_protect"] = j.protect_note
        for label, V, units, sky in j.streams:
            out, mask, info = clean_array(V, units, sky, thr, a.window, a.bad_fraction, a.blank, j.band.get(label),
                                          a.strong, a.fill_missing)
            outs.append(out); masks.append(mask)
            row[f"{label}_shape"] = "x".join(map(str, np.shape(V)))
            row[f"{label}_flagged_pct"] = round(info["flagged_pct"], 4)
            row[f"{label}_bad_spectra"] = int(np.sum(info["bad"]))
            if info.get("hi_flags_released"):
                row[f"{label}_hi_flags_released"] = int(info["hi_flags_released"])
            print(f"    {label}: {' x '.join(map(str, np.shape(V)))} ({units}{', sky' if sky else ', reference'}) - "
                  f"{info['flagged_pct']:.3f}% flagged, {int(np.sum(info['bad']))} bad spectra"
                  + (f", {info['hi_flags_released']} weak flags on hydrogen released" if info.get("hi_flags_released") else "")
                  + "".join(f"\n      note: {n}" for n in info["notes"]))
            if "power" in info:
                res[label] = dict(P=info["power"], cleaned=info["repaired_power"], prob=info["prob"], mask=mask, bad=info["bad"])
            if (a.fill_gaps or a.extend) and np.ndim(V) == 2:
                if label not in j.times:
                    print(f"    {label}: no time stamps - missing spectra cannot be located (--fill-gaps needs times)")
                elif "repaired" in info:
                    base = to_power(np.where(np.isfinite(info["repaired"]), info["repaired"], np.nan), units)
                    base = np.where(np.isfinite(base), base, np.nanmedian(base, 0)[None, :])
                    tn, Pn, filled, rep = fill_gaps(j.times[label], base, max(a.fill_gaps, a.extend), a.extend,
                                                    a.fill_noise, mask)
                    vals = from_power(Pn[filled], units)
                    extra[label] = dict(inserts=list(zip(tn[filled], vals)))
                    estimated[label] = dict(rep, times=[float(x) for x in tn[filled]])
                    row[f"{label}_spectra_estimated"] = int(filled.sum())
                    msg = f"    {label}: {int(filled.sum())} spectra estimated"
                    if rep["not_filled"]:
                        msg += f"; {len(rep['not_filled'])} gap(s) longer than {max(a.fill_gaps, a.extend)} spectra left empty"
                    print(msg)
        j.write(outs, masks, extra)
        if estimated:
            import json
            with open(os.path.join(a.out, j.name + "_estimated.json"), "w") as fh:
                json.dump(estimated, fh, indent=1)
        np.savez_compressed(os.path.join(a.out, j.name + "_rfimask.npz"),
                            **{f"{l}_mask": m for (l, *_), m in zip(j.streams, masks)})
        if getattr(j, "skipped", None):
            print(f"    left out (different length): {', '.join(os.path.basename(s) for s in j.skipped)}")
        if not a.no_plots and res:
            try:
                _plot(res, os.path.join(a.out, j.name + "_rfi.png"), j.name, a.window)
            except Exception as e:
                print("    (picture skipped:", e, ")")
        summary.append(row)
    if summary:
        keys = sorted({k for r in summary for k in r}, key=lambda x: (x != "input", x))
        with open(os.path.join(a.out, "rfi_summary.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(summary)
        print("results in", os.path.abspath(a.out))
    else:
        print("nothing was cleaned")
    return summary


def main(argv=None):
    sys.stderr.write("EXPERIMENTAL machine-learning software: the network learned from limited data, and its flags\n"
                     "and repairs are approximations that can be wrong. Check results against the raw data. See DISCLAIMER.txt.\n")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="files, folders or wildcards")
    ap.add_argument("-o", "--out", default="rfi_cleaned")
    ap.add_argument("--units", choices=["auto", "power", "voltage", "db"], default="auto")
    ap.add_argument("--reference", action="store_true", help="reference / cold-load data: no hydrogen protection")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--window", type=int, default=21)
    ap.add_argument("--bad-fraction", type=float, default=0.08)
    ap.add_argument("--blank", action="store_true", help="flagged values become NaN instead of repaired")
    ap.add_argument("--spectra-in-columns", action="store_true")
    ap.add_argument("--label-cols", type=int, default=None)
    ap.add_argument("--value-col", type=int, default=1)
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--protect", default="auto", help="auto, off, channels:a:b, freq:f1:f2 (MHz), velocity:v1:v2 (km/s)")
    ap.add_argument("--strong", type=float, default=STRONG_SIGMA)
    ap.add_argument("--freq-range", default=None, help="F1:F2 MHz of the first and last channel")
    ap.add_argument("--az-offset", type=float, default=0.0)
    ap.add_argument("--fill-gaps", type=int, default=0, metavar="N")
    ap.add_argument("--extend", type=int, default=0, metavar="N")
    ap.add_argument("--fill-noise", action="store_true")
    ap.add_argument("--fill-missing", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
