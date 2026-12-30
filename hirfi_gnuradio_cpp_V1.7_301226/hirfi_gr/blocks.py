"""hirfi_gr/blocks.py V1.7_301226 - GNU Radio blocks wrapping hi_rfi_clean (neural-network RFI removal for HI drift scans).

Stream tags used between the blocks (all optional - live data without them works too):
  "ezcol_time"     pmt string, ISO-8601 UTC time of the spectrum
  "ezcol_station"  pmt dict {lat, lon, az, el, fmin, fmax} - lets rfi_clean protect Galactic hydrogen by sky position
  "ezcol_eof"      on the last spectrum of a file - rfi_clean then cleans and passes on everything it still holds
"""
import datetime
import math
import threading
import warnings
from collections import deque

import numpy as np
import pmt
from gnuradio import gr

from . import core as H
from . import engine as E
from . import __version__

warnings.simplefilter("ignore", RuntimeWarning)

T_TIME, T_STATION, T_EOF = pmt.intern("ezcol_time"), pmt.intern("ezcol_station"), pmt.intern("ezcol_eof")


def _use_model(spec):
    """'' = the default model (models/models.json), a model name from it, or a .hirfi / .npz file.
    Returns the model key both engines use."""
    from . import models
    return models.activate(spec)


def _station_to_pmt(hdr):
    d = pmt.make_dict()
    for k in ("lat", "lon", "az", "el", "fmin", "fmax"):
        if k in hdr:
            d = pmt.dict_add(d, pmt.intern(k), pmt.from_double(float(hdr[k])))
    return d


def _station_from_pmt(p):
    out = {}
    try:
        items = pmt.to_python(p)
        for k, v in items.items():
            out[str(k)] = float(v)
    except Exception:
        pass
    return out


# ------------------------------------------------------------------------------------------------ source
class ezcol_source(gr.sync_block):
    """Read one stream of an ezCol file as power spectra.
    stream: 'ant' (antenna rows) or 'ref' (reference rows ending in R). output: 'power' (value^2) or 'voltage'."""

    def __init__(self, filename="", stream="ant", vlen=256, output="power"):
        self.vlen = int(vlen)
        gr.sync_block.__init__(self, name="ezcol_source", in_sig=None, out_sig=[(np.float32, self.vlen)])
        self.filename, self.stream = filename, stream
        d = H.read_ezcol(filename)
        if d["nchan"] != self.vlen:
            raise ValueError(f"{filename}: has {d['nchan']} channels per spectrum - set Vector Length to {d['nchan']}")
        V = d[stream]
        if len(V) == 0:
            raise ValueError(f"{filename}: no '{stream}' spectra in this file")
        self.data = (V ** 2 if output == "power" else V).astype(np.float32)
        self.times = d["t_" + stream]
        self.station = H.parse_ezcol_header(d["header"])
        self.pos = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), len(self.data) - self.pos)
        if n <= 0:
            return -1                                           # WORK_DONE
        out[:n] = self.data[self.pos:self.pos + n]
        base = self.nitems_written(0)
        for j in range(n):
            i = self.pos + j
            if i == 0 and self.station:
                self.add_item_tag(0, base + j, T_STATION, _station_to_pmt(self.station))
            self.add_item_tag(0, base + j, T_TIME, pmt.intern(self.times[i]))
            if i == len(self.data) - 1:
                self.add_item_tag(0, base + j, T_EOF, pmt.PMT_T)
        self.pos += n
        return n


# ------------------------------------------------------------------------------------------------ cleaner
class rfi_clean(gr.basic_block):
    """Neural-network RFI removal for a stream of power spectra (one stream: antenna OR reference).

    The network needs time context, so spectra are cleaned in overlapping blocks of `block_len` spectra and
    come out with a delay of about block_len - context spectra. At the end of a file (ezcol_eof tag) the
    remainder is cleaned and passed on at once.
    block_len: files - leave at 4096 (at least the number of spectra in a file): the whole file is cleaned in
    one go, exactly as hi_rfi_clean.py does. Live data - 256 to 512 (delay ~ block_len spectra); results then
    differ a little from whole-file cleaning, mainly on strong broadband events.
    Outputs: 0 = cleaned power, 1 = flag mask (1.0 = RFI). Message port 'stats' publishes per-block statistics
    (including which engine cleaned the block).

    engine: 'auto' (C++ library if it loads, else Python), 'cpp' (C++, falls back to Python with a warning) or
    'python'. Both give identical flags; the block prints the engine it uses when the flowgraph starts.

    protect (antenna stream): 'auto' (sky position from the ezcol_station tag or the lat/lon/az/el/fmin/fmax
    parameters; frequencies only -> +-180 km/s), 'off', 'channels:a:b', 'freq:f1:f2', 'velocity:v1:v2'."""

    def __init__(self, vlen=256, sky_stream=True, threshold=-1.0, block_len=4096, context=32, window=21,
                 bad_fraction=0.08, protect="auto", strong=7.0, lat=float("nan"), lon=float("nan"),
                 az=float("nan"), el=float("nan"), fmin=float("nan"), fmax=float("nan"), az_offset=0.0,
                 model_file="", engine="auto"):
        self.vlen = int(vlen)
        gr.basic_block.__init__(self, name="rfi_clean", in_sig=[(np.float32, self.vlen)],
                                out_sig=[(np.float32, self.vlen), (np.float32, self.vlen)])
        self.model_key = _use_model(model_file)
        self.engine_req = str(engine or "auto").lower()
        self.engine = E.resolve(self.engine_req)         # the engine that will actually run
        self.sky = bool(sky_stream)
        self.threshold = None if threshold is None or threshold < 0 else float(threshold)
        self.block_len, self.context = int(block_len), int(context)
        if self.block_len - 2 * self.context < 8:
            raise ValueError("block_len must be at least 2*context + 8")
        self.hop = self.block_len - 2 * self.context
        self.window, self.bad_fraction = int(window), float(bad_fraction)
        self.protect, self.strong, self.az_offset = str(protect or "off"), float(strong), float(az_offset)
        self.station = {k: v for k, v in dict(lat=lat, lon=lon, az=az, el=el, fmin=fmin, fmax=fmax).items()
                        if v is not None and not (isinstance(v, float) and math.isnan(v))}
        self.buf, self.btimes = [], []          # held input spectra and their times
        self.base = 0                           # absolute index of buf[0]
        self.emitted = 0                        # spectra already cleaned and queued for output
        self.outq = deque()                     # (cleaned, mask, time, eof)
        self.eof = False
        self.total_flags = self.total_pixels = 0
        self.hi_released = 0                    # hydrogen flags given back by the protection (all blocks)
        self.message_port_register_out(pmt.intern("stats"))
        self.set_tag_propagation_policy(gr.TPP_DONT)
        self.set_min_output_buffer(0, 2 * self.block_len)
        self.set_min_output_buffer(1, 2 * self.block_len)

    def engine_in_use(self):
        """'cpp' or 'python'."""
        return self.engine

    def start(self):
        print(f"hirfi rfi_clean {__version__}: engine {self.engine}"
              + (f" - {E.status()}" if self.engine_req != "python" else " (Python selected)"), flush=True)
        return True

    # -- scheduler hooks
    def forecast(self, noutput_items, ninputs):
        return [0 if self.outq else 1] * ninputs

    def general_work(self, input_items, output_items):
        inp = input_items[0]
        n = len(inp)
        if n:
            r0 = self.nitems_read(0)
            times = [None] * n
            eof_at = None
            for t in self.get_tags_in_window(0, 0, n):
                j = t.offset - r0
                if t.key == pmt.intern("ezcol_time"):
                    times[j] = pmt.symbol_to_string(t.value)
                elif t.key == pmt.intern("ezcol_station"):
                    self.station.update(_station_from_pmt(t.value))
                elif t.key == pmt.intern("ezcol_eof"):
                    eof_at = j
            now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
            for j in range(n):
                self.buf.append(np.array(inp[j], np.float64))
                self.btimes.append(times[j] or now)
            self.consume(0, n)
            if eof_at is not None:
                self.eof = True
            self._process(final=self.eof)
            if self.eof:                                       # a new file may follow: start again
                self._reset()
        k = min(len(self.outq), len(output_items[0]), len(output_items[1]))
        w0 = self.nitems_written(0)
        for j in range(k):
            c, m, t, last = self.outq.popleft()
            output_items[0][j] = c
            output_items[1][j] = m
            for p in (0, 1):
                self.add_item_tag(p, w0 + j, T_TIME, pmt.intern(t))
                if last:
                    self.add_item_tag(p, w0 + j, T_EOF, pmt.PMT_T)
        self.produce(0, k)
        self.produce(1, k)
        return -2                                              # WORK_CALLED_PRODUCE

    # -- cleaning
    def _reset(self):
        self.buf, self.btimes, self.base, self.emitted, self.eof = [], [], 0, 0, False

    def _process(self, final=False):
        while True:
            end_avail = self.base + len(self.buf)
            if end_avail <= self.emitted:
                return
            if final:
                out_end, end = end_avail, end_avail
            elif end_avail >= self.emitted + self.hop + self.context:
                out_end, end = self.emitted + self.hop, self.emitted + self.hop + self.context
            else:
                return
            start = max(self.base, self.emitted - self.context)
            P = np.array(self.buf[start - self.base:end - self.base])
            T = self.btimes[start - self.base:end - self.base]
            cleaned, mask = self._clean(P, T)
            a, b = self.emitted - start, out_end - start
            for i in range(a, b):
                last = final and (start + i == out_end - 1)
                self.outq.append((cleaned[i].astype(np.float32), mask[i].astype(np.float32), T[i], last))
            nflag, npix = int(mask[a:b].sum()), (b - a) * self.vlen
            self.total_flags += nflag
            self.total_pixels += npix
            self.message_port_pub(pmt.intern("stats"), pmt.to_pmt({
                "spectra": int(b - a), "flagged_pct": 100.0 * nflag / max(npix, 1),
                "total_flagged_pct": 100.0 * self.total_flags / max(self.total_pixels, 1), "engine": self.engine,
                "first_time": T[a], "last_time": T[b - 1]}))
            self.emitted = out_end
            drop = max(0, self.emitted - self.context - self.base)
            if drop:
                del self.buf[:drop], self.btimes[:drop]
                self.base += drop
            if final:
                return

    def _clean(self, P, times):
        """Exactly the steps of hi_rfi_clean.process_file for one stream, in the selected engine."""
        r = E.clean_stream(P, self.threshold, self.window, self.bad_fraction, self.sky,
                           self.protect if self.sky else "off", dict(self.station), times, self.az_offset,
                           self.strong, engine=self.engine, model_key=self.model_key)
        self.engine = r["engine"]
        self.hi_released += r["released"]
        return r["cleaned"], r["mask"]


# ------------------------------------------------------------------------------------------------ sink
_sinks = {}            # output filename -> list of ezcol_sink blocks writing into it
_sinks_lock = threading.Lock()


class ezcol_sink(gr.sync_block):
    """Write one cleaned stream into a copy of an ezCol file (`template` = the original file).
    Inputs: 0 = cleaned power, 1 = flag mask from rfi_clean. stream: 'ant' or 'ref'.
    To clean both streams, use two sinks with the same output file name: the file is written once, when the
    last of them stops, with both streams cleaned. Only flagged values are replaced (written as sqrt(power),
    like hi_rfi_clean.py); everything else is copied byte for byte. drop_bad removes spectra with more than
    bad_fraction of their channels flagged."""

    def __init__(self, filename="", template="", stream="ant", vlen=256, drop_bad=False, bad_fraction=0.08):
        self.vlen = int(vlen)
        gr.sync_block.__init__(self, name="ezcol_sink", in_sig=[(np.float32, self.vlen)] * 2, out_sig=None)
        self.filename, self.template, self.stream = filename, template, stream
        self.drop_bad, self.bad_fraction = bool(drop_bad), float(bad_fraction)
        self.rows, self.masks = [], []
        self.stopped = False
        with _sinks_lock:
            group = [b for b in _sinks.get(filename, []) if not b.stopped]
            group.append(self)
            _sinks[filename] = group

    def work(self, input_items, output_items):
        self.rows.extend(np.array(input_items[0], np.float64))
        self.masks.extend(np.array(input_items[1]) > 0.5)
        return len(input_items[0])

    def stop(self):
        with _sinks_lock:
            self.stopped = True
            group = _sinks.get(self.filename, [])
            if all(b.stopped for b in group):
                _write(self.filename, group)
                _sinks.pop(self.filename, None)
        return True


def _write(filename, group):
    template = group[0].template
    d = H.read_ezcol(template)
    clean_volt, drop = {}, set()
    for b in group:
        k = b.stream
        idx = d[k + "_idx"]
        m = min(len(idx), len(b.rows))
        if m == 0:
            continue
        vals = np.array(d[k], float)                         # original voltages
        mask = np.zeros(vals.shape, bool)
        vals[:m] = np.sqrt(np.maximum(np.array(b.rows[:m]), 0))
        mask[:m] = np.array(b.masks[:m])
        clean_volt[k] = (vals, mask)
        if b.drop_bad:
            drop |= set(idx[mask.mean(1) > b.bad_fraction].tolist())
    H.write_ezcol(filename, d, clean_volt, drop)
