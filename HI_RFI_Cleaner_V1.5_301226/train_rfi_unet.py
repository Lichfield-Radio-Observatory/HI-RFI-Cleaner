# HI RFI Cleaner tools - V1.1_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Train the RFI-detection U-Net used by hi_rfi_clean.py.

Real LRO-H1 drift-scan segments (antenna and reference streams) supply genuine noise,
receiver spurs, gain drifts and hydrogen emission. Synthetic interference of eight
kinds is injected into the *power* data before the residual waterfall is formed, so
labels are exact. Pixels the classical flagger already marks in the real data (the
little real RFI there is) are excluded from the loss.

Usage:
  python train_rfi_unet.py DATA_FOLDER [steps]                      (original form: writes rfi_unet_weights.npz,
                                                                     rfi_unet.pt, train_log.json next to this script)
  python train_rfi_unet.py --data FOLDER [--data FOLDER2 ...] --steps N --out model.hirfi
         [--init old.hirfi]   continue training an existing model (its marks are learnt too)
         [--name "My model"] [--marks-only]   (--marks-only: just learn the marks, no new data folder)
Stop early: create the file <out>.stop - training ends cleanly and the model is still saved.
Progress for the GUI: lines starting with @@ carry JSON.
"""
import argparse, glob, hashlib, io, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hi_rfi_clean import read_ezcol, zscore, net_input, classical_flags, freq_residual
from scipy.ndimage import median_filter   # noqa: E402

torch.set_num_threads(int(os.environ.get("NTHREADS", "4")))
SEG, CROP, FCROP = 112, 64, 128   # rows per segment (context), rows and channels kept for the loss
WID = (12, 24, 48)
HOLDOUT = ("240111", "240705", "241102")   # files kept out of training for validation


# ----------------------------------------------------------------------------- model (mirrors numpy inference)
class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, padding=1, padding_mode="reflect"); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, padding=1, padding_mode="reflect"); self.b2 = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


def up_to(x, ref):
    y = x.repeat_interleave(2, 2).repeat_interleave(2, 3)
    H, W = ref.shape[2:]
    y = y[:, :, :H, :W]
    if y.shape[2] < H: y = torch.cat([y, y[:, :, -1:].expand(-1, -1, H - y.shape[2], -1)], 2)
    if y.shape[3] < W: y = torch.cat([y, y[:, :, :, -1:].expand(-1, -1, -1, W - y.shape[3])], 3)
    return y


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        a, b, c = WID
        self.e1, self.e2, self.e3 = Block(3, a), Block(a, b), Block(b, c)
        self.d2, self.d1 = Block(c + b, b), Block(b + a, a)
        self.out = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([up_to(e3, e2), e2], 1)); d1 = self.d1(torch.cat([up_to(d2, e1), e1], 1))
        return self.out(d1)[:, 0]


# ----------------------------------------------------------------------------- data
def load_streams(folders):
    if isinstance(folders, str):
        folders = [folders]
    files = sorted(f for fo in folders for f in glob.glob(os.path.join(fo, "*.txt")))
    key = hashlib.md5("|".join(f"{f}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}" for f in files).encode()).hexdigest()[:10]
    cache = os.path.join(HERE, f"streams_cache_{key}.npz")
    legacy = os.path.join(HERE, "streams_cache.npz")
    if not os.path.exists(cache) and os.path.exists(legacy) and [os.path.normcase(os.path.abspath(f)) for f in folders] == \
            [os.path.normcase(os.path.abspath("D:/LRO-H1-test-data/data"))]:
        cache = legacy
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return list(z["names"]), list(z["streams"])
    names, streams = [], []
    for k, f in enumerate(files):
        if "_Array_" in f:
            continue
        d = read_ezcol(f)
        for key in ("ant", "ref"):
            if len(d[key]) >= SEG:
                names.append(os.path.basename(f) + ":" + key); streams.append((d[key] ** 2).astype(np.float32))
        print("loaded", os.path.basename(f), len(d["ant"]), len(d["ref"]), flush=True)
        progress(stage="loading", done=k + 1, total=len(files))
    np.savez(cache, names=np.array(names, object), streams=np.array(streams, object))
    return names, streams


def smooth_noise(n, scale, rng):
    x = rng.standard_normal(n + 2 * scale)
    k = np.exp(-0.5 * (np.arange(-2 * scale, 2 * scale + 1) / max(scale, 1)) ** 2); k /= k.sum()
    return np.convolve(x, k, "same")[scale:scale + n] * np.sqrt(scale)


def inject(T, Fn, rng):
    """Return injected amplitude map in units of per-pixel noise sigma, and a list of event types."""
    A = np.zeros((T, Fn), np.float32); kinds = []
    n_ev = 0 if rng.random() < 0.25 else 1 + rng.poisson(1.5)
    t = np.arange(T)[:, None]; ch = np.arange(Fn)[None, :]
    for _ in range(n_ev):
        k = rng.choice(["carrier", "intermittent", "drift", "broadband", "partband", "spikes", "dropout", "weak"],
                       p=[.17, .17, .12, .12, .14, .1, .06, .12])
        kinds.append(k)
        amp = float(np.exp(rng.uniform(np.log(1.0), np.log(80))))
        if k in ("carrier", "intermittent", "weak"):
            c0 = rng.uniform(2, Fn - 3); w = rng.uniform(0.3, 1.5)
            prof = np.exp(-0.5 * ((ch - c0) / w) ** 2)
            if rng.random() < 0.4:                                  # FFT leakage sidelobes
                prof = prof + 0.2 * np.exp(-0.5 * ((np.abs(ch - c0) - 2.5) / 0.7) ** 2)
            if k == "weak":
                amp = rng.uniform(0.6, 2.5)
            t0, t1 = (0, T) if rng.random() < 0.5 else sorted(rng.integers(0, T, 2))
            on = ((t >= t0) & (t < max(t1, t0 + 3))).astype(float)
            if k == "intermittent":
                state = np.zeros(T); s = rng.random() < 0.5; i = 0
                while i < T:
                    L = int(rng.integers(1, 15)); state[i:i + L] = s; s = not s; i += L
                on = on * state[:, None]
            mod = 1 + 0.3 * smooth_noise(T, 10, rng)[:, None]
            A += (amp * prof * on * np.clip(mod, 0.2, 2)).astype(np.float32)
        elif k == "drift":
            c0 = rng.uniform(0, Fn); rate = rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(.05), np.log(3)))
            t0 = int(rng.integers(0, T - 4)); L = int(rng.integers(4, 90))
            cc = c0 + rate * (t - t0)
            on = (t >= t0) & (t < t0 + L)
            A += (amp * np.exp(-0.5 * ((ch - cc) / rng.uniform(.4, 1.5)) ** 2) * on).astype(np.float32)
        elif k == "broadband":
            amp = float(np.exp(rng.uniform(np.log(0.7), np.log(40))))
            t0 = int(rng.integers(0, T)); L = int(rng.integers(1, 5))
            shape = 1 + 0.4 * smooth_noise(Fn, 30, rng)[None, :]
            A[t0:t0 + L] += (amp * np.clip(shape, 0.2, 2)).astype(np.float32)
        elif k == "partband":
            c0 = int(rng.integers(0, Fn - 8)); W = int(rng.integers(6, 90)); t0 = int(rng.integers(0, T)); L = int(rng.integers(1, 25))
            edge = np.clip(np.minimum(ch - c0, c0 + W - ch) / 2.0, 0, 1)
            A[t0:t0 + L] += (amp * edge).astype(np.float32)[0]
        elif k == "spikes":
            n = int(rng.integers(1, 30))
            A[rng.integers(0, T, n), rng.integers(0, Fn, n)] += np.exp(rng.uniform(np.log(4), np.log(150), n)).astype(np.float32)
        elif k == "dropout":
            t0 = int(rng.integers(0, T)); L = int(rng.integers(1, 4))
            A[t0:t0 + L] -= float(np.exp(rng.uniform(np.log(1.5), np.log(30))))
    return A, kinds


def make_sample(stream, rng, window=21):
    T0 = len(stream)
    s = int(rng.integers(0, T0 - SEG + 1))
    P = stream[s:s + SEG].astype(np.float64)
    Fn = P.shape[1]
    # noise level per channel from the clean residual
    z0, sm = zscore(P, window)
    r = P / sm - 1
    sig = np.median(np.abs(r - np.median(r, 0)), axis=0) * 1.4826
    real = classical_flags(z0)
    A, kinds = inject(SEG, Fn, rng)
    Pi = P + A * sig[None, :] * sm
    Pi = np.maximum(Pi, 1e-6 * sm)
    z, _ = zscore(Pi, window)
    q = freq_residual(Pi)
    a = (SEG - CROP) // 2
    # an injected pixel is learnable only if it stands out from the time median or the frequency median
    vis = np.maximum(np.abs(A - median_filter(A, size=(window, 1), mode="nearest")),
                     np.abs(A - median_filter(A, size=(1, 15), mode="nearest")))
    lab = ((np.abs(A) >= 1.0) & (vis >= 1.0)).astype(np.float32)
    wt = np.ones_like(lab)
    wt[(np.abs(A) > 0.3) & (lab == 0)] = 0                  # marginal or invisible: no penalty either way
    wt[real & (np.abs(A) < 0.3)] = 0                         # the real data's own RFI: unlabeled
    f0 = int(rng.integers(0, Fn - FCROP + 1)) if Fn > FCROP else 0
    sl = (slice(a, a + CROP), slice(f0, f0 + FCROP))
    return net_input(z[sl], q[sl]), lab[sl], wt[sl], kinds


def progress(**kw):
    print("@@" + json.dumps(kw), flush=True)


def make_mark_sample(P0, mark, rng, window=21):
    """Training sample from one of your marks: real data, labelled by you.
    'rfi' box: pixels that stand out inside the box are interference. 'clean' box: nothing there is
    interference (strongly weighted - this is how the network learns e.g. not to flag hydrogen).
    Outside the box the data is assumed clean, with a small weight."""
    S, Fn = P0.shape
    r0, r1 = mark["rows"]; c0, c1 = mark["chans"]
    a = (SEG - CROP) // 2
    rc = int(rng.integers(r0, r1)); cc = int(rng.integers(c0, c1))
    s = rc - a - int(rng.integers(0, CROP))
    rows = np.arange(s, s + SEG)
    if S > 1:                                     # reflect at the snippet ends
        period = 2 * (S - 1); rows = np.abs((rows % period + period) % period); rows = np.where(rows >= S, period - rows, rows)
    else:
        rows = np.zeros(SEG, int)
    P = P0[rows].astype(np.float64)
    if rng.random() < 0.5:                        # small gain jitter (augmentation)
        P = P * np.exp(rng.normal(0, 0.02))
    z, _ = zscore(P, window); q = freq_residual(P)
    inbox = np.zeros((SEG, Fn), bool)
    rr = np.arange(s, s + SEG)
    inbox[(rr >= r0) & (rr < r1)] = True
    inbox[:, :c0] = False; inbox[:, c1:] = False
    if mark["label"] == "rfi":
        stand = (np.abs(z) >= 2.0) | (np.abs(q) >= 3.0)
        lab = (inbox & stand).astype(np.float32)
        wt = np.where(inbox, np.where(stand, 2.0, 0.0), 0.2).astype(np.float32)
    else:
        lab = np.zeros((SEG, Fn), np.float32)
        wt = np.where(inbox, 3.0, 0.2).astype(np.float32)
    wt[~inbox & classical_flags(z)] = 0
    f0 = int(np.clip(cc - int(rng.integers(0, FCROP)), 0, max(Fn - FCROP, 0)))
    sl = (slice(a, a + CROP), slice(f0, f0 + FCROP))
    return net_input(z[sl], q[sl]), lab[sl], wt[sl]


def batch(streams, idx, rng, n):
    X, Y, W = [], [], []
    for _ in range(n):
        x, y, w, _ = make_sample(streams[rng.choice(idx)], rng)
        X.append(x); Y.append(y); W.append(w)
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y)), torch.tensor(np.array(W))


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, streams, idx, seed, marks=(), mark_data=None, mark_fraction=0.0):
        self.streams, self.idx, self.seed = streams, idx, seed
        self.marks, self.mark_data, self.mark_fraction = list(marks), mark_data or {}, mark_fraction

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0) * 7919)
        while True:
            if self.marks and (not self.idx or rng.random() < self.mark_fraction):
                m = self.marks[int(rng.integers(len(self.marks)))]
                x, y, w = make_mark_sample(self.mark_data[m["id"]], m, rng)
            else:
                x, y, w, _ = make_sample(self.streams[rng.choice(self.idx)], rng)
            yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w)


def export(model, path, thr=None):
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items() if "num_batches" not in k}
    if thr is not None:
        sd["threshold"] = np.array(thr)
    np.savez(path, **sd)


def validate(model, Xv, Yv, Wv, thr=0.5):
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(Xv)); m = Wv > 0
        pred = pv > thr
        tp = (pred & (Yv > 0) & m).sum().item(); fp = (pred & (Yv == 0) & m).sum().item()
        fn = (~pred & (Yv > 0) & m).sum().item(); tn = (~pred & (Yv == 0) & m).sum().item()
    return tp / max(tp + fn, 1), tp / max(tp + fp, 1), fp / max(fp + tn, 1)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    legacy = bool(argv) and not argv[0].startswith("-")
    if legacy:                                    # original usage: DATA_FOLDER [steps]
        argv = ["--data", argv[0]] + (["--steps", argv[1]] if len(argv) > 1 else [])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", default=[], help="folder of ezCol .txt files (repeatable)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--init", help="continue training this .hirfi model")
    ap.add_argument("--out", help="write the trained model to this .hirfi file")
    ap.add_argument("--name", default=None)
    ap.add_argument("--marks-only", action="store_true", help="learn only from the marks in --init")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NWORKERS", "3")))
    a = ap.parse_args(argv)
    from hirfi_model import ModelPackage, now
    stopfile = (a.out + ".stop") if a.out else os.path.join(HERE, "train.stop")
    if os.path.exists(stopfile):
        os.remove(stopfile)

    pkg = ModelPackage.load(a.init) if a.init else None
    marks = [m for m in (pkg.marks if pkg else []) if m["id"] in pkg.mark_data]
    mark_data = {m["id"]: pkg.mark_data[m["id"]] for m in marks}
    folders = [] if a.marks_only else (a.data or ([] if a.init else [r"D:/LRO-H1-test-data/data"]))
    names, streams = load_streams(folders) if folders else ([], [])
    if not streams and not marks:
        sys.exit("nothing to learn from: give --data folder(s), or an --init model that has marks")
    replay = pkg.replay if pkg else {}
    data_files = sorted(set(n.split(":")[0] for n in names))
    if not streams and replay.get("train") is not None and len(replay["train"]):
        # no new data: train on the replay memory stored in the model (plus the marks)
        streams = [x for x in replay["train"]] + [x for x in replay.get("val", [])]
        names = [f"replay{i}:train" for i in range(len(replay["train"]))] + [f"replayval{i}:val" for i in range(len(replay.get("val", [])))]
        hold = [i for i, n in enumerate(names) if n.startswith("replayval")]
        print(f"no data folder: using the model's replay memory ({len(streams)} segments)", flush=True)
    else:
        hold = [i for i, n in enumerate(names) if any(h in n for h in HOLDOUT)]
    if streams and not names[0].startswith("replay") and (not hold or len(hold) == len(names)):        # other data: hold out every 8th file
        files = sorted(set(n.split(":")[0] for n in names))
        hf = set(files[3::8]) or {files[-1]}
        hold = [i for i, n in enumerate(names) if n.split(":")[0] in hf] if len(files) > 1 else []
    tr = [i for i in range(len(names)) if i not in hold]
    va = hold or tr
    if replay.get("train") is not None and data_files:      # new data: also rehearse the replay memory
        n0 = len(streams)
        streams += [x for x in replay["train"]]; names += [f"replay{i}:train" for i in range(len(replay["train"]))]
        tr += list(range(n0, len(streams)))
    print(f"{len(tr)} training streams, {len(hold)} validation streams, {len(marks)} marks", flush=True)
    progress(stage="start", steps=a.steps, train_streams=len(tr), val_streams=len(hold), marks=len(marks))

    model = UNet()
    cont = pkg is not None and pkg.torch_state is not None
    if cont:
        model.load_state_dict(torch.load(io.BytesIO(pkg.torch_state), map_location="cpu"))
    elif pkg is not None:                         # weights only: load them from the numpy arrays
        sd = model.state_dict()
        for k in sd:
            if k in pkg.weights:
                sd[k] = torch.tensor(pkg.weights[k])
        model.load_state_dict(sd); cont = True
    vrng = np.random.default_rng(99)
    if streams:
        Xv, Yv, Wv = batch(streams, va, vrng, 48)
    else:                                         # marks only: validate on the marks themselves
        xs = [make_mark_sample(mark_data[m["id"]], m, vrng) for m in marks for _ in range(2)]
        Xv, Yv, Wv = (torch.tensor(np.array([x[i] for x in xs])) for i in range(3))
    lr = 4e-4 if cont else 3e-3              # gentle when continuing, so what was learnt is kept
    opt = torch.optim.AdamW(model.parameters(), lr / 1.5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(a.steps, 2), pct_start=0.1)
    log = []; t0 = time.time()
    mf = 0.3 if (marks and tr) else (1.0 if marks else 0.0)
    ds = Stream(streams, tr, int(time.time()) % 100000 if a.init else 1, marks, mark_data, mf)
    nw = a.workers if streams else 0
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=nw, persistent_workers=nw > 0)
    it_dl = iter(dl)
    done = 0
    for it in range(a.steps):
        if os.path.exists(stopfile):
            print("stop requested - finishing early", flush=True)
            break
        model.train()
        X, Y, W = next(it_dl)
        logit = model(X)
        loss = (F.binary_cross_entropy_with_logits(logit, Y, pos_weight=torch.tensor(1.5), reduction="none") * W).sum() / W.sum().clamp(min=1e-6)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        done = it + 1
        if it % 50 == 0 or it == a.steps - 1:
            rec, prec, fpr = validate(model, Xv, Yv, Wv)
            log.append(dict(step=it, loss=float(loss.detach()), recall=rec, precision=prec, fpr=fpr, t=time.time() - t0))
            print(f"step {it:5d} loss {loss.item():.4f}  val recall {rec:.3f} precision {prec:.3f} "
                  f"false-flag rate {fpr*100:.4f}%  ({time.time()-t0:.0f}s)", flush=True)
            progress(stage="train", steps=a.steps, **dict(log[-1], step=it + 1))
        if not a.out and it % 500 == 0:
            export(model, os.path.join(HERE, "rfi_unet_weights.npz"))
    model.eval()
    progress(stage="calibrate")
    with torch.no_grad():
        if streams:
            Xc, Yc, Wc = batch(streams, va, np.random.default_rng(7), 96)
        else:
            Xc, Yc, Wc = Xv, Yv, Wv
        pc = torch.sigmoid(model(Xc)).numpy(); neg = (Yc.numpy() == 0) & (Wc.numpy() > 0)
    thr = float(np.clip(np.quantile(pc[neg], 1 - 2e-4), 0.3, 0.99)) if neg.any() else 0.8
    rec5, prec5, fpr5 = validate(model, Xv, Yv, Wv, 0.5)
    rec, prec, fpr = validate(model, Xv, Yv, Wv, thr)
    print(f"calibrated threshold {thr:.3f} (0.02% false flags on held-out clean pixels); "
          f"at that threshold recall {rec:.3f} precision {prec:.3f}", flush=True)
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items() if "num_batches" not in k}
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    if a.out:
        if pkg is None:
            pkg = ModelPackage(); pkg.manifest["name"] = a.name or os.path.splitext(os.path.basename(a.out))[0]
        elif a.name:
            pkg.manifest["name"] = a.name
        pkg._set_weights(sd); pkg.threshold = thr; pkg.torch_state = buf.getvalue()
        files = data_files
        # refresh the replay memory: keep half of the old segments, add new ones from this data
        if data_files:
            rr = np.random.default_rng(len(pkg.manifest.get("sessions", [])) + 11)
            real = [i for i, n in enumerate(names) if not n.startswith("replay")]
            rtr = [i for i in real if i not in set(hold)]; rva = [i for i in real if i in set(hold)] or rtr

            def segs(idx, n):
                out = []
                for _ in range(n):
                    st = streams[int(rr.choice(idx))]; s0 = int(rr.integers(0, len(st) - SEG + 1))
                    out.append(np.asarray(st[s0:s0 + SEG], np.float32))
                return np.array(out)
            for key, idx, n in (("train", rtr, 48), ("val", rva, 16)):
                new = segs(idx, n)
                old = pkg.replay.get(key)
                if old is not None and len(old) and old.shape[1:] == new.shape[1:]:
                    keep = old[rr.permutation(len(old))[:n // 2]]
                    new = np.concatenate([keep, new[:n - len(keep)]])
                pkg.replay[key] = new
        man = pkg.manifest
        man["total_training_steps"] = int(man.get("total_training_steps", 0)) + done
        man["files_seen"] = sorted(set(man.get("files_seen", [])) | set(files))
        man.setdefault("sessions", []).append(dict(
            date=now(), kind="continued" if cont else "new", steps=done, n_files=len(files), n_marks=len(marks),
            data="; ".join(folders) if folders else "your marks + replay memory",
            holdout=sorted(set(names[i].split(":")[0] for i in hold)), threshold=thr,
            validation=dict(recall=rec5, precision=prec5, false_flag_rate=fpr5,
                                                       at_threshold=dict(recall=rec, precision=prec, false_flag_rate=fpr)), seconds=round(time.time() - t0)))
        base = (pkg.train_log[-1]["total_step"] + 1) if pkg.train_log and "total_step" in pkg.train_log[-1] else 0
        session = len(man["sessions"])
        pkg.train_log += [dict(r, session=session, total_step=base + r["step"]) for r in log]
        for m in pkg.marks:
            if m["id"] in mark_data:
                m["learnt"] = True
        pkg.save(a.out)
        print("saved", a.out, flush=True)
    else:
        torch.save(model.state_dict(), os.path.join(HERE, "rfi_unet.pt"))
        export(model, os.path.join(HERE, "rfi_unet_weights.npz"), thr)
        json.dump(log, open(os.path.join(HERE, "train_log.json"), "w"), indent=1)
    progress(stage="done", threshold=thr, recall=rec, precision=prec, steps_done=done, out=a.out or "")
    print("done")


if __name__ == "__main__":
    main()
