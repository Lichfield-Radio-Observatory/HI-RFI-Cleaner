# HI RFI Cleaner tools - V1.1_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Evaluate the RFI network against the classical threshold flagger.

1. Held-out files only (never seen in training): inject one kind of interference at a
   known strength, then measure the fraction of affected pixels each method finds
   (recall) and the fraction of clean pixels it wrongly flags (false-flag rate).
2. Real data: flag fractions of both methods on every file.
Writes evaluation.json and rfi_nn_evaluation.png.
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hi_rfi_clean as H                                       # noqa: E402
import train_rfi_unet as TR                                     # noqa: E402

from scipy.ndimage import median_filter
H.load_weights(); THR = H.DEFAULT_THRESHOLD
print("threshold", THR)
names, streams = TR.load_streams("")
va = [i for i, n in enumerate(names) if any(h in n for h in TR.HOLDOUT)]
SEG = 112; A0 = (SEG - 64) // 2
KINDS = ["carrier", "intermittent", "drift", "broadband", "partband", "spikes", "weak"]
AMPS = [1, 1.5, 2, 3, 5, 8, 15, 30]
rng = np.random.default_rng(2024)


def single(kind, amp, T, Fn):
    """Inject exactly one event of the given kind and amplitude (noise sigmas)."""
    for _ in range(200):
        A, kinds = TR.inject(T, Fn, rng)
        if len(kinds) == 1 and kinds[0] == kind:
            break
    else:
        return None
    if kind != "weak" and np.abs(A).max() > 0:
        A = A / np.abs(A).max() * amp
    return A


def run(P, A, sig, sm):
    Pi = np.maximum(P + A * sig[None, :] * sm, 1e-6 * sm)
    z, _ = H.zscore(Pi)
    nn_m, prob = H.make_mask(Pi, THR, sky_stream=False)
    cl_m = H.classical_flags(z)
    return nn_m, cl_m, z, prob


res = {k: {"nn": [], "cl": []} for k in KINDS}
fp = {"nn": [], "cl": []}
examples = {}
for kind in KINDS:
    amps = AMPS if kind != "weak" else [None]
    for amp in amps:
        hit = {"nn": [0, 0], "cl": [0, 0]}
        for rep in range(10):
            st = streams[rng.choice(va)]
            s = int(rng.integers(0, len(st) - SEG)); P = st[s:s + SEG].astype(float)
            z0, sm = H.zscore(P); r = P / sm - 1
            sig = np.median(np.abs(r - np.median(r, 0)), axis=0) * 1.4826
            real = H.classical_flags(z0)
            A = single(kind, amp or 1, SEG, P.shape[1])
            if A is None:
                continue
            nn_m, cl_m, z, prob = run(P, A, sig, sm)
            win = slice(A0, A0 + 64)
            vis = np.maximum(np.abs(A - median_filter(A, size=(21, 1), mode="nearest")),
                             np.abs(A - median_filter(A, size=(1, 15), mode="nearest")))
            tgt = ((np.abs(A) >= 1.0) & (vis >= 1.0))[win]; clean = (np.abs(A) < 0.3)[win] & ~real[win]
            for key, m in (("nn", nn_m), ("cl", cl_m)):
                hit[key][0] += (m[win] & tgt).sum(); hit[key][1] += tgt.sum()
                fp[key].append((m[win] & clean).sum() / max(clean.sum(), 1))
            if amp in (3, None) and kind not in examples and tgt.sum() > 0:
                examples[kind] = (z, A, prob, cl_m)
        for key in ("nn", "cl"):
            res[kind][key].append(hit[key][0] / max(hit[key][1], 1))
    print(kind, "NN", np.round(res[kind]["nn"], 2), "classical", np.round(res[kind]["cl"], 2), flush=True)

# clean segments (no injection): false flags
for rep in range(60):
    st = streams[rng.choice(va)]; s = int(rng.integers(0, len(st) - SEG)); P = st[s:s + SEG].astype(float)
    z, _ = H.zscore(P); real = H.classical_flags(z)
    nn_m = H.make_mask(P, THR, sky_stream=("ant" in names[0]))[0]
    fp["nn"].append((nn_m & ~real).mean()); fp["cl"].append(0.0)
fpr = {k: float(np.mean(v)) for k, v in fp.items()}
print("false-flag rate", fpr)

# real data, whole files
real_rows = []
for n_, st in zip(names, streams):
    z, _ = H.zscore(st.astype(float))
    nn_m = H.clean_waterfall(st.astype(float), THR, sky_stream=n_.endswith(":ant"))[1]; cl_m = H.classical_flags(z)
    real_rows.append(dict(stream=n_.split("SAWB_")[1], nn_pct=float(nn_m.mean() * 100), cl_pct=float(cl_m.mean() * 100),
                          both_pct=float((nn_m & cl_m).mean() * 100)))
print("real data: NN %.4f%%  classical %.4f%%" % (np.mean([r["nn_pct"] for r in real_rows]), np.mean([r["cl_pct"] for r in real_rows])))

json.dump(dict(threshold=THR, amplitudes=AMPS, recall=res, false_flag_rate=fpr, real=real_rows,
               holdout=list(TR.HOLDOUT)), open(os.path.join(HERE, "evaluation.json"), "w"), indent=1)

# ----------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(18, 15))
gs = fig.add_gridspec(4, 4, height_ratios=[1.1, 1, 1, 1])
ax = fig.add_subplot(gs[0, :2])
for i, kind in enumerate(k for k in KINDS if k != "weak"):
    ax.plot(AMPS, res[kind]["nn"], "-o", color=f"C{i}", label=f"{kind} – network")
    ax.plot(AMPS, res[kind]["cl"], "--", color=f"C{i}", alpha=.7)
ax.set_xscale("log"); ax.set_xlabel("interference strength [noise σ per pixel]"); ax.set_ylabel("fraction of RFI pixels found")
ax.set_title("Detection on held-out files: network (solid) vs classical 6σ flagger (dashed)")
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3); ax.set_ylim(0, 1.02)
ax = fig.add_subplot(gs[0, 2])
ax.bar(["network", "classical"], [res["weak"]["nn"][0], res["weak"]["cl"][0]], color=["C0", "C7"])
ax.set_title("weak persistent carriers\n(0.6–2.5 σ per pixel)"); ax.set_ylabel("fraction found"); ax.set_ylim(0, 1)
ax = fig.add_subplot(gs[0, 3])
rr = real_rows
ax.scatter([r["cl_pct"] for r in rr], [r["nn_pct"] for r in rr], s=14)
mx = max(max(r["cl_pct"] for r in rr), max(r["nn_pct"] for r in rr)) * 1.1
ax.plot([0, mx], [0, mx], "k:", lw=.8)
ax.set_xlabel("classical: % pixels flagged"); ax.set_ylabel("network: % pixels flagged")
ax.set_title(f"Your real data (62 streams)\nfalse flags on clean data: network {fpr['nn']*100:.3f}%")
for row, kind in enumerate([k for k in ("carrier", "intermittent", "drift", "broadband", "partband", "spikes") if k in examples][:3]):
    z, A, prob, cl = examples[kind]
    for c, (img, ttl, kw) in enumerate(((np.clip(z, -8, 8), "residual z (input)", dict(cmap="RdBu_r", vmin=-8, vmax=8)),
                                        (np.abs(A) >= 1, "injected (truth)", dict(cmap="gray_r")),
                                        (prob, "network probability", dict(cmap="magma", vmin=0, vmax=1)),
                                        (cl, "classical flags", dict(cmap="gray_r")))):
        a_ = fig.add_subplot(gs[row + 1, c]); a_.imshow(img.T, aspect="auto", origin="lower", interpolation="nearest", **kw)
        a_.set_title(f"{kind}: {ttl}", fontsize=10); a_.set_xticks([]); a_.set_yticks([])
fig.suptitle("Neural-network RFI detection, tested on LRO-H1 files it never saw in training", fontsize=15, weight="bold")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "rfi_nn_evaluation.png"), dpi=90)
print("saved figure")
