// hi_rfi_clean.hpp V1.1_121226 - neural-network RFI detection and removal for hydrogen-line drift scans.
//
// C++17 port of hi_rfi_clean.py v1.1 (same network, same weights, same rules). Header-only,
// no dependencies beyond the C++ standard library. Optional OpenMP speeds up the network
// (compile with /openmp or -fopenmp); without it everything still works single-threaded.
//
//   #include "hi_rfi_clean.hpp"
//   HiRfi::Cleaner cleaner;                       // network weights are compiled in
//   HiRfi::Result r = cleaner.clean(power, nSpectra, nChannels);   // power: row-major [spectrum][channel]
//   r.cleaned[i*nChannels+c], r.mask[...], r.bad[i]
//
// Input is LINEAR POWER (ezCol stores RMS voltage: power = value^2), one block of consecutive spectra
// of one stream (antenna OR reference, never mixed), oldest first. Use Options::skyStream = true for
// the antenna stream (protects narrow hydrogen lines), false for a reference / cold-load stream.
// Blocks of at least ~64 spectra work best; fewer than 8 spectra are returned unchanged.
//
// Define HIRFI_NO_EMBEDDED_WEIGHTS before including to leave the weights out of your program and
// load rfi_unet_weights.bin with Cleaner::loadWeights() instead.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef HIRFI_NO_EMBEDDED_WEIGHTS
#include "rfi_unet_weights.h"
#endif

namespace HiRfi {

static const char* const kVersion = "V1.1_121226";   // version_date (DDMMYY)

struct Options {
    double threshold = -1.0;     // network probability needed to flag a pixel; < 0 = calibrated value (0.796)
    int window = 21;             // spectra in the running median (sky model)
    double badFraction = 0.08;   // a spectrum with more than this fraction of channels flagged is flagged whole
    int edge = 0;                // channels at each band edge never flagged
    bool skyStream = true;       // true for the antenna stream (hydrogen protection), false for reference
    bool repair = true;          // fill flagged pixels (false: return the input unchanged in `cleaned`)
    // Hydrogen band (optional): nSpectra x nChannels, 1 where Galactic HI may be (see HiRfi::Sky::hiBand).
    // Inside it only strong flags (|z| > strongSigma, plus their guard channel) and whole bad spectra are kept,
    // so bright, changing hydrogen emission is never "repaired". Use it for the antenna stream only.
    const uint8_t* hiBand = nullptr;
    double strongSigma = 7.0;
};

struct Result {
    int nSpectra = 0, nChannels = 0;
    std::vector<double> cleaned;   // repaired power, same layout as input
    std::vector<uint8_t> mask;     // 1 = flagged pixel
    std::vector<float> prob;       // network RFI probability 0..1
    std::vector<uint8_t> bad;      // 1 = whole spectrum flagged (per spectrum)
    int hiReleased = 0;            // flags removed by the hydrogen protection (Options::hiBand)
    double flaggedPercent() const {
        size_t n = 0; for (auto m : mask) n += m;
        return mask.empty() ? 0.0 : 100.0 * double(n) / double(mask.size());
    }
    int badSpectra() const { int n = 0; for (auto b : bad) n += b; return n; }
};

namespace detail {

// ---------------------------------------------------------------- small helpers (numpy/scipy semantics)
inline double medianOf(std::vector<double>& v) {          // numpy median: mean of the two middle values
    const size_t n = v.size();
    if (n == 0) return 0.0;
    const size_t h = n / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    double hi = v[h];
    if (n % 2) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + h);
    return 0.5 * (lo + hi);
}
inline int clampi(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }
inline int reflect(int i, int n) {                         // numpy 'reflect' (edge not repeated)
    if (n == 1) return 0;
    while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; }
    return i;
}
inline int oddWindow(int window, int T) { return std::min(window, std::max(3, (T / 2) * 2 - 1)); }

// scipy.ndimage.median_filter(A, size=(w,1), mode="nearest") on a T x F row-major array
inline std::vector<double> medfiltTime(const std::vector<double>& A, int T, int F, int w) {
    std::vector<double> out(A.size()), col(T), buf(w);
    const int h = w / 2;
    for (int c = 0; c < F; ++c) {
        for (int t = 0; t < T; ++t) col[t] = A[size_t(t) * F + c];
        for (int t = 0; t < T; ++t) {
            for (int j = -h; j <= h; ++j) buf[j + h] = col[clampi(t + j, T)];
            out[size_t(t) * F + c] = medianOf(buf);
        }
    }
    return out;
}
// median_filter(A, size=(1,w), mode="nearest")
inline std::vector<double> medfiltFreq(const std::vector<double>& A, int T, int F, int w) {
    std::vector<double> out(A.size()), buf(w);
    const int h = w / 2;
    for (int t = 0; t < T; ++t) {
        const double* row = &A[size_t(t) * F];
        for (int c = 0; c < F; ++c) {
            for (int j = -h; j <= h; ++j) buf[j + h] = row[clampi(c + j, F)];
            out[size_t(t) * F + c] = medianOf(buf);
        }
    }
    return out;
}
// median over time of each channel
inline std::vector<double> medianOverTime(const std::vector<double>& A, int T, int F) {
    std::vector<double> m(F), col(T);
    for (int c = 0; c < F; ++c) {
        for (int t = 0; t < T; ++t) col[t] = A[size_t(t) * F + c];
        m[c] = medianOf(col);
    }
    return m;
}
// scipy.ndimage.uniform_filter1d(x, w, axis=0, mode="nearest") for odd w, on a 0/1 T x F mask
inline std::vector<double> boxTime(const std::vector<uint8_t>& M, int T, int F, int w) {
    std::vector<double> out(M.size());
    const int h = w / 2;
    for (int c = 0; c < F; ++c)
        for (int t = 0; t < T; ++t) {
            int s = 0;
            for (int j = -h; j <= h; ++j) s += M[size_t(clampi(t + j, T)) * F + c];
            out[size_t(t) * F + c] = double(s) / w;
        }
    return out;
}
// np.interp(x, xp, fp): linear, clamped to the end values
inline double interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
    if (x <= xp.front()) return fp.front();
    if (x >= xp.back()) return fp.back();
    size_t k = std::upper_bound(xp.begin(), xp.end(), x) - xp.begin();
    double x0 = xp[k - 1], x1 = xp[k];
    return fp[k - 1] + (fp[k] - fp[k - 1]) * (x - x0) / (x1 - x0);
}

// ---------------------------------------------------------------- residual waterfalls
// z: power / running time-median - 1, minus a 15-channel frequency median, scaled by per-channel MAD
inline std::vector<float> zscore(const std::vector<double>& P, int T, int F, int window) {
    const int w = oddWindow(window, T);
    std::vector<double> sm = medfiltTime(P, T, F, w), r(P.size());
    for (size_t i = 0; i < P.size(); ++i) r[i] = P[i] / std::max(sm[i], 1e-30) - 1.0;
    std::vector<double> rf = medfiltFreq(r, T, F, 15);
    for (size_t i = 0; i < r.size(); ++i) r[i] -= rf[i];
    std::vector<double> a(r.size());
    for (size_t i = 0; i < r.size(); ++i) a[i] = std::fabs(r[i]);
    std::vector<double> mad = medianOverTime(a, T, F);
    std::vector<float> z(r.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < F; ++c)
            z[size_t(t) * F + c] = float(r[size_t(t) * F + c] / (mad[c] * 1.4826 + 1e-9));
    return z;
}
// q: power / 15-channel frequency median - 1, scaled by noise from spectrum-to-spectrum differences
inline std::vector<float> freqResidual(const std::vector<double>& P, int T, int F) {
    std::vector<double> mf = medfiltFreq(P, T, F, 15), q(P.size());
    for (size_t i = 0; i < P.size(); ++i) q[i] = P[i] / std::max(mf[i], 1e-30) - 1.0;
    // spectrum-to-spectrum differences (a single spectrum uses itself, as the Python version does)
    const int Td = T > 1 ? T - 1 : 1;
    std::vector<double> dq(size_t(Td) * F), sig(F);
    if (T > 1) {
        for (int t = 0; t < Td; ++t)
            for (int c = 0; c < F; ++c) dq[size_t(t) * F + c] = q[size_t(t + 1) * F + c] - q[size_t(t) * F + c];
    } else {
        dq = q;
    }
    std::vector<double> md = medianOverTime(dq, Td, F);
    for (int t = 0; t < Td; ++t)
        for (int c = 0; c < F; ++c) dq[size_t(t) * F + c] = std::fabs(dq[size_t(t) * F + c] - md[c]);
    std::vector<double> m2 = medianOverTime(dq, Td, F);
    for (int c = 0; c < F; ++c) sig[c] = m2[c] * 1.4826 / std::sqrt(2.0) + 1e-9;
    std::vector<float> out(q.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < F; ++c) out[size_t(t) * F + c] = float(q[size_t(t) * F + c] / sig[c]);
    return out;
}

// ---------------------------------------------------------------- the U-Net
struct Tensor {
    int C = 0, H = 0, W = 0;
    std::vector<float> d;
    Tensor() = default;
    Tensor(int c, int h, int w) : C(c), H(h), W(w), d(size_t(c) * h * w, 0.0f) {}
    float* ch(int c) { return &d[size_t(c) * H * W]; }
    const float* ch(int c) const { return &d[size_t(c) * H * W]; }
};

struct ConvBN {                       // 3x3 conv + batch norm (folded to scale/shift) + ReLU
    int in = 0, out = 0;
    std::vector<float> w, b, scale, shift;
};
struct Block { ConvBN a, b; };

inline Tensor conv3x3BnRelu(const Tensor& x, const ConvBN& L) {
    const int H = x.H, W = x.W, Hp = H + 2, Wp = W + 2;
    Tensor pad(x.C, Hp, Wp);                                   // reflect padding by one pixel
    for (int c = 0; c < x.C; ++c) {
        const float* s = x.ch(c); float* p = pad.ch(c);
        for (int y = 0; y < Hp; ++y) {
            const float* sr = s + size_t(reflect(y - 1, H)) * W;
            float* pr = p + size_t(y) * Wp;
            for (int xx = 0; xx < Wp; ++xx) pr[xx] = sr[reflect(xx - 1, W)];
        }
    }
    Tensor out(L.out, H, W);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int o = 0; o < L.out; ++o) {
        float* od = out.ch(o);
        std::fill(od, od + size_t(H) * W, L.b[o]);
        for (int c = 0; c < L.in; ++c) {
            const float* p = pad.ch(c);
            const float* k = &L.w[(size_t(o) * L.in + c) * 9];
            for (int ky = 0; ky < 3; ++ky)
                for (int kx = 0; kx < 3; ++kx) {
                    const float wv = k[ky * 3 + kx];
                    for (int y = 0; y < H; ++y) {
                        const float* pr = p + size_t(y + ky) * Wp + kx;
                        float* orow = od + size_t(y) * W;
                        for (int xx = 0; xx < W; ++xx) orow[xx] += wv * pr[xx];
                    }
                }
        }
        const float sc = L.scale[o], sh = L.shift[o];
        for (size_t i = 0; i < size_t(H) * W; ++i) { float v = od[i] * sc + sh; od[i] = v > 0.f ? v : 0.f; }
    }
    return out;
}
inline Tensor runBlock(const Tensor& x, const Block& B) { return conv3x3BnRelu(conv3x3BnRelu(x, B.a), B.b); }

inline Tensor maxPool2(const Tensor& x) {
    Tensor o(x.C, x.H / 2, x.W / 2);
    for (int c = 0; c < x.C; ++c) {
        const float* s = x.ch(c); float* d = o.ch(c);
        for (int y = 0; y < o.H; ++y)
            for (int xx = 0; xx < o.W; ++xx) {
                const float* a = s + size_t(2 * y) * x.W + 2 * xx;
                d[size_t(y) * o.W + xx] = std::max(std::max(a[0], a[1]), std::max(a[x.W], a[x.W + 1]));
            }
    }
    return o;
}
// nearest 2x upsample to (H,W), replicating the last row/column if the target is larger; then concat with skip
inline Tensor upConcat(const Tensor& low, const Tensor& skip) {
    const int H = skip.H, W = skip.W;
    Tensor o(low.C + skip.C, H, W);
    for (int c = 0; c < low.C; ++c) {
        const float* s = low.ch(c); float* d = o.ch(c);
        for (int y = 0; y < H; ++y) {
            const float* sr = s + size_t(std::min(y / 2, low.H - 1)) * low.W;
            for (int xx = 0; xx < W; ++xx) d[size_t(y) * W + xx] = sr[std::min(xx / 2, low.W - 1)];
        }
    }
    std::memcpy(o.ch(low.C), skip.d.data(), skip.d.size() * sizeof(float));
    return o;
}

}  // namespace detail

// ===================================================================== public class
class Cleaner {
public:
    // Uses the compiled-in weights (unless HIRFI_NO_EMBEDDED_WEIGHTS is defined).
    Cleaner() {
#ifndef HIRFI_NO_EMBEDDED_WEIGHTS
        setWeights(Embedded::kWeights, Embedded::kCount, Embedded::kInputs,
                   Embedded::kWidth1, Embedded::kWidth2, Embedded::kWidth3, Embedded::kThreshold);
#endif
    }

    // Load rfi_unet_weights.bin written by export_weights.py (e.g. after retraining on your own data).
    bool loadWeights(const std::string& path, std::string* error = nullptr) {
        std::ifstream f(path, std::ios::binary);
        auto fail = [&](const char* m) { if (error) *error = m; return false; };
        if (!f) return fail("cannot open weights file");
        char magic[4]; int32_t hdr[6]; float thr;
        f.read(magic, 4); f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)); f.read(reinterpret_cast<char*>(&thr), 4);
        if (!f || std::memcmp(magic, "HIRF", 4) != 0 || hdr[0] != 1) return fail("not a hi_rfi_clean weights file");
        std::vector<float> w(static_cast<size_t>(hdr[5]));
        f.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size() * sizeof(float)));
        if (!f) return fail("weights file is truncated");
        try { setWeights(w.data(), hdr[5], hdr[1], hdr[2], hdr[3], hdr[4], thr); }
        catch (const std::exception& e) { if (error) *error = e.what(); return false; }
        return true;
    }

    bool ready() const { return ready_; }
    double threshold() const { return threshold_; }

    // RFI probability (0..1) for every pixel of a block of linear power spectra.
    std::vector<float> probability(const double* power, int nSpectra, int nChannels, int window = 21) const {
        std::vector<float> z;
        return detect(std::vector<double>(power, power + size_t(nSpectra) * nChannels), nSpectra, nChannels, window, z);
    }

    // Full cleaning: gain-step removal, network detection, hydrogen protection, spike rule,
    // guard channels, bad-spectrum flagging and repair. Mirrors clean_waterfall() in hi_rfi_clean.py.
    Result clean(const double* power, int nSpectra, int nChannels, const Options& opt = Options()) const {
        if (!ready_) throw std::runtime_error("HiRfi: no network weights loaded");
        const int T = nSpectra, F = nChannels;
        Result r; r.nSpectra = T; r.nChannels = F;
        r.cleaned.assign(power, power + size_t(T) * F);
        r.mask.assign(size_t(T) * F, 0); r.prob.assign(size_t(T) * F, 0.f); r.bad.assign(T, 0);
        if (T < 8 || F < 16) return r;
        const double thr = opt.threshold < 0 ? threshold_ : opt.threshold;
        // 1. receiver gain steps: per-spectrum level vs the file's median spectrum, 5-spectrum running median
        std::vector<double> g = gainTrack(r.cleaned, T, F), Pn(r.cleaned.size());
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < F; ++c) Pn[size_t(t) * F + c] = r.cleaned[size_t(t) * F + c] / g[t];
        // 2-3. network + rules
        std::vector<float> z;
        r.prob = detect(Pn, T, F, opt.window, z);
        makeMask(r.prob, z, T, F, thr, opt.window, opt.skyStream, r.mask);
        if (opt.edge > 0)
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < F; ++c)
                    if (c < opt.edge || c >= F - opt.edge) r.mask[size_t(t) * F + c] = 0;
        for (int t = 0; t < T; ++t) {
            int n = 0; for (int c = 0; c < F; ++c) n += r.mask[size_t(t) * F + c];
            if (double(n) / F > opt.badFraction) {
                r.bad[t] = 1;
                std::fill(r.mask.begin() + size_t(t) * F, r.mask.begin() + size_t(t + 1) * F, uint8_t(1));
            }
        }
        // hydrogen protection (Python: process_file -> protect_hi)
        if (opt.hiBand && std::any_of(opt.hiBand, opt.hiBand + size_t(T) * F, [](uint8_t v) { return v != 0; })) {
            std::vector<float> z0 = detail::zscore(Pn, T, F, opt.window);
            std::vector<uint8_t> hit(r.mask.size());
            for (size_t i = 0; i < hit.size(); ++i) hit[i] = r.mask[i] && std::fabs(z0[i]) > opt.strongSigma;
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < F; ++c) {
                    const size_t i = size_t(t) * F + c;
                    const bool strong = (hit[i] || (c > 0 && hit[i - 1]) || (c < F - 1 && hit[i + 1])) && r.mask[i];
                    const bool keep = !opt.hiBand[i] || strong || r.bad[t];
                    if (!keep && r.mask[i]) { r.mask[i] = 0; ++r.hiReleased; }
                }
        }
        // 4. repair
        if (opt.repair) {
            std::vector<double> rep = repair(Pn, r.mask, T, F, opt.window);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < F; ++c) r.cleaned[size_t(t) * F + c] = rep[size_t(t) * F + c] * g[t];
        }
        return r;
    }

    // Convenience: ezCol-style RMS voltages in, voltages out (power = v^2).
    Result cleanVoltages(const double* volts, int nSpectra, int nChannels, const Options& opt = Options()) const {
        std::vector<double> p(size_t(nSpectra) * nChannels);
        for (size_t i = 0; i < p.size(); ++i) p[i] = volts[i] * volts[i];
        Result r = clean(p.data(), nSpectra, nChannels, opt);
        for (auto& v : r.cleaned) v = std::sqrt(std::max(v, 0.0));
        return r;
    }

    static constexpr double kSpikeSigma = 7.0;     // isolated spikes added to the network's flags
    static constexpr double kSteadyPersist = 0.8;  // sky stream: steady flags kept only if this persistent

private:
    bool ready_ = false;
    double threshold_ = 0.5;
    int inputs_ = 3;
    detail::Block e1_, e2_, e3_, d2_, d1_;
    std::vector<float> outW_; float outB_ = 0.f;

    void setWeights(const float* w, int count, int inputs, int w1, int w2, int w3, float thr) {
        size_t pos = 0;
        auto take = [&](size_t n) {
            if (pos + n > size_t(count)) throw std::runtime_error("HiRfi: weights do not match the network layout");
            std::vector<float> v(w + pos, w + pos + n); pos += n; return v;
        };
        auto conv = [&](int in, int out) {
            detail::ConvBN L; L.in = in; L.out = out;
            L.w = take(size_t(out) * in * 9); L.b = take(out);
            std::vector<float> gm = take(out), bt = take(out), mu = take(out), var = take(out);
            L.scale.resize(out); L.shift.resize(out);
            for (int o = 0; o < out; ++o) {
                L.scale[o] = gm[o] / std::sqrt(var[o] + 1e-5f);
                L.shift[o] = bt[o] - mu[o] * L.scale[o];
            }
            return L;
        };
        auto block = [&](int in, int out) { detail::Block B; B.a = conv(in, out); B.b = conv(out, out); return B; };
        inputs_ = inputs;
        e1_ = block(inputs, w1); e2_ = block(w1, w2); e3_ = block(w2, w3);
        d2_ = block(w3 + w2, w2); d1_ = block(w2 + w1, w1);
        outW_ = take(w1); outB_ = take(1)[0];
        if (pos != size_t(count)) throw std::runtime_error("HiRfi: weights do not match the network layout");
        threshold_ = thr; ready_ = true;
    }

    static std::vector<double> gainTrack(const std::vector<double>& P, int T, int F) {
        std::vector<double> ref = detail::medianOverTime(P, T, F), g(T), row(F);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < F; ++c) row[c] = P[size_t(t) * F + c] / std::max(ref[c], 1e-30);
            g[t] = detail::medianOf(row);
        }
        const int n = std::min(5, T > 2 ? (T / 2) * 2 - 1 : 1);
        std::vector<double> out = detail::medfiltTime(g, T, 1, n);
        for (auto& v : out) if (!(v > 0)) v = 1.0;               // guard against empty spectra
        return out;
    }

    // network probability for a T x F waterfall (overlapping 256-spectrum tiles, Hanning-weighted)
    std::vector<float> unetProb(const std::vector<float>& z, const std::vector<float>& q, int T, int F) const {
        const int tile = 256;
        std::vector<float> prob(size_t(T) * F, 0.f), wsum(T, 0.f);
        std::vector<int> starts;
        for (int s = 0; s <= std::max(T - tile, 0); s += tile / 2) starts.push_back(s);
        if (starts.back() + tile < T) starts.push_back(T - tile);
        for (int s : starts) {
            const int n = std::min(tile, T - s);
            detail::Tensor x(inputs_, n, F);
            for (int t = 0; t < n; ++t)
                for (int c = 0; c < F; ++c) {
                    const size_t i = size_t(s + t) * F + c, j = size_t(t) * F + c;
                    const float zc = std::min(60.f, std::max(-60.f, z[i]));
                    const float qc = std::min(60.f, std::max(-60.f, q[i]));
                    x.ch(0)[j] = zc / 10.0f;
                    x.ch(1)[j] = std::log1p(std::fabs(zc)) / 3.0f * float((zc > 0) - (zc < 0));
                    x.ch(2)[j] = qc / 10.0f;
                }
            detail::Tensor a1 = detail::runBlock(x, e1_);
            detail::Tensor a2 = detail::runBlock(detail::maxPool2(a1), e2_);
            detail::Tensor a3 = detail::runBlock(detail::maxPool2(a2), e3_);
            detail::Tensor b2 = detail::runBlock(detail::upConcat(a3, a2), d2_);
            detail::Tensor b1 = detail::runBlock(detail::upConcat(b2, a1), d1_);
            for (int t = 0; t < n; ++t) {
                const float wt = float(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * (t + 1) / (n + 1))) + 1e-3f;
                for (int c = 0; c < F; ++c) {
                    float lg = outB_;
                    for (int k = 0; k < b1.C; ++k) lg += b1.ch(k)[size_t(t) * F + c] * outW_[k];
                    prob[size_t(s + t) * F + c] += wt / (1.0f + std::exp(-lg));
                }
                wsum[s + t] += wt;
            }
        }
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < F; ++c) prob[size_t(t) * F + c] /= std::max(wsum[t], 1e-9f);
        return prob;
    }

    // mirror-pad in time, residual waterfalls, network; returns prob and z for the original rows
    std::vector<float> detect(const std::vector<double>& P, int T, int F, int window, std::vector<float>& zOut) const {
        const int k = std::min(std::max(window, 16), T - 1), Tp = T + 2 * k;
        std::vector<double> Pp(size_t(Tp) * F);
        for (int t = 0; t < Tp; ++t)
            std::memcpy(&Pp[size_t(t) * F], &P[size_t(detail::reflect(t - k, T)) * F], sizeof(double) * F);
        std::vector<float> zp = detail::zscore(Pp, Tp, F, window);
        std::vector<float> qp = detail::freqResidual(Pp, Tp, F);
        std::vector<float> pp = unetProb(zp, qp, Tp, F);
        std::vector<float> prob(pp.begin() + size_t(k) * F, pp.begin() + size_t(k + T) * F);
        zOut.assign(zp.begin() + size_t(k) * F, zp.begin() + size_t(k + T) * F);
        return prob;
    }

    static void makeMask(const std::vector<float>& prob, const std::vector<float>& z, int T, int F,
                         double thr, int window, bool sky, std::vector<uint8_t>& mask) {
        for (size_t i = 0; i < prob.size(); ++i) mask[i] = prob[i] > thr;
        if (sky && T > window) {                       // hydrogen protection
            const int w = detail::oddWindow(window, T);
            std::vector<double> frac = detail::boxTime(mask, T, F, w);
            std::vector<uint8_t> steady(mask.size());
            std::vector<double> persist(F, 0.0);
            for (size_t i = 0; i < mask.size(); ++i) {
                steady[i] = frac[i] > 0.5 && std::fabs(z[i]) < 4.0f;
                persist[i % F] += steady[i];
            }
            for (int c = 0; c < F; ++c) persist[c] /= T;
            for (size_t i = 0; i < mask.size(); ++i)
                if (steady[i] && persist[i % F] < kSteadyPersist) mask[i] = 0;
        }
        for (size_t i = 0; i < mask.size(); ++i) if (std::fabs(z[i]) > kSpikeSigma) mask[i] = 1;
        std::vector<uint8_t> m0 = mask;                // +-1 channel guard band
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < F; ++c) {
                const size_t i = size_t(t) * F + c;
                mask[i] = m0[i] | (c > 0 ? m0[i - 1] : 0) | (c < F - 1 ? m0[i + 1] : 0);
            }
    }

    static std::vector<double> repair(const std::vector<double>& P, const std::vector<uint8_t>& mask,
                                      int T, int F, int window) {
        std::vector<double> out = P, xp, fp;
        for (int c = 0; c < F; ++c) {                  // interpolate in time between clean neighbours
            bool any = false;
            xp.clear(); fp.clear();
            for (int t = 0; t < T; ++t) {
                if (mask[size_t(t) * F + c]) any = true;
                else { xp.push_back(t); fp.push_back(P[size_t(t) * F + c]); }
            }
            if (!any || xp.empty()) continue;
            if (xp.size() == 1) {
                for (int t = 0; t < T; ++t) if (mask[size_t(t) * F + c]) out[size_t(t) * F + c] = fp[0];
                continue;
            }
            for (int t = 0; t < T; ++t)
                if (mask[size_t(t) * F + c]) out[size_t(t) * F + c] = detail::interp(t, xp, fp);
        }
        // channels flagged through most of the window: interpolate across frequency instead
        const int w = detail::oddWindow(window, T);
        std::vector<double> frac = detail::boxTime(mask, T, F, w);
        for (int t = 0; t < T; ++t) {
            bool anySteady = false;
            for (int c = 0; c < F; ++c) {
                const size_t i = size_t(t) * F + c;
                if (frac[i] > 0.5 && mask[i]) { anySteady = true; break; }
            }
            if (!anySteady) continue;
            xp.clear(); fp.clear();
            for (int c = 0; c < F; ++c)
                if (!mask[size_t(t) * F + c]) { xp.push_back(c); fp.push_back(out[size_t(t) * F + c]); }
            if (xp.size() <= 2) continue;
            for (int c = 0; c < F; ++c) {
                const size_t i = size_t(t) * F + c;
                if (frac[i] > 0.5 && mask[i]) out[i] = detail::interp(c, xp, fp);
            }
        }
        return out;
    }
};


// ===================================================================== sky position and hydrogen band
// Where Galactic HI can appear in each spectrum of a fixed-pointing (drift-scan) telescope, from the site,
// pointing, observing times and channel frequencies. Mirrors hi_band() in hi_rfi_clean.py (accuracy ~0.05 deg,
// ~0.1 km/s; refraction, nutation and aberration ignored - far finer than a small dish's beam).
namespace Sky {

static const double kFHI = 1420.405751768;     // MHz
static const double kC = 299792.458;           // km/s
static const double kPi = 3.14159265358979323846;
inline double rad(double d) { return d * kPi / 180.0; }
inline double deg(double r) { return r * 180.0 / kPi; }
inline double mod360(double x) { x = std::fmod(x, 360.0); return x < 0 ? x + 360.0 : x; }

// "YYYY-MM-DDTHH:MM:SS[.fff][Z]" (UTC) -> Julian date. Returns false if it cannot be read.
inline bool isoToJD(const std::string& s, double& jd) {
    int Y, M, D, h, m; double sec = 0;
    if (std::sscanf(s.c_str(), "%d-%d-%dT%d:%d:%lf", &Y, &M, &D, &h, &m, &sec) < 5) return false;
    sec = std::floor(sec * 1000.0 + 1e-6) / 1000.0;                 // millisecond resolution, as numpy datetime64[ms]
    const int y = Y - (M <= 2), era = (y >= 0 ? y : y - 399) / 400;  // days from civil (proleptic Gregorian)
    const unsigned yoe = unsigned(y - era * 400);
    const unsigned doy = (153 * (M + (M > 2 ? -3 : 9)) + 2) / 5 + D - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const long days = long(era) * 146097 + long(doe) - 719468;      // days since 1970-01-01
    jd = 2440587.5 + double(days) + (h * 3600.0 + m * 60.0 + sec) / 86400.0;
    return true;
}

inline void precessToJ2000(double ra, double dec, double jd, double& ra0, double& dec0) {
    const double T = (jd - 2451545.0) / 36525.0;
    const double zeta = rad((2306.2181 * T + 0.30188 * T * T) / 3600), z = rad((2306.2181 * T + 1.09468 * T * T) / 3600);
    const double th = rad((2004.3109 * T - 0.42665 * T * T) / 3600);
    const double r = rad(ra), d = rad(dec);
    const double x = std::cos(d) * std::cos(r), y = std::cos(d) * std::sin(r), w = std::sin(d);
    const double cz = std::cos(zeta), sz = std::sin(zeta), cZ = std::cos(z), sZ = std::sin(z), ct = std::cos(th), st = std::sin(th);
    const double m[3][3] = {{cZ * ct * cz - sZ * sz, -cZ * ct * sz - sZ * cz, -cZ * st},
                            {sZ * ct * cz + cZ * sz, -sZ * ct * sz + cZ * cz, -sZ * st},
                            {st * cz, -st * sz, ct}};
    const double X = m[0][0] * x + m[1][0] * y + m[2][0] * w;
    const double Y = m[0][1] * x + m[1][1] * y + m[2][1] * w;
    const double W = m[0][2] * x + m[1][2] * y + m[2][2] * w;
    ra0 = mod360(deg(std::atan2(Y, X)));
    dec0 = deg(std::asin(std::max(-1.0, std::min(1.0, W))));
}

inline void radecToGalactic(double ra, double dec, double& l, double& b) {
    const double r = rad(ra), d = rad(dec);
    const double v[3] = {std::cos(d) * std::cos(r), std::cos(d) * std::sin(r), std::sin(d)};
    static const double M[3][3] = {{-0.0548755604, -0.8734370902, -0.4838350155},
                                   {0.4941094279, -0.4448296300, 0.7469822445},
                                   {-0.8676661490, -0.1980763734, 0.4559837762}};
    double g[3];
    for (int i = 0; i < 3; ++i) g[i] = M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2];
    l = mod360(deg(std::atan2(g[1], g[0])));
    b = deg(std::asin(std::max(-1.0, std::min(1.0, g[2]))));
}

struct Position { double ra, dec, l, b, hourAngle; };   // J2000 RA/Dec, Galactic l/b, hour angle (all degrees)

inline Position skyPosition(double jd, double lat, double lon, double az, double el) {
    const double gmst = std::fmod(280.46061837 + 360.98564736629 * (jd - 2451545.0), 360.0);
    const double lst = rad(gmst + lon), A = rad(az), E = rad(el), phi = rad(lat);
    const double dec = std::asin(std::sin(E) * std::sin(phi) + std::cos(E) * std::cos(phi) * std::cos(A));
    const double H = std::atan2(-std::sin(A) * std::cos(E), std::sin(E) * std::cos(phi) - std::cos(E) * std::sin(phi) * std::cos(A));
    Position p;
    precessToJ2000(mod360(deg(lst - H)), deg(dec), jd, p.ra, p.dec);
    radecToGalactic(p.ra, p.dec, p.l, p.b);
    p.hourAngle = deg(H);
    return p;
}

inline void sunVector(double jd, double v[3]) {          // geocentric Sun, AU, J2000 equatorial (low precision)
    const double n = jd - 2451545.0;
    const double L = rad(mod360(280.460 + 0.9856474 * n)), g = rad(mod360(357.528 + 0.9856003 * n));
    const double lam = L + rad(1.915) * std::sin(g) + rad(0.020) * std::sin(2 * g);
    const double R = 1.00014 - 0.01671 * std::cos(g) - 0.00014 * std::cos(2 * g);
    const double eps = rad(23.439 - 4e-7 * n);
    v[0] = R * std::cos(lam); v[1] = R * std::cos(eps) * std::sin(lam); v[2] = R * std::sin(eps) * std::sin(lam);
}

// km/s to add to a topocentric radial velocity to get the LSR velocity (orbit + rotation + standard solar motion)
inline double vlsrCorrection(double jd, double ra, double dec, double lat, double hourAngleDeg) {
    const double r = rad(ra), d = rad(dec);
    const double n[3] = {std::cos(d) * std::cos(r), std::cos(d) * std::sin(r), std::sin(d)};
    double a[3], b[3];
    sunVector(jd + 0.5, a); sunVector(jd - 0.5, b);
    double vorb = 0;
    for (int i = 0; i < 3; ++i) vorb += -(a[i] - b[i]) * 1731.456837 * n[i];
    const double vrot = -0.46510 * std::cos(rad(lat)) * std::cos(d) * std::sin(rad(hourAngleDeg));
    const double ar = rad(270.95939), ad = rad(30.00467);
    const double vsun = 20.0 * (std::sin(d) * std::sin(ad) + std::cos(d) * std::cos(ad) * std::cos(r - ar));
    return vorb + vrot + vsun;
}

// generous LSR velocity range that may hold Galactic HI toward (l, b): flat rotation curve to 30 kpc, +- margin
inline void hiVelocityWindow(double l, double b, double margin, double& lo, double& hi,
                             double R0 = 8.2, double V0 = 220.0) {
    const double lr = rad(l), br = rad(b);
    const double zmax = std::fabs(b) < 10 ? 4.0 : 2.5;
    const double dmax = std::min(30.0, zmax / std::max(std::sin(std::fabs(br)), 1e-3));
    double vmin = 1e300, vmax = -1e300;
    for (int k = 0; k < 400; ++k) {
        const double dd = dmax * k / 399.0 * std::cos(br);
        const double R = std::sqrt(R0 * R0 + dd * dd - 2 * R0 * dd * std::cos(lr));
        const double v = (V0 * R0 / std::max(R, 0.5) - V0) * std::sin(lr) * std::cos(br);
        vmin = std::min(vmin, v); vmax = std::max(vmax, v);
    }
    lo = std::min(vmin, 0.0) - margin; hi = std::max(vmax, 0.0) + margin;
}

struct Station {                       // what is known about the observation (fill what you have)
    bool hasSite = false, hasPointing = false, hasFreq = false;
    double lat = 0, lon = 0;           // degrees, east longitude positive
    double az = 0, el = 0;             // fixed pointing, degrees
    double fmin = 0, fmax = 0;         // MHz of the first and last channel
};

inline bool parseRange(const std::string& s, double& a, double& b) {
    std::string t = s; std::replace(t.begin(), t.end(), ',', ':');
    if (std::sscanf(t.c_str(), "%lf:%lf", &a, &b) != 2) return false;
    if (a > b) std::swap(a, b);
    return true;
}

// Band of channels per spectrum where Galactic HI may be. protect:
//   "auto"            site + pointing + frequencies + times known -> per-spectrum LSR window from the sky position;
//                     frequencies only -> -180..+180 km/s; nothing known -> no protection
//   "off"             no protection          "sky"  as auto, but throws if something is missing
//   "channels:a:b"    channels a..b (0-based, inclusive)       "freq:f1:f2"  MHz
//   "velocity:v1:v2"  km/s (LSR if the sky position is known, otherwise topocentric)
// times: ISO-8601 UTC of each spectrum (may be empty: then no sky position). Returns nSpectra x nChannels; desc describes what was done.
// Same as hiBand() below, with the observing times given as Julian dates (UTC) instead of ISO strings.
inline std::vector<uint8_t> hiBandJD(int nSpectra, int nChannels, const std::string& protect, const Station& st,
                                     const std::vector<double>& julianDates, std::string& desc,
                                     double azOffset = 0.0, double margin = 45.0);

inline std::vector<uint8_t> hiBand(int nSpectra, int nChannels, const std::string& protect, const Station& st,
                                   const std::vector<std::string>& times, std::string& desc,
                                   double azOffset = 0.0, double margin = 45.0) {
    std::vector<double> jd;
    if (int(times.size()) == nSpectra) {
        jd.resize(times.size());
        for (size_t t = 0; t < times.size(); ++t)
            if (!isoToJD(times[t], jd[t])) { jd.clear(); break; }
    }
    return hiBandJD(nSpectra, nChannels, protect, st, jd, desc, azOffset, margin);
}

inline std::vector<uint8_t> hiBandJD(int nSpectra, int nChannels, const std::string& protect, const Station& st,
                                     const std::vector<double>& julianDates, std::string& desc,
                                     double azOffset, double margin) {
    const int T = nSpectra, F = nChannels;
    std::vector<uint8_t> band(size_t(T) * F, 0);
    std::string mode = protect, arg;
    const size_t colon = protect.find(':');
    if (colon != std::string::npos) { mode = protect.substr(0, colon); arg = protect.substr(colon + 1); }
    for (auto& ch : mode) ch = char(std::tolower((unsigned char)ch));
    if (mode.empty() || mode == "off" || mode == "none") { desc = "off"; return band; }
    std::vector<double> freqs;
    if (st.hasFreq && F > 1)
        for (int c = 0; c < F; ++c) freqs.push_back(st.fmin + (st.fmax - st.fmin) * c / (F - 1));
    double a = 0, b = 0;
    char buf[200];
    if (mode == "channels") {
        if (!parseRange(arg, a, b)) throw std::runtime_error("protect channels: give channels:a:b");
        for (int t = 0; t < T; ++t)
            for (int c = std::max(int(a), 0); c <= int(b) && c < F; ++c) band[size_t(t) * F + c] = 1;
        std::snprintf(buf, sizeof buf, "channels %d-%d", int(a), int(b)); desc = buf; return band;
    }
    if (mode == "freq" || mode == "frequency") {
        if (freqs.empty()) throw std::runtime_error("protect freq: the frequency of each channel is not known");
        if (!parseRange(arg, a, b)) throw std::runtime_error("protect freq: give freq:f1:f2");
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < F; ++c) band[size_t(t) * F + c] = freqs[c] >= a && freqs[c] <= b;
        std::snprintf(buf, sizeof buf, "%g-%g MHz", a, b); desc = buf; return band;
    }
    const std::vector<double>& jd = julianDates;
    const bool haveSky = st.hasSite && st.hasPointing && !freqs.empty() && int(jd.size()) == T;
    std::vector<double> vtopo;
    for (double f : freqs) vtopo.push_back((kFHI - f) / kFHI * kC);
    if (mode == "velocity" && !arg.empty()) {
        if (vtopo.empty()) throw std::runtime_error("protect velocity: the frequency of each channel is not known");
        if (!parseRange(arg, a, b)) throw std::runtime_error("protect velocity: give velocity:v1:v2");
        for (int t = 0; t < T; ++t) {
            double corr = 0;
            if (haveSky) {
                Position p = skyPosition(jd[t], st.lat, st.lon, st.az + azOffset, st.el);
                corr = vlsrCorrection(jd[t], p.ra, p.dec, st.lat, p.hourAngle);
            }
            for (int c = 0; c < F; ++c) { const double v = vtopo[c] + corr; band[size_t(t) * F + c] = v >= a && v <= b; }
        }
        std::snprintf(buf, sizeof buf, haveSky ? "LSR %g to %g km/s" : "topocentric %g to %g km/s", a, b);
        desc = buf; return band;
    }
    if (mode == "auto" || mode == "sky") {
        if (haveSky) {
            double lmin = 1e9, lmax = -1e9, bmin = 1e9, bmax = -1e9;
            for (int t = 0; t < T; ++t) {
                Position p = skyPosition(jd[t], st.lat, st.lon, st.az + azOffset, st.el);
                const double corr = vlsrCorrection(jd[t], p.ra, p.dec, st.lat, p.hourAngle);
                double lo, hi; hiVelocityWindow(p.l, p.b, margin, lo, hi);
                for (int c = 0; c < F; ++c) { const double v = vtopo[c] + corr; band[size_t(t) * F + c] = v >= lo && v <= hi; }
                lmin = std::min(lmin, p.l); lmax = std::max(lmax, p.l); bmin = std::min(bmin, p.b); bmax = std::max(bmax, p.b);
            }
            std::snprintf(buf, sizeof buf, "sky: Galactic HI window along the scan (l %.0f-%.0f deg, b %.0f to %.0f deg)",
                          lmin, lmax, bmin, bmax);
            desc = buf; return band;
        }
        if (mode == "sky") throw std::runtime_error("protect sky: needs site (lat/long), pointing (az/el), frequencies and times");
        if (!vtopo.empty()) {
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < F; ++c) band[size_t(t) * F + c] = std::fabs(vtopo[c]) <= 180;
            desc = "frequencies only: -180 to +180 km/s around 1420.406 MHz"; return band;
        }
        desc = "off (no frequency information - give --protect channels:a:b)"; return band;
    }
    throw std::runtime_error("unknown protect setting: " + protect);
}

}  // namespace Sky

}  // namespace HiRfi
