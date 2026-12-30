// hi_rfi_c_api.cpp V1.2_121226 - plain C interface to hi_rfi_clean.hpp, for building hi_rfi_clean.dll and calling it
// from C, C#, Delphi, VB, LabVIEW, Python ctypes etc.
// V1.2: adds hirfi_clean_ex (window, bad fraction and edge settable) - used by the GNU Radio blocks (hirfi_gr).
//
// C# example:
//   [DllImport("hi_rfi_clean.dll")] static extern IntPtr hirfi_create(string weightsPathOrNull);
//   [DllImport("hi_rfi_clean.dll")] static extern int hirfi_clean(IntPtr h, double[] power, int nSpectra,
//        int nChannels, int skyStream, double threshold, double[] cleanedOut, byte[] maskOut, byte[] badOut);
//   [DllImport("hi_rfi_clean.dll")] static extern void hirfi_destroy(IntPtr h);
#include "hi_rfi_clean.hpp"

#if defined(_WIN32)
#define HIRFI_EXPORT extern "C" __declspec(dllexport)
#else
#define HIRFI_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Create a cleaner. weights_bin: path to rfi_unet_weights.bin, or NULL/"" for the built-in weights.
// Returns NULL on failure.
HIRFI_EXPORT void* hirfi_create(const char* weights_bin) {
    try {
        auto* c = new HiRfi::Cleaner();
        if (weights_bin && *weights_bin && !c->loadWeights(weights_bin)) { delete c; return nullptr; }
        if (!c->ready()) { delete c; return nullptr; }
        return c;
    } catch (...) { return nullptr; }
}

HIRFI_EXPORT void hirfi_destroy(void* h) { delete static_cast<HiRfi::Cleaner*>(h); }

HIRFI_EXPORT double hirfi_default_threshold(void* h) {
    return h ? static_cast<HiRfi::Cleaner*>(h)->threshold() : -1.0;
}

HIRFI_EXPORT const char* hirfi_version() { return HiRfi::kVersion; }

// Clean one block of consecutive spectra of ONE stream.
//   power       nSpectra*nChannels linear power values, row-major (spectrum by spectrum)
//   sky_stream  1 = antenna/sky stream (protects hydrogen), 0 = reference stream
//   threshold   < 0 for the calibrated default
//   cleaned_out nSpectra*nChannels doubles (may be NULL)
//   mask_out    nSpectra*nChannels bytes, 1 = flagged (may be NULL)
//   bad_out     nSpectra bytes, 1 = whole spectrum bad (may be NULL)
// Returns the number of flagged pixels, or -1 on error.
HIRFI_EXPORT int hirfi_clean(void* h, const double* power, int nSpectra, int nChannels, int sky_stream,
                             double threshold, double* cleaned_out, unsigned char* mask_out,
                             unsigned char* bad_out) {
    if (!h || !power || nSpectra <= 0 || nChannels <= 0) return -1;
    try {
        HiRfi::Options o; o.skyStream = sky_stream != 0; o.threshold = threshold;
        HiRfi::Result r = static_cast<HiRfi::Cleaner*>(h)->clean(power, nSpectra, nChannels, o);
        int n = 0;
        for (size_t i = 0; i < r.mask.size(); ++i) {
            n += r.mask[i];
            if (cleaned_out) cleaned_out[i] = r.cleaned[i];
            if (mask_out) mask_out[i] = r.mask[i];
        }
        if (bad_out) for (int t = 0; t < nSpectra; ++t) bad_out[t] = r.bad[t];
        return n;
    } catch (...) { return -1; }
}

// Hydrogen band for the antenna stream: band_out (nSpectra*nChannels bytes) = 1 where Galactic HI may be.
//   protect      "auto", "sky", "off", "channels:a:b", "freq:f1:f2" or "velocity:v1:v2" (see hi_rfi_clean.hpp)
//   lat, lon     site in degrees (east positive); az, el fixed pointing in degrees; pass NaN for unknown
//   fmin, fmax   MHz of the first and last channel (NaN if unknown)
//   julian_dates UTC Julian date of each spectrum (NULL if unknown)
// Returns the number of band pixels, or -1 on error (e.g. "sky" without enough information).
HIRFI_EXPORT int hirfi_hi_band(int nSpectra, int nChannels, const char* protect, double lat, double lon,
                               double az, double el, double fmin, double fmax, const double* julian_dates,
                               unsigned char* band_out) {
    if (!band_out || nSpectra <= 0 || nChannels <= 0) return -1;
    try {
        HiRfi::Sky::Station st;
        st.hasSite = std::isfinite(lat) && std::isfinite(lon); st.lat = lat; st.lon = lon;
        st.hasPointing = std::isfinite(az) && std::isfinite(el); st.az = az; st.el = el;
        st.hasFreq = std::isfinite(fmin) && std::isfinite(fmax); st.fmin = fmin; st.fmax = fmax;
        std::vector<double> jd;
        if (julian_dates) jd.assign(julian_dates, julian_dates + nSpectra);
        std::string desc;
        std::vector<uint8_t> b = HiRfi::Sky::hiBandJD(nSpectra, nChannels, protect ? protect : "auto", st, jd, desc);
        int n = 0;
        for (size_t i = 0; i < b.size(); ++i) { band_out[i] = b[i]; n += b[i]; }
        return n;
    } catch (...) { return -1; }
}

// As hirfi_clean, with a hydrogen band from hirfi_hi_band (NULL = none) and the strong-flag level (e.g. 7).
HIRFI_EXPORT int hirfi_clean_hi(void* h, const double* power, int nSpectra, int nChannels, int sky_stream,
                                double threshold, const unsigned char* hi_band, double strong_sigma,
                                double* cleaned_out, unsigned char* mask_out, unsigned char* bad_out) {
    if (!h || !power || nSpectra <= 0 || nChannels <= 0) return -1;
    try {
        HiRfi::Options o; o.skyStream = sky_stream != 0; o.threshold = threshold;
        o.hiBand = hi_band; o.strongSigma = strong_sigma > 0 ? strong_sigma : 7.0;
        HiRfi::Result r = static_cast<HiRfi::Cleaner*>(h)->clean(power, nSpectra, nChannels, o);
        int n = 0;
        for (size_t i = 0; i < r.mask.size(); ++i) {
            n += r.mask[i];
            if (cleaned_out) cleaned_out[i] = r.cleaned[i];
            if (mask_out) mask_out[i] = r.mask[i];
        }
        if (bad_out) for (int t = 0; t < nSpectra; ++t) bad_out[t] = r.bad[t];
        return n;
    } catch (...) { return -1; }
}

// RFI probability (0..1) per pixel, written to prob_out (nSpectra*nChannels floats). Returns 0, or -1 on error.
HIRFI_EXPORT int hirfi_probability(void* h, const double* power, int nSpectra, int nChannels, float* prob_out) {
    if (!h || !power || !prob_out) return -1;
    try {
        std::vector<float> p = static_cast<HiRfi::Cleaner*>(h)->probability(power, nSpectra, nChannels);
        std::copy(p.begin(), p.end(), prob_out);
        return 0;
    } catch (...) { return -1; }
}

// As hirfi_clean_hi, with every option of HiRfi::Options settable (V1.2).
//   window        spectra in the running sky median (Python default 21)
//   bad_fraction  a spectrum with more than this fraction of channels flagged is flagged whole (0.08)
//   edge          channels at each band edge never flagged (0)
//   hi_band       hydrogen band from hirfi_hi_band, or NULL; strong_sigma: flags kept inside it (7)
//   prob_out      nSpectra*nChannels floats, network RFI probability 0..1 (may be NULL)
//   hi_released_out  number of flags given back inside the hydrogen band (may be NULL)
// Returns the number of flagged pixels, or -1 on error.
HIRFI_EXPORT int hirfi_clean_ex(void* h, const double* power, int nSpectra, int nChannels, int sky_stream,
                                double threshold, int window, double bad_fraction, int edge,
                                const unsigned char* hi_band, double strong_sigma,
                                double* cleaned_out, unsigned char* mask_out, unsigned char* bad_out,
                                float* prob_out, int* hi_released_out) {
    if (!h || !power || nSpectra <= 0 || nChannels <= 0 || window < 1) return -1;
    try {
        HiRfi::Options o; o.skyStream = sky_stream != 0; o.threshold = threshold;
        o.window = window; o.badFraction = bad_fraction; o.edge = edge > 0 ? edge : 0;
        o.hiBand = hi_band; o.strongSigma = strong_sigma > 0 ? strong_sigma : 7.0;
        HiRfi::Result r = static_cast<HiRfi::Cleaner*>(h)->clean(power, nSpectra, nChannels, o);
        int n = 0;
        for (size_t i = 0; i < r.mask.size(); ++i) {
            n += r.mask[i];
            if (cleaned_out) cleaned_out[i] = r.cleaned[i];
            if (mask_out) mask_out[i] = r.mask[i];
            if (prob_out) prob_out[i] = r.prob[i];
        }
        if (bad_out) for (int t = 0; t < nSpectra; ++t) bad_out[t] = r.bad[t];
        if (hi_released_out) *hi_released_out = r.hiReleased;
        return n;
    } catch (...) { return -1; }
}
