/* rfi_clean_native_impl.cc V1.2_121226 - native C++ GNU Radio block around HiRfi::Cleaner (hi_rfi_clean.hpp).
 * Mirrors hirfi_gr/blocks.py rfi_clean step for step (buffering in overlapping blocks, stream tags, stats),
 * so the two give the same flags. */
/* -*- c++ -*- */
/*
 * Copyright 2026 Andrew Thornett.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "rfi_clean_native_impl.h"
#include "hi_rfi_clean.hpp"

#include <gnuradio/io_signature.h>
#include <pmt/pmt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <stdexcept>

namespace gr {
namespace hirfi {

static const pmt::pmt_t T_TIME = pmt::intern("ezcol_time");
static const pmt::pmt_t T_STATION = pmt::intern("ezcol_station");
static const pmt::pmt_t T_EOF = pmt::intern("ezcol_eof");
static const pmt::pmt_t P_STATS = pmt::intern("stats");

rfi_clean_native::sptr rfi_clean_native::make(int vlen, bool sky_stream, double threshold, int block_len,
                                              int context, int window, double bad_fraction,
                                              const std::string& protect, double strong, double lat,
                                              double lon, double az, double el, double fmin, double fmax,
                                              double az_offset, const std::string& weights_file)
{
    return gnuradio::make_block_sptr<rfi_clean_native_impl>(vlen, sky_stream, threshold, block_len, context,
                                                            window, bad_fraction, protect, strong, lat, lon,
                                                            az, el, fmin, fmax, az_offset, weights_file);
}

rfi_clean_native_impl::rfi_clean_native_impl(int vlen, bool sky_stream, double threshold, int block_len,
                                             int context, int window, double bad_fraction,
                                             const std::string& protect, double strong, double lat,
                                             double lon, double az, double el, double fmin, double fmax,
                                             double az_offset, const std::string& weights_file)
    : gr::block("rfi_clean_native",
                gr::io_signature::make(1, 1, sizeof(float) * vlen),
                gr::io_signature::make(1, 2, sizeof(float) * vlen)),
      d_vlen(vlen),
      d_sky(sky_stream),
      d_threshold(threshold),
      d_block_len(block_len),
      d_context(context),
      d_window(window),
      d_bad_fraction(bad_fraction),
      d_strong(strong),
      d_az_offset(az_offset),
      d_protect(protect.empty() ? "off" : protect)
{
    if (d_block_len - 2 * d_context < 8)
        throw std::invalid_argument("block_len must be at least 2*context + 8");
    d_hop = d_block_len - 2 * d_context;
    const double v[6] = { lat, lon, az, el, fmin, fmax };
    const char* k[6] = { "lat", "lon", "az", "el", "fmin", "fmax" };
    for (int i = 0; i < 6; ++i)
        if (std::isfinite(v[i]))
            d_station[k[i]] = v[i];
    d_cleaner = std::make_shared<HiRfi::Cleaner>();
    if (!weights_file.empty()) {
        std::string err;
        if (!d_cleaner->loadWeights(weights_file, &err))
            throw std::runtime_error("rfi_clean_native: " + weights_file + ": " + err);
    }
    if (!d_cleaner->ready())
        throw std::runtime_error("rfi_clean_native: no network weights");
    message_port_register_out(P_STATS);
    set_tag_propagation_policy(TPP_DONT);
    set_min_output_buffer(0, 2 * d_block_len);
    set_min_output_buffer(1, 2 * d_block_len);
}

rfi_clean_native_impl::~rfi_clean_native_impl() {}

double rfi_clean_native_impl::model_threshold() const { return d_cleaner->threshold(); }

bool rfi_clean_native_impl::start()
{
    d_logger->info("hirfi rfi_clean_native V1.2_121226: engine native C++ (hi_rfi_clean {:s}), threshold {:.3f}",
                   HiRfi::kVersion,
                   d_threshold < 0 ? d_cleaner->threshold() : d_threshold);
    return block::start();
}

void rfi_clean_native_impl::forecast(int noutput_items, gr_vector_int& ninput_items_required)
{
    for (auto& n : ninput_items_required)
        n = d_outq.empty() ? 1 : 0;
}

static std::string now_iso()
{
    using namespace std::chrono;
    const auto t = system_clock::now();
    const auto ms = duration_cast<milliseconds>(t.time_since_epoch()).count() % 1000;
    const std::time_t s = system_clock::to_time_t(t);
    std::tm u{};
#ifdef _WIN32
    gmtime_s(&u, &s);
#else
    gmtime_r(&s, &u);
#endif
    char buf[40];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03d", u.tm_year + 1900, u.tm_mon + 1,
                  u.tm_mday, u.tm_hour, u.tm_min, u.tm_sec, int(ms));
    return buf;
}

int rfi_clean_native_impl::general_work(int noutput_items,
                                        gr_vector_int& ninput_items,
                                        gr_vector_const_void_star& input_items,
                                        gr_vector_void_star& output_items)
{
    const int n = ninput_items[0];
    if (n) {
        const float* in = static_cast<const float*>(input_items[0]);
        const uint64_t r0 = nitems_read(0);
        std::vector<std::string> times(n);
        int eof_at = -1;
        std::vector<gr::tag_t> tags;
        get_tags_in_window(tags, 0, 0, n);
        for (const auto& t : tags) {
            const int j = int(t.offset - r0);
            if (pmt::eqv(t.key, T_TIME))
                times[j] = pmt::symbol_to_string(t.value);
            else if (pmt::eqv(t.key, T_STATION)) {
                pmt::pmt_t items = pmt::dict_items(t.value);
                while (pmt::is_pair(items) && !pmt::is_null(items)) {
                    pmt::pmt_t kv = pmt::car(items);
                    try {
                        d_station[pmt::symbol_to_string(pmt::car(kv))] = pmt::to_double(pmt::cdr(kv));
                    } catch (...) {
                    }
                    items = pmt::cdr(items);
                }
            } else if (pmt::eqv(t.key, T_EOF))
                eof_at = j;
        }
        const std::string now = now_iso();
        for (int j = 0; j < n; ++j) {
            d_buf.emplace_back(in + size_t(j) * d_vlen, in + size_t(j + 1) * d_vlen);
            d_btimes.push_back(times[j].empty() ? now : times[j]);
        }
        consume(0, n);
        if (eof_at >= 0)
            d_eof = true;
        process(d_eof);
        if (d_eof)
            reset();
    }
    const int nout = int(output_items.size());
    const int k = std::min<int>(int(d_outq.size()), noutput_items);
    const uint64_t w0 = nitems_written(0);
    for (int j = 0; j < k; ++j) {
        Out o = std::move(d_outq.front());
        d_outq.pop_front();
        std::copy(o.cleaned.begin(), o.cleaned.end(), static_cast<float*>(output_items[0]) + size_t(j) * d_vlen);
        if (nout > 1)
            std::copy(o.mask.begin(), o.mask.end(), static_cast<float*>(output_items[1]) + size_t(j) * d_vlen);
        for (int p = 0; p < nout; ++p) {
            add_item_tag(p, w0 + j, T_TIME, pmt::intern(o.time));
            if (o.last)
                add_item_tag(p, w0 + j, T_EOF, pmt::PMT_T);
        }
    }
    for (int p = 0; p < nout; ++p)
        produce(p, k);
    return WORK_CALLED_PRODUCE;
}

void rfi_clean_native_impl::reset()
{
    d_buf.clear();
    d_btimes.clear();
    d_base = d_emitted = 0;
    d_eof = false;
}

void rfi_clean_native_impl::process(bool final)
{
    while (true) {
        const long end_avail = d_base + long(d_buf.size());
        if (end_avail <= d_emitted)
            return;
        long out_end, end;
        if (final) {
            out_end = end = end_avail;
        } else if (end_avail >= d_emitted + d_hop + d_context) {
            out_end = d_emitted + d_hop;
            end = d_emitted + d_hop + d_context;
        } else
            return;
        const long start = std::max(d_base, d_emitted - d_context);
        const int T = int(end - start);
        std::vector<double> P(size_t(T) * d_vlen);
        std::vector<std::string> times(T);
        for (int i = 0; i < T; ++i) {
            const auto& row = d_buf[size_t(start - d_base + i)];
            std::copy(row.begin(), row.end(), P.begin() + size_t(i) * d_vlen);
            times[i] = d_btimes[size_t(start - d_base + i)];
        }
        std::vector<double> cleaned;
        std::vector<uint8_t> mask;
        clean(P, T, times, cleaned, mask);
        const int a = int(d_emitted - start), b = int(out_end - start);
        long nflag = 0;
        for (int i = a; i < b; ++i) {
            Out o;
            o.cleaned.resize(d_vlen);
            o.mask.resize(d_vlen);
            for (int c = 0; c < d_vlen; ++c) {
                o.cleaned[c] = float(cleaned[size_t(i) * d_vlen + c]);
                o.mask[c] = mask[size_t(i) * d_vlen + c] ? 1.0f : 0.0f;
                nflag += mask[size_t(i) * d_vlen + c];
            }
            o.time = times[i];
            o.last = final && (start + i == out_end - 1);
            d_outq.push_back(std::move(o));
        }
        const long npix = long(b - a) * d_vlen;
        d_total_flags += nflag;
        d_total_pixels += npix;
        pmt::pmt_t s = pmt::make_dict();
        s = pmt::dict_add(s, pmt::intern("spectra"), pmt::from_long(b - a));
        s = pmt::dict_add(s, pmt::intern("flagged_pct"), pmt::from_double(100.0 * nflag / std::max(npix, 1L)));
        s = pmt::dict_add(s, pmt::intern("total_flagged_pct"),
                          pmt::from_double(100.0 * double(d_total_flags) / double(std::max(d_total_pixels, 1LL))));
        s = pmt::dict_add(s, pmt::intern("first_time"), pmt::intern(times[a]));
        s = pmt::dict_add(s, pmt::intern("last_time"), pmt::intern(times[b - 1]));
        s = pmt::dict_add(s, pmt::intern("engine"), pmt::intern("native"));
        message_port_pub(P_STATS, s);
        d_emitted = out_end;
        const long drop = std::max(0L, d_emitted - d_context - d_base);
        if (drop) {
            d_buf.erase(d_buf.begin(), d_buf.begin() + drop);
            d_btimes.erase(d_btimes.begin(), d_btimes.begin() + drop);
            d_base += drop;
        }
        if (final)
            return;
    }
}

void rfi_clean_native_impl::clean(const std::vector<double>& P, int T, const std::vector<std::string>& times,
                                  std::vector<double>& cleaned, std::vector<uint8_t>& mask)
{
    HiRfi::Options o;
    o.skyStream = d_sky;
    o.threshold = d_threshold;
    o.window = d_window;
    o.badFraction = d_bad_fraction;
    o.strongSigma = d_strong;
    std::vector<uint8_t> band;
    std::string p = d_protect;
    std::transform(p.begin(), p.end(), p.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (d_sky && p != "off" && p != "none" && T >= 8) {
        HiRfi::Sky::Station st;
        auto has = [&](const char* key) { return d_station.count(key) > 0; };
        st.hasSite = has("lat") && has("lon");
        st.hasPointing = has("az") && has("el");
        st.hasFreq = has("fmin") && has("fmax");
        if (st.hasSite) { st.lat = d_station["lat"]; st.lon = d_station["lon"]; }
        if (st.hasPointing) { st.az = d_station["az"]; st.el = d_station["el"]; }
        if (st.hasFreq) { st.fmin = d_station["fmin"]; st.fmax = d_station["fmax"]; }
        std::string desc;
        band = HiRfi::Sky::hiBand(T, d_vlen, d_protect, st, times, desc, d_az_offset);
        o.hiBand = band.data();
    }
    HiRfi::Result r = d_cleaner->clean(P.data(), T, d_vlen, o);
    d_hi_released += r.hiReleased;
    cleaned = std::move(r.cleaned);
    mask = std::move(r.mask);
}

} /* namespace hirfi */
} /* namespace gr */
