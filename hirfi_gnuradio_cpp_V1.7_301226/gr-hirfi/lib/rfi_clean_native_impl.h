/* rfi_clean_native_impl.h V1.2_121226 - implementation of gr::hirfi::rfi_clean_native */
/* -*- c++ -*- */
/*
 * Copyright 2026 Andrew Thornett.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef INCLUDED_HIRFI_RFI_CLEAN_NATIVE_IMPL_H
#define INCLUDED_HIRFI_RFI_CLEAN_NATIVE_IMPL_H

#include <gnuradio/hirfi/rfi_clean_native.h>

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace HiRfi {
class Cleaner;
}

namespace gr {
namespace hirfi {

class rfi_clean_native_impl : public rfi_clean_native
{
private:
    struct Out {
        std::vector<float> cleaned, mask;
        std::string time;
        bool last;
    };
    int d_vlen;
    bool d_sky;
    double d_threshold;
    int d_block_len, d_context, d_hop, d_window;
    double d_bad_fraction, d_strong, d_az_offset;
    std::string d_protect;
    std::map<std::string, double> d_station;
    std::shared_ptr<HiRfi::Cleaner> d_cleaner;
    std::deque<std::vector<double>> d_buf;
    std::deque<std::string> d_btimes;
    long d_base = 0, d_emitted = 0;
    std::deque<Out> d_outq;
    bool d_eof = false;
    long long d_total_flags = 0, d_total_pixels = 0;
    long d_hi_released = 0;

    void reset();
    void process(bool final);
    void clean(const std::vector<double>& P, int T, const std::vector<std::string>& times,
               std::vector<double>& cleaned, std::vector<uint8_t>& mask);

public:
    rfi_clean_native_impl(int vlen, bool sky_stream, double threshold, int block_len, int context,
                          int window, double bad_fraction, const std::string& protect, double strong,
                          double lat, double lon, double az, double el, double fmin, double fmax,
                          double az_offset, const std::string& weights_file);
    ~rfi_clean_native_impl() override;

    bool start() override;
    void forecast(int noutput_items, gr_vector_int& ninput_items_required) override;
    int general_work(int noutput_items,
                     gr_vector_int& ninput_items,
                     gr_vector_const_void_star& input_items,
                     gr_vector_void_star& output_items) override;

    long hi_released() const override { return d_hi_released; }
    double model_threshold() const override;
};

} // namespace hirfi
} // namespace gr

#endif /* INCLUDED_HIRFI_RFI_CLEAN_NATIVE_IMPL_H */
