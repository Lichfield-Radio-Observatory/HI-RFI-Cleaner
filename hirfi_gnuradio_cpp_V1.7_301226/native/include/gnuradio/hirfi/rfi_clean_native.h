/* rfi_clean_native.h V1.2_121226 - native C++ GNU Radio block: neural-network RFI removal for hydrogen-line spectra */
/* -*- c++ -*- */
/*
 * Copyright 2026 Andrew Thornett.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef INCLUDED_HIRFI_RFI_CLEAN_NATIVE_H
#define INCLUDED_HIRFI_RFI_CLEAN_NATIVE_H

#include <gnuradio/block.h>
#include <gnuradio/hirfi/api.h>
#include <string>

namespace gr {
namespace hirfi {

/*!
 * \brief Neural-network RFI removal for a stream of hydrogen-line power spectra (native C++).
 * \ingroup hirfi
 *
 * The same cleaning, buffering and stream tags as the Python block hirfi_gr.rfi_clean (ezcol_time,
 * ezcol_station, ezcol_eof), using HiRfi::Cleaner from hi_rfi_clean.hpp directly.
 * Input: vectors of LINEAR POWER (vlen channels), one stream (antenna OR reference).
 * Outputs: 0 = cleaned power, 1 = flag mask (1.0 = RFI). Message port "stats".
 * threshold < 0: the model's calibrated value. weights_file: rfi_unet_weights.bin, "" = built-in weights.
 */
class HIRFI_API rfi_clean_native : virtual public gr::block
{
public:
    typedef std::shared_ptr<rfi_clean_native> sptr;

    static sptr make(int vlen,
                     bool sky_stream,
                     double threshold,
                     int block_len,
                     int context,
                     int window,
                     double bad_fraction,
                     const std::string& protect,
                     double strong,
                     double lat,
                     double lon,
                     double az,
                     double el,
                     double fmin,
                     double fmax,
                     double az_offset,
                     const std::string& weights_file);

    //! Total hydrogen flags given back by the protection so far.
    virtual long hi_released() const = 0;
    //! Calibrated threshold of the loaded model.
    virtual double model_threshold() const = 0;
};

} // namespace hirfi
} // namespace gr

#endif /* INCLUDED_HIRFI_RFI_CLEAN_NATIVE_H */
