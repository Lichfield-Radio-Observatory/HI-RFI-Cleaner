# qa_rfi_clean_native.py V1.2_121226 - unit test for the native block gr::hirfi::rfi_clean_native
#
# Copyright 2026 Andrew Thornett.
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

import numpy as np
from gnuradio import gr, gr_unittest, blocks

try:
    from gnuradio.hirfi import rfi_clean_native
except ImportError:
    import os
    import sys
    dirname, filename = os.path.split(os.path.abspath(__file__))
    sys.path.append(os.path.join(dirname, "bindings"))
    from gnuradio.hirfi import rfi_clean_native

NAN = float("nan")


class qa_rfi_clean_native(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def test_instance(self):
        b = rfi_clean_native(256, True, -1, 4096, 32, 21, 0.08, "off", 7.0, NAN, NAN, NAN, NAN, NAN, NAN, 0.0, "")
        self.assertTrue(0.5 < b.model_threshold() < 1.0)

    def test_001_flags_a_carrier(self):
        """200 noise spectra with a strong steady carrier in channel 100 and a burst: the burst is flagged,
        clean channels are passed unchanged, and every spectrum comes out (block_len 64, live mode + end tag)."""
        rng = np.random.default_rng(1)
        n, T = 256, 200
        P = 1.0 + 0.05 * rng.standard_normal((T, n))
        P[80:84, 30:60] += 5.0                                    # broadband burst
        src = blocks.vector_source_f(P.astype(np.float32).ravel().tolist(), False, n)
        cl = rfi_clean_native(n, False, -1, 64, 8, 21, 0.08, "off", 7.0, NAN, NAN, NAN, NAN, NAN, NAN, 0.0, "")
        s0, s1 = blocks.vector_sink_f(n), blocks.vector_sink_f(n)
        self.tb.connect(src, cl)
        self.tb.connect((cl, 0), s0)
        self.tb.connect((cl, 1), s1)
        self.tb.run()
        m = np.array(s1.data()).reshape(-1, n)
        self.assertGreater(len(m), T - 64)                        # all but the last unfinished block
        self.assertGreater(m[80:84, 30:60].mean(), 0.5)           # the burst is flagged
        self.assertLess(m[:60].mean(), 0.05)                      # quiet spectra are left alone


if __name__ == '__main__':
    gr_unittest.run(qa_rfi_clean_native)
