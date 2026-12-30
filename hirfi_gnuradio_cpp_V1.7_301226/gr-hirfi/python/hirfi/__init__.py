# gnuradio.hirfi V1.2_121226 - Python package of the native gr-hirfi block (rfi_clean_native)
#
# Copyright 2008,2009 Free Software Foundation, Inc.
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

# The presence of this file turns this directory into a Python package

'''
This is the GNU Radio HIRFI module. Place your Python package
description here (python/__init__.py).
'''
import os

# import pybind11 generated symbols into the hirfi namespace
try:
    # this might fail if the module is python-only
    from .hirfi_python import *
except ModuleNotFoundError:
    pass

# import any pure python here
#
