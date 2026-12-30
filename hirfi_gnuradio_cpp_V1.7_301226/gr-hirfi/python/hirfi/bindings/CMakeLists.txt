# Copyright 2020 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

########################################################################
# Check if there is C++ code at all
########################################################################
if(NOT hirfi_sources)
    message(STATUS "No C++ sources... skipping python bindings")
    return()
endif(NOT hirfi_sources)

########################################################################
# Check for pygccxml
########################################################################
gr_python_check_module_raw("pygccxml" "import pygccxml" PYGCCXML_FOUND)

include(GrPybind)

########################################################################
# Python Bindings
########################################################################

list(APPEND hirfi_python_files
    rfi_clean_native_python.cc python_bindings.cc)

gr_pybind_make_oot(hirfi ../../.. gr::hirfi "${hirfi_python_files}")

# copy bindings extension for use in QA test module
add_custom_command(
    TARGET hirfi_python
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:hirfi_python>
            ${PROJECT_BINARY_DIR}/test_modules/gnuradio/hirfi/)

install(
    TARGETS hirfi_python
    DESTINATION ${GR_PYTHON_DIR}/gnuradio/hirfi
    COMPONENT pythonapi)
