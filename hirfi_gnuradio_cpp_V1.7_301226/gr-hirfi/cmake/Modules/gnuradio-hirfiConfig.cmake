find_package(PkgConfig)

PKG_CHECK_MODULES(PC_GR_HIRFI gnuradio-hirfi)

FIND_PATH(
    GR_HIRFI_INCLUDE_DIRS
    NAMES gnuradio/hirfi/api.h
    HINTS $ENV{HIRFI_DIR}/include
        ${PC_HIRFI_INCLUDEDIR}
    PATHS ${CMAKE_INSTALL_PREFIX}/include
          /usr/local/include
          /usr/include
)

FIND_LIBRARY(
    GR_HIRFI_LIBRARIES
    NAMES gnuradio-hirfi
    HINTS $ENV{HIRFI_DIR}/lib
        ${PC_HIRFI_LIBDIR}
    PATHS ${CMAKE_INSTALL_PREFIX}/lib
          ${CMAKE_INSTALL_PREFIX}/lib64
          /usr/local/lib
          /usr/local/lib64
          /usr/lib
          /usr/lib64
          )

include("${CMAKE_CURRENT_LIST_DIR}/gnuradio-hirfiTarget.cmake")

INCLUDE(FindPackageHandleStandardArgs)
FIND_PACKAGE_HANDLE_STANDARD_ARGS(GR_HIRFI DEFAULT_MSG GR_HIRFI_LIBRARIES GR_HIRFI_INCLUDE_DIRS)
MARK_AS_ADVANCED(GR_HIRFI_LIBRARIES GR_HIRFI_INCLUDE_DIRS)
