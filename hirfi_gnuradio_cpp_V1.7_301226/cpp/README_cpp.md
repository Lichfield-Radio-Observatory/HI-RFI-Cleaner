# hi_rfi_clean for C++ V1.1_121226

This is the C++ version of the neural-network RFI remover for hydrogen-line drift scans. It is built to drop into **1420MHz Drift Scan Studio** or any other C++ program.

It uses the same network, the same trained weights and the same rules as `hi_rfi_clean.py`:
- the 3-plane U-Net;
- the calibrated threshold of 0.796;
- removal of gain steps;
- protection of the hydrogen line, both by how features change in time and by sky position;
- the 7σ spike rule;
- a ±1-channel guard band;
- marking a whole spectrum bad;
- repair of flagged pixels.

| File | What it is |
|---|---|
| `hi_rfi_clean.hpp` | **The library.** Header-only C++17 with no dependencies. Include it and you're done. |
| `rfi_unet_weights.h` | The trained network (67,633 numbers), compiled into your program by the header. |
| `rfi_unet_weights.bin` | The same weights as a file, for loading weights you retrain yourself. |
| `ezcol_clean.cpp` | A complete command-line cleaner for ezCol files, and a worked example of using the library. |
| `hi_rfi_c_api.cpp` | A plain-C interface (V1.2_121226), to build `hi_rfi_clean.dll` for C#, Delphi, VB or Python ctypes. V1.2 adds `hirfi_clean_ex`, with every cleaning option settable and the network probabilities and hydrogen releases returned. The GNU Radio blocks (`hirfi_gr`) use it. The V1.1 functions are unchanged. |
| `CMakeLists.txt` | Builds `ezcol_clean`, the DLL and `check_vs_python`. |
| `export_weights.py` | Turns `rfi_unet_weights.npz` (from `train_rfi_unet.py`) into the `.h` and `.bin` files. |
| `make_reference.py`, `check_vs_python.cpp` | Check that your build gives the same answers as the Python version. |
| `windows\` | Ready-built 64-bit Windows programs: `ezcol_clean.exe`, `hi_rfi_clean.dll` and `check_vs_python.exe`. They run on any x86-64 PC, single-threaded, with nothing to install. |

## Adding it to Drift Scan Studio

1. Copy `hi_rfi_clean.hpp` and `rfi_unet_weights.h` into the project.
2. In whichever *one* source file does the cleaning:

```cpp
#include "hi_rfi_clean.hpp"

static HiRfi::Cleaner cleaner;          // build once and reuse (it holds the network); thread-safe for clean()

// power: nSpectra x nChannels LINEAR POWER, row-major, consecutive spectra of ONE stream, oldest first
HiRfi::Options opt;
opt.skyStream = true;                   // antenna / sky stream; false for a reference or cold-load stream
HiRfi::Result r = cleaner.clean(power.data(), nSpectra, nChannels, opt);

// r.cleaned[i*nChannels + c]  repaired power (unflagged pixels are the input values unchanged)
// r.mask[i*nChannels + c]     1 = RFI flagged
// r.bad[i]                    1 = whole spectrum unusable
// r.prob[...]                 network RFI probability 0..1 (useful to show as a waterfall overlay)
// r.flaggedPercent(), r.badSpectra()
```

If your data are RMS voltages, as in ezCol files, call `cleaner.cleanVoltages(...)` instead. It squares the values on the way in and takes the square root on the way out.

### Hydrogen protection from the sky position (recommended for the antenna stream)

Bright hydrogen that changes as the sky drifts past can look like interference to the network. Drift Scan Studio knows the site, the pointing, the frequency of each channel and the time of each spectrum. From those, the library can work out where Galactic hydrogen can appear in every spectrum. It then keeps only strong (>7σ) flags in that band. This is the default in the Python and command-line tools. On 4 January 2024, for example, it releases 183 flags that were all bright hydrogen.

```cpp
HiRfi::Sky::Station st;
st.hasSite = true;     st.lat = 51.5;    st.lon = 0.0;       // YOUR site in degrees, north and east positive (example: Greenwich)
st.hasPointing = true; st.az = 17;       st.el = 73;          // fixed drift-scan pointing
st.hasFreq = true;     st.fmin = 1419.2; st.fmax = 1421.61;   // MHz of the first and last channel
std::string desc;
std::vector<uint8_t> band = HiRfi::Sky::hiBand(nSpectra, nChannels, "auto", st, isoTimes, desc);
// or HiRfi::Sky::hiBandJD(..., julianDates, desc) if you hold times as Julian dates
opt.hiBand = band.data();          // antenna stream only
HiRfi::Result r = cleaner.clean(power.data(), nSpectra, nChannels, opt);   // r.hiReleased = flags given back
```

The `protect` setting can be `"auto"`, `"sky"`, `"off"`, `"channels:a:b"`, `"freq:f1:f2"` or `"velocity:v1:v2"`. With `"auto"`, the band is worked out from the sky position when site, pointing, frequencies and times are all known. If only the frequencies are known, it falls back to −180 to +180 km/s. If nothing is known, there is no protection. A calibrated azimuth correction can be passed as `azOffset`.

### Rules that matter

* **Give it power, not voltage or dB.** The network was trained on linear power. Convert dB with `pow(10, dB/10)` first.
* **Use one stream per call.** Never interleave antenna and reference spectra in the same block.
* **Send a block of consecutive spectra.** The network looks at shapes in time as well as frequency. At least ~64 spectra works best, and 200 or more is ideal. Blocks of fewer than 8 spectra come back unchanged.
* **Set `skyStream = true` only for the antenna stream.** This setting stops narrow, slowly changing features from being flagged, which protects the hydrogen line. A steady feature is flagged only if it is present through more than 80% of the block.
* **The data the network has seen:** it was trained on LRO-H1 data with 256 channels across 2.4 MHz and about 3.5 s per spectrum. Other channel counts work, since the network is fully convolutional, but the results have only been tested on this setup.

### Live (real-time) use

To clean while observing, keep a rolling buffer of the last N spectra (for example 256) and clean it each time a new chunk of about 32 spectra arrives. Keep the results only for spectra near the middle of the buffer; spectra at the very ends have less context. Timing, single-threaded, on this project's Windows laptop: a 1305-spectrum file with both streams (about 2 × 334,000 pixels) took 5.7 s, so a 256 × 256 block takes roughly 0.5 s. OpenMP divides that by about the number of cores.

### Options

| `Options` field | Default | Meaning |
|---|---|---|
| `threshold` | −1 (uses the calibrated value, 0.796) | A lower value flags more aggressively. A higher value flags only clear RFI. |
| `window` | 21 | Number of spectra in the running sky median. |
| `badFraction` | 0.08 | A spectrum with more than this fraction of its channels flagged is flagged as a whole. |
| `edge` | 0 | Number of channels at each band edge that are never flagged. |
| `skyStream` | true | See above. |
| `repair` | true | When false, nothing is repaired and only the flags are returned. |
| `hiBand` | none | Hydrogen band from `HiRfi::Sky::hiBand` (antenna stream only). |
| `strongSigma` | 7 | Inside the hydrogen band, only flags stronger than this are kept. |

## Building

**Visual Studio (MSVC).** Open a "Developer Command Prompt for VS" and run:

```
cl /O2 /openmp /std:c++17 /EHsc /bigobj ezcol_clean.cpp
cl /O2 /openmp /std:c++17 /EHsc /bigobj /LD hi_rfi_c_api.cpp /Fe:hi_rfi_clean.dll
```

You need the "Desktop development with C++" workload, installed through the Visual Studio Installer.

**GCC / Clang (MinGW, Linux, macOS):**

```
g++ -O3 -fopenmp -std=c++17 ezcol_clean.cpp -o ezcol_clean
g++ -O3 -fopenmp -std=c++17 -shared -fPIC hi_rfi_c_api.cpp -o libhi_rfi_clean.so
```

**CMake:**

```
cmake -S . -B build
cmake --build build --config Release
```

OpenMP is optional. Without it the code runs single-threaded, which is slower but gives the same results.

The code was developed and tested with clang 22 (the `ziglang` Python package: `python -m ziglang c++ -O3 -std=c++17 ezcol_clean.cpp -o ezcol_clean.exe`). It compiles with no warnings at `-Wall -Wextra`. That compiler has no OpenMP runtime, so the OpenMP build itself (one `#pragma` over the network's output channels) is untested.

## Command-line tool

```
ezcol_clean D:\LRO-H1-test-data\data -o D:\LRO-H1-cleaned
ezcol_clean file.txt --threshold 0.7 --drop-bad --flags
ezcol_clean file.txt --protect channels:120:140 --az-offset 10
```

For each file it writes `<name>_cleaned.txt` in the same layout as the input. Header lines and unflagged spectra are copied byte for byte; only flagged values are replaced. With `--flags` it also writes `<name>_rfiflags.txt`, which lists the flagged channels of each spectrum.

## Checking a build against the Python version

```
python make_reference.py "D:\LRO-H1-test-data\data\LRO-H1(Ptarmigan)_ezCol_SAWB_240607_00_El_70-3_Az_163.txt"
check_vs_python ref_*.bin
```

A good build reports a maximum probability difference of about 1e-6 and 100% mask agreement. A pixel whose probability sits exactly at the threshold could in principle come out differently because of rounding.

**Results of these checks with this release:**
- All 6 streams of 7 June, 4 January and 5 July 2024: probabilities agree to better than 1e-6, every flag is identical, and the repaired values are identical.
- `ezcol_clean` output files are byte-for-byte identical to `hi_rfi_clean.py` output, hydrogen protection included, for all 32 files in the LRO-H1 test data (C++ 268 s, Python 323 s, both single-threaded).
- The DLL's hydrogen band and cleaning are identical to Python on 4 January, 7 June and 2 November 2024.

Not ported yet: the Python tool's optional filling of missing spectra (`--fill`, off by default).

## Using weights from retraining

After running `train_rfi_unet.py` on new data:

```
python export_weights.py ..\rfi_unet_weights.npz
```

This rewrites both `rfi_unet_weights.h` and `rfi_unet_weights.bin`. Then either rebuild, or keep the old build and load the new file at run time:

```cpp
std::string err;
if (!cleaner.loadWeights("rfi_unet_weights.bin", &err)) { /* show err */ }
```

To leave the weights out of the program entirely, `#define HIRFI_NO_EMBEDDED_WEIGHTS` before the include and always load the `.bin` file.

## Limits

These are the same as for the Python version:
- Very weak interference, under about 3σ per pixel, is mostly missed.
- Interference that is constant in time and smooth across the band looks like sky, and can't be separated out.
- Slow gain changes that also alter the band shape are only partly cleaned.
