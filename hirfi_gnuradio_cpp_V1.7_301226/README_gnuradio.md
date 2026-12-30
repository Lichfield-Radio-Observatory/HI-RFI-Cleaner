# HI RFI Clean – GNU Radio edition with C++ engine and native C++ block V1.7_301226

This package puts the neural-network RFI remover for hydrogen-line drift scans (`hi_rfi_clean` V1.1_121226) into **GNU Radio**. It runs the network in its **C++ engine** (`hi_rfi_clean.dll` on Windows, `libhi_rfi_clean.so` on Linux), with the Python engine kept as an automatic fallback. It also has a desktop program for cleaning files.

* **The GUI (`hirfi_gr_gui.py`)** lets you select ezCol files, clean them, check each one before and after, and **save each cleaned file under a name you choose**. Its **Cleaning engine** box picks C++ or Python, and the **Engine in use** line shows which one is running.
* **Three GNU Radio blocks** appear in GNU Radio Companion under **[HI RFI Clean]**: *ezCol File Source*, *HI RFI Clean (neural network)* and *ezCol File Sink*. The cleaner block has an **Engine** setting. From Python they are `hirfi_gr.ezcol_source`, `hirfi_gr.rfi_clean` and `hirfi_gr.ezcol_sink`.
* **Two example flowgraphs:**
  - `hirfi_clean_file.grc` cleans a whole file and saves it under the name you choose.
  - `hirfi_live_demo.grc` plays a file back like a live receiver, cleans it on the fly, and shows the cleaned spectrum and the RFI flags.
  - Each also comes in a version for the native C++ block (`*_native.grc`), opened only when you choose that engine.
* **An engine chooser** (`flowgraph_chooser.py`) that asks which engine to use before GNU Radio Companion opens, with the measured speeds, and a warning about the native block's extra dependencies.
* **The C++ sources** (`cpp/`) with a CMake build, plus the ready-built 64-bit Windows library and programs.

It needs GNU Radio 3.10 with Python, as in radioconda. It was tested with radioconda's GNU Radio 3.10.12 on Windows 10. The trained networks are in `models/`, in one place for both engines; `models/models.json` says what each was trained on.

## Quick start

1. Unzip anywhere.
2. Double-click **`HI RFI Clean (GNU Radio GUI).bat`**.
3. Check the **Engine in use** line under *Options*. On Windows it should say **C++ V1.1_121226 – hi_rfi_clean.dll** in green.
4. Click **Add files...** or **Add folder...**, then **Process all** (or select some files and click **Process selected**). The *Engine* column shows which engine cleaned each file.
5. Click a processed file to see its antenna and reference streams before and after cleaning, with the flags in the middle.
6. Save the results:
   - **Save selected as...** asks for a file name for each selected file.
   - **Save all to folder...** asks for a folder and a name pattern, such as `{name}_cleaned` or `{name}_V1_121226`.
   - Tick *Also save flags and plot* to save the `.npz` flag file and `.png` plot with the same name.

   The GUI won't let you overwrite the original files, and it asks before overwriting anything else.

### GUI options

| Option | What it does |
|---|---|
| Cleaning engine | The list shows each engine's time on the 7 June 2024 file. **Auto** (the default) uses the C++ library if it loads, otherwise Python. **C++** uses the library; it is greyed out if the library cannot be found. **Python** always uses the NumPy code. Both give identical flags. The GUI remembers your choice. |
| Engine in use | Green **C++ …** means the library is loaded; hover over it to see its full path. Orange **Python – C++ library not loaded** means it fell back; hover over it to see why. |
| Run as | **Direct** cleans each file with the selected engine. **GNU Radio flowgraph** pushes every file through a real flowgraph built from the three blocks, with the same engine. Both give the same flags; repaired values differ by at most about 6 parts in 10⁸ because GNU Radio streams are 32-bit. |
| Model | **Default** (the package's default model), any other model listed in `models/models.json`, or **Load file...** for a `.hirfi` model saved by the HI RFI Cleaner GUI after retraining on your own data, or a weights `.npz` file. The *Trained on* line under it says what data the chosen model learnt from. Both engines always use the same model. |
| Threshold | Leave at *calibrated* (0.80). A lower value flags more aggressively. |
| Hydrogen protection | `auto` finds where Galactic HI can be from the ezCol header (site, pointing, frequencies) and the time of each spectrum, and keeps only strong flags there. Other settings are `off`, `channels:a:b`, `freq:f1:f2` and `velocity:v1:v2`. |
| Azimuth correction | Pointing correction used for the hydrogen band (for example, if the dish azimuth in the header is off). |
| Bad-spectrum fraction / Remove bad spectra | A spectrum with more than this fraction of its channels flagged is treated as bad. Bad spectra can be removed from the cleaned file. |

## Models: one place for both engines

The trained networks live in **`models/`**. `models/models.json` lists them, says what each was trained on, and names the **default**. Each model has its own folder with two files made from the same weights:

* `rfi_unet_weights.npz`, read by the Python engine;
* `rfi_unet_weights.bin`, read by the C++ engine.

Both engines load the chosen model from that folder, so changing `"default"` in `models.json` changes the model for the GUI, the blocks and both engines at once.

| Model | Trained on | Calibrated threshold |
|---|---|---|
| `LRO-H1_V1.1` (default) | Ptarmigan Array **LRO-H1** hydrogen-line drift scans, January–November 2024 (256 channels over 2.4 MHz, about 3.5 s per spectrum), with synthetic interference injected into real data segments. | 0.796 |

**Choosing a model.** In the GUI, use the *Model* box. In a block, set *Model* to a name in quotes, for example `"LRO-H1_V1.1"`, or to a file; leave it empty for the default. From Python, pass `model_key="LRO-H1_V1.1"` to `hirfi_gr.engine.clean_stream`. `hirfi_gr.models.names()` lists the models.

**Adding a model** (for example after retraining with `train_rfi_unet.py`):

1. Make a folder in `models/` and put the model's `rfi_unet_weights.npz` in it.
2. Make the C++ file next to it: `python cpp/export_weights.py models/<folder>/rfi_unet_weights.npz`. This writes `rfi_unet_weights.bin` (and `.h`) into `cpp/`; move the `.bin` into the model folder.
3. Add an entry to `models/models.json`, saying what it was trained on. To use it when nothing is chosen, set `"default"` to its name.
4. Run `test_engines.py`. It checks both engines on every model in the list.

Setting the environment variable `HIRFI_MODELS_DIR` makes the package use a models folder somewhere else, for example one shared by several projects.

The weights compiled into `hi_rfi_clean.dll` (and `cpp/rfi_unet_weights.h`) are the `LRO-H1_V1.1` model. They are used only if the `models/` folder is missing.

## The two engines

| | C++ engine | Python engine |
|---|---|---|
| Code | `cpp/hi_rfi_clean.hpp`, called through the C API in `cpp/hi_rfi_c_api.cpp` (V1.2, function `hirfi_clean_ex`) with Python `ctypes` | `hirfi_gr/core/hi_rfi_clean.py` (NumPy + SciPy) |
| Library | Windows: `cpp/windows/hi_rfi_clean.dll` (ready-built, 64-bit, single-threaded, nothing to install). Linux/macOS: build it yourself (below). | always there |
| Speed (this laptop, 7 June 2024, both streams, through the file flowgraph) | 1.3–1.7× faster in these tests (the PC was busy with other work; single-threaded build) | – |
| Results | identical flags, bad spectra and hydrogen releases; repaired values the same to 1 part in 10¹⁵ | |

`hirfi_gr/engine.py` decides which one runs. It looks for the library in this order:

1. the environment variable `HIRFI_CPP_LIB` (the full path of a `.dll`, `.so` or `.dylib`);
2. `cpp/build/Release/`, then `cpp/build/` (your own CMake build);
3. `cpp/windows/hi_rfi_clean.dll` (Windows) or `cpp/lib/` (Linux/macOS).

Setting `HIRFI_NO_CPP=1` switches the C++ engine off. A library older than C API V1.2 (without `hirfi_clean_ex`) is not used. If no library loads, the Python engine runs, and the GUI and the GRC console say so.

From Python:

```python
import hirfi_gr
print(hirfi_gr.engine.status())          # which library was loaded, or why not
r = hirfi_gr.engine.clean_stream(power, sky_stream=True, protect="auto", hdr=station, times=iso_times, engine="auto")
r["mask"], r["cleaned"], r["bad"], r["engine"]   # r["engine"] is "cpp" or "python"
```

### Building the C++ library yourself (Linux, macOS, or Windows with OpenMP)

From this folder:

```
cmake -S cpp -B cpp/build
cmake --build cpp/build --config Release
```

This builds `libhi_rfi_clean.so` (Linux), `libhi_rfi_clean.dylib` (macOS) or `hi_rfi_clean.dll` (Windows, in `cpp/build/Release`), plus `ezcol_clean` and `check_vs_python`. The blocks and the GUI find it there automatically. OpenMP is used if the compiler has it, which makes the network several times faster on a multi-core PC. Without CMake: `g++ -O3 -fopenmp -std=c++17 -shared -fPIC cpp/hi_rfi_c_api.cpp -o cpp/lib/libhi_rfi_clean.so`. See `cpp/README_cpp.md` for the C++ library itself.

## The native C++ GNU Radio block (gr-hirfi)

`gr-hirfi/` is a standard GNU Radio out-of-tree module (gr_modtool layout) with one block, **HI RFI Clean (native C++)** (`gnuradio.hirfi.rfi_clean_native`). It runs `hi_rfi_clean.hpp` inside GNU Radio's scheduler with no Python in the data path, and is multi-threaded with OpenMP. It does the same cleaning, buffering, stream tags and `stats` messages as the Python block, and gives the same flags.

* **Ready-built for Windows** in `native/` (built with Visual Studio 2022 against radioconda's GNU Radio 3.10.12). The two launchers and `install_gnuradio.py` add it to GNU Radio; nothing is installed into radioconda.
* **In GRC:** use *HI RFI Clean (native C++)* from the [HI RFI Clean] category, or open `examples/hirfi_clean_file_native.grc`. Its *Model* setting works as for the other blocks (empty = the default model in `models/`).
* **In the GUI:** choose *Native C++ GNU Radio block* in *Cleaning engine*. It always runs as a GNU Radio flowgraph.
* **From Python:** `from gnuradio import hirfi`, or `hirfi_gr.engine.native_block(256, True, ...)` with the same arguments as `hirfi_gr.rfi_clean`.
* **In a C++ flowgraph** (GRC "C++" output): the block has C++ templates; give the model as a `.bin` file path, or leave it empty for the built-in LRO-H1 weights. Not tested yet; the ezCol file source and sink are Python-only.

**Speed.** It is no faster than the Python block with the C++ engine. On 7 June 2024, the whole file flowgraph took 12.9 s native, 10.9 s with the C++ engine through ctypes, and 13.9 s with the Python engine. OpenMP does work (22.9 s on one thread), but Visual Studio's code runs the network about half as fast per thread as the clang build of `hi_rfi_clean.dll`. Most of the remaining time is not in the network. The native block is there for C++ flowgraphs and for sharing the block in the standard GNU Radio way, not for speed.

**Rebuilding it** (Windows, Visual Studio 2022 or its free Build Tools with "Desktop development with C++", and CMake):

```
gr-hirfi\build_windows.bat
```

This leaves radioconda unchanged. GNU Radio 3.10's headers need the Boost headers and pybind11, which radioconda doesn't ship, so the script first runs `get_build_deps.py`. That fetches the Boost 1.86 headers and CMake files (conda-forge `libboost-headers` / `libboost-devel` 1.86.0, matching radioconda's Boost libraries) and pybind11 2.13.6 (ABI 4, as GNU Radio 3.10.12 was built with) into `gr-hirfi\deps`, about 15 MB. It then builds with CMake and installs into `native\`. On Linux, use the usual `cmake -S gr-hirfi -B build && cmake --build build && cmake --install build`, with your distribution's Boost and pybind11 headers.

## Using the blocks in GNU Radio Companion

**Install once.** Run this with GNU Radio's Python, from this folder:

```
C:\ProgramData\radioconda\python.exe install_gnuradio.py
```

It copies the three block definitions to `%USERPROFILE%\.local\state\gnuradio`, which GRC always searches. It also adds this folder to that Python's per-user path, and reports which cleaning engine will be used. No administrator rights are needed. To undo it, run `install_gnuradio.py --remove`.

**Start GRC** with **`GNU Radio Companion (HI RFI Clean).bat`** (or the GUI's *Open in GNU Radio Companion* button). See the note below on why this launcher matters. It first shows a small window asking which cleaning engine the flowgraphs should use:

| Choice | Opens | Time, whole 7 June 2024 file (both streams) |
|---|---|---|
| C++ engine (`hi_rfi_clean.dll` via ctypes) | `hirfi_clean_file` and `hirfi_live_demo`, with *Cleaning engine* set to `cpp` | 10.9 s – fastest |
| Python engine (NumPy) | the same two, with `python` | 13.9 s |
| Native C++ GNU Radio block (gr-hirfi) | `hirfi_clean_file_native` and `hirfi_live_demo_native` | 12.9 s – not faster |

All three give identical flags. The copies with the engine set are written to `examples/chosen/`; the originals are not changed. The native block, its flowgraphs and its GRC block definition are given to GRC **only when you choose it**, and only after a warning that lists what it needs: the ready-built `native/` folder (64-bit Windows, radioconda GNU Radio 3.10.12 only), the OpenMP runtime `vcomp140.dll` (radioconda has it), and, to rebuild it, Visual Studio 2022 or its Build Tools, CMake and about 15 MB of Boost and pybind11 headers fetched into `gr-hirfi\deps`. The ezCol source and sink stay in Python. Choosing the native engine in the GUI shows the same warning. To open your own `.grc` files directly, with every block available, drag them onto the launcher or give them as arguments.

In *hirfi_clean_file.grc*:
- choose the input file in the **Input ezCol file** parameter, the output name in **Save cleaned file as**, and the engine in **Cleaning engine** (`auto`, `cpp` or `python`);
- or run the generated script directly: `python hirfi_clean_file.py -i input.txt -o my_name.txt -e cpp`.

When a flowgraph starts, each cleaner block prints the engine it uses in the GRC console, for example `hirfi rfi_clean V1.7_301226: engine cpp - C++ engine V1.1_121226, C API V1.2 (...\hi_rfi_clean.dll)`. The engine is also in every message on the `stats` port.

### Blocks

* **ezCol File Source** reads one stream of an ezCol file (Antenna, or Reference R rows) as vectors of power, one per spectrum. It tags every spectrum with its UTC time. It also tags the station data (site, pointing, frequencies) and the end of the file.
* **HI RFI Clean (neural network)** takes power spectra for one stream and gives out cleaned power plus a flag mask (1 = RFI). It also has a `stats` message port.
  - **Engine:** *Auto (C++ if available)*, *C++* or *Python*. If *C++* is chosen but the library cannot be loaded, it warns and uses Python. You can also type a variable name, as the examples do with their `engine` parameter.
  - **Block length:** for files, leave it at **4096**, which must be at least the number of spectra in the file. The whole file is then cleaned at once, exactly as `hi_rfi_clean.py` does.
  - **Live data** (for example, straight from a receiver chain): use **256–512**. Spectra come out about one block late, and results differ slightly from whole-file cleaning, mostly on strong broadband events. The C++ and Python engines still agree exactly with each other.
  - **Hydrogen protection:** without ezCol tags, live spectra are stamped with the computer clock. Give the site, pointing and frequencies as block parameters so the protection still works.
* **ezCol File Sink** writes the cleaned stream into a copy of the original file under the name you choose. Only flagged values are replaced; the header and every other value are copied unchanged. To clean both streams, use two sinks (Antenna and Reference) with the same output name. The file is written once, when the flowgraph finishes.

The cleaner needs **linear power**. If your own chain produces dB, convert it first, for example with a *Transcendental* block or `10**(x/10)`.

## Checking the engines agree

```
C:\ProgramData\radioconda\python.exe test_engines.py [ezCol files ...]
```

Without file names it uses the example flowgraphs' file (7 June 2024) and 4 January 2024 from `D:\LRO-H1-test-data\data`. For each file it compares the two engines three ways:

1. stream by stream, directly;
2. through the file flowgraph, where the two cleaned files must be byte-for-byte identical;
3. through the live flowgraph (blocks of 256 spectra), where the flag streams must be identical.

It ends with PASS or FAIL.

## Note: GR_PREFIX points at PothosSDR

On this PC, the Windows environment variables `GR_PREFIX` and `GRC_BLOCKS_PATH` point at **PothosSDR**, an older GNU Radio. Because of that, radioconda's GNU Radio Companion loads PothosSDR's block library. For Qt GUI blocks, that library generates GNU Radio 3.8 code (`pyqwidget`), which radioconda's GNU Radio 3.10 cannot run. Any flowgraph with Qt GUI blocks fails with *"'vector_sink_f' object has no attribute 'pyqwidget'"*.

The two `.bat` launchers clear these variables for their own window only. Your Windows settings are not changed. If you don't use PothosSDR's GNU Radio any more, you can remove the two variables in *Windows Settings → System → About → Advanced system settings → Environment Variables* instead.

## Files

| File | |
|---|---|
| `hirfi_gr_gui.py` | The GUI program. |
| `hirfi_gr/` | The Python package: the three blocks (`blocks.py`), the engine selector (`engine.py`) and the model registry (`models.py`). `core/` holds the Python engine, `hi_rfi_clean.py` V1.1_121226 and `hirfi_model.py`. |
| `models/` | The trained networks for both engines, with `models.json` (see *Models* above). |
| `gr-hirfi/` | The native C++ GNU Radio block (gr_modtool layout): sources, `build_windows.bat`, `get_build_deps.py`. |
| `native/` | The ready-built native block for Windows (`Lib/site-packages/gnuradio/hirfi`, its GRC file, headers and CMake files). |
| `cpp/` | The C++ engine: `hi_rfi_clean.hpp` (the header-only library), `rfi_unet_weights.h` / `.bin` (the network), `hi_rfi_c_api.cpp` (C API V1.2), `ezcol_clean.cpp`, `check_vs_python.cpp`, `CMakeLists.txt`, `README_cpp.md`, and `windows/` with the ready-built `hi_rfi_clean.dll`, `ezcol_clean.exe` and `check_vs_python.exe`. |
| `grc/*.block.yml` | The block definitions for GNU Radio Companion. |
| `examples/*.grc` | The example flowgraphs (`hirfi_clean_file_native.grc` uses the native block). |
| `test_engines.py` | Checks that the C++ and Python engines agree. |
| `install_gnuradio.py` | Installs and removes the blocks for GRC. |
| `*.bat` | Windows launchers for the GUI and GRC. |

## Testing done for this release

V1.7 (30 Dec 2026) differs from the public V1.3 only in texts. `test_engines.py` was run again with V1.7, with the same result. The other tests were made with V1.3.

* **C++ vs Python engine** (`test_engines.py`, radioconda GNU Radio 3.10.12), on 7 June 2024 (the worst RFI day) and 4 January 2024 (bright hydrogen):
  - Directly: every flag, bad spectrum and hydrogen release is identical. On 7 June that is 1335 antenna and 3155 reference flags, 39 released; on 4 January, 183 released. Repaired values agree to 3 × 10⁻¹⁶ relative, and network probabilities to 1.3 × 10⁻⁶.
  - File flowgraph: the cleaned ezCol files from the two engines are byte-for-byte identical.
  - Live flowgraph (blocks of 256): the flag streams are identical.
* **Example flowgraphs:** both compile with radioconda's GRC 3.10.12 with the new *Cleaning engine* parameter, and the generated `hirfi_clean_file.py` takes `-e auto|cpp|python`.
* **GUI:** tested off-screen. It processed files with Auto (C++) and Python, Direct and through the flowgraph; the *Engine in use* line and the *Engine* column showed the right engine each time.
* **Engine chooser (V1.3):** the chooser opened GRC with the right flowgraphs for each choice, and gave the native block's files and block definition to GRC only when it was chosen (checked with GRC's launch replaced by a stub). Cancelling the native warning left the chooser open and launched nothing, and in the GUI it put the engine back. All six example flowgraphs (C++, Python, native; file and live) compile with `grcc`, and the generated C++ and Python file scripts give output byte-identical to the Python engine on 4 January 2024. The GUI no longer loads the native block at start-up.
* **Native C++ block:** built with Visual Studio 2022 (MSVC 14.44, OpenMP) against radioconda's GNU Radio 3.10.12, with no change to radioconda. In `test_engines.py`, on both test files, its file-flowgraph output is byte-for-byte identical to the Python engine's, and its live-flowgraph flags are identical. The GRC-generated `hirfi_clean_file_native.py` gives the same file. The GUI ran it and showed *Native C++* in the *Engine* column.
* **Models:** both engines load the default model from `models/LRO-H1_V1.1` (C++ from the `.bin`, Python from the `.npz`), with the same threshold, 0.796. The `.bin` is byte-identical to the one `export_weights.py` makes from the `.npz`.
* **Fallback:** with the library hidden, *Auto* and *C++* both ran the Python engine, and the GUI showed the orange "C++ library not loaded" line and greyed out the C++ choice.
* Carried over from V1.0: the flowgraph flags exactly the same pixels as `hi_rfi_clean.py`. The live demo ran for 15 s at 50 spectra/s and stopped cleanly.

Not tested: real-time input from SDR hardware; the Linux `.so` build (the same sources and CMake file as the tested Windows build).
