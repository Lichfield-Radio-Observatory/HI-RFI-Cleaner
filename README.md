# HI RFI Cleaner

> [!WARNING]
> **Experimental machine-learning project.** The network taught itself from limited data: drift scans from one small telescope. Its interference flags and repaired spectra are approximations that can be wrong. It can flag real signal, including weak hydrogen, and miss real interference, especially on instruments it has not seen. Cleaned files are **not** new measurements: check them against the raw data before relying on them, and say in published work that the data were cleaned this way. Full wording: [DISCLAIMER.txt](DISCLAIMER.txt).

Neural-network removal of radio-frequency interference (RFI) from 21 cm hydrogen-line drift scans. It reads and writes the ezCol files of [Easy Radio Astronomy (ezRA)](https://github.com/tedcline/ezRA), and it protects the hydrogen line itself: the band where Galactic hydrogen can be is worked out for every spectrum, so real hydrogen is never "repaired".

The network is a small U-Net trained on **Ptarmigan Array (LRO-H1)** data from Lichfield Radio Observatory (UK), January to November 2024. It runs in plain numpy (no PyTorch needed to clean) or in C++.

Andrew Thornett ([astronomy.me.uk](https://astronomy.me.uk)), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0. **Permanent beta**: see [DISCLAIMER.txt](DISCLAIMER.txt).

## What is here

| Folder | What it is |
|---|---|
| [`HI_RFI_Cleaner_V1.5_301226/`](HI_RFI_Cleaner_V1.5_301226) | The desktop program (Python, four tabs: clean, review, train, model) and the `hi_rfi_clean.py` command-line tool and library. Windows: run `Install requirements.bat` once, then `HI RFI Cleaner.bat`. |
| [`hline_rfi_V1.1_161226/`](hline_rfi_V1.1_161226) | `hline_rfi.py`: one file, with the network built in, that cleans many formats (ezCol, text / CSV tables, single spectra, NumPy, FITS). On ezCol files its output is byte-for-byte identical to `hi_rfi_clean`. |
| [`hirfi_gnuradio_cpp_V1.7_301226/`](hirfi_gnuradio_cpp_V1.7_301226) | GNU Radio 3.10 blocks (ezCol source, the cleaner, ezCol sink) and example flowgraphs, a C++ engine with ready-built Windows binaries, a native C++ block, and a GUI that picks the engine. |

Each folder has its own README with the details.

## Downloads

The [latest release](../../releases/latest) has each package as a zip, plus the trained network on its own:

- `LRO-H1_default.hirfi`: the full model package (weights, calibrated threshold, training log and the network's training memory), for the desktop program's Model tab and for further training.
- `rfi_unet_weights_LRO-H1_V1.1_121226.npz`: the weights only, for `hi_rfi_clean.py` and `hline_rfi.py --model`.

## Quick start (command line)

```
pip install numpy scipy matplotlib
python hline_rfi.py "D:\my ezCol files" -o "D:\cleaned"     # a folder of ezCol files
```

## Related

[1420MHz Neural Studio](https://github.com/Lichfield-Radio-Observatory/1420MHz-Neural-Studio) puts the same cleaning into one program with gap filling, retraining and a Milky Way analysis of the cleaned data.

## Version note

`hirfi_gnuradio_cpp_V1.7_301226` (30 Dec 2026): the example in the C++ read-me now uses Greenwich as its site. Nothing else has changed since V1.6.

`HI_RFI_Cleaner_V1.5_301226` (30 Dec 2026) corrected the credit for ezRA. The cleaning, the network and `hline_rfi` are unchanged since V1.2 (161226). The numbers in between were not released here.

Feedback: contact@astronomy.me.uk.
