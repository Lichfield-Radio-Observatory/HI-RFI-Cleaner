# hline_rfi.py – stand-alone RFI removal for any hydrogen-line data set – V1.1_121226

`hline_rfi.py` is **one file** that finds and removes radio-frequency interference (RFI) from 21 cm
hydrogen-line observations. The trained neural network is built into the file, so nothing else
needs to be copied with it. It uses the same network and cleaning rules as `hi_rfi_clean`, the
ezCol tool, and on ezCol files its output is byte-for-byte identical. The difference is that it
reads and writes many more data formats.

## Install

Python 3.8 or later, with:

```
pip install numpy scipy matplotlib        # matplotlib only for the pictures
pip install astropy                       # only if you have FITS files
```

## Use

```
python hline_rfi.py INPUT [INPUT ...] -o OUTPUT_FOLDER
```

INPUT can be files, folders or wildcards (`D:\data\*.csv`). Examples:

```
python hline_rfi.py D:\LRO-H1-test-data\data -o D:\cleaned                 # a folder of ezCol files
python hline_rfi.py scan.csv -o cleaned                                     # CSV table, one spectrum per row
python hline_rfi.py waterfall_dB.txt --units db -o cleaned                  # values in dB
python hline_rfi.py D:\sdr\spectra -o cleaned                               # folder of one-spectrum-per-file CSVs
python hline_rfi.py obs.fits -o cleaned --blank                             # FITS; flagged values become NaN
python hline_rfi.py coldload.npy --reference -o cleaned                     # a reference / cold-load stream
```

## Formats

| Data | How it is read | What is written |
|---|---|---|
| **ezCol** (`.txt`) | antenna and reference streams; values are RMS voltages | `<name>_cleaned.txt`: identical except the cleaned numbers |
| **Text / CSV tables** (`.txt .csv .tsv .dat .asc`) | one spectrum per row. Comma, tab, semicolon or space separated. Header and comment lines are kept. Leading time columns (text such as ISO dates, or numbers that increase steadily such as MJD) are recognised and left alone | the same file with only the changed numbers replaced, written in the same style (decimals or exponent) |
| **A spectrum per column** | `--spectra-in-columns` (a first column of frequencies is recognised) | as above |
| **A folder of single-spectrum files** | files with 2–7 columns (frequency, power, …), at least 16 rows each. They are stacked in **file-name order** and cleaned together. The power column is `--value-col` (default 1 = the second column) | each file rewritten with only the power column changed |
| **NumPy** `.npy` / `.npz` | arrays of shape (time, channel), or (time, n, channel) such as two polarisations; every such array in an `.npz` | `<name>_cleaned.npy/.npz` with the same keys |
| **FITS** (`.fits .fit .fts`) | 2-D or 3-D images (time × channel) and binary tables with one spectrum per row | `<name>_cleaned.fits`: same headers plus an `RFIMASK` extension for each cleaned array and a HISTORY line |

Each input also gets `<name>_rfimask.npz` (the flags), `<name>_rfi.png` (the waterfall before
cleaning, the network's RFI probability and the result) and a line in `rfi_summary.csv`.

## Options

| Option | Meaning | Default |
|---|---|---|
| `--units` | `power` (linear), `voltage` (RMS volts, power = v²) or `db` | `auto`: voltage for ezCol, power for everything else. **Give `--units db` for dB data** |
| `--reference` | the data are a reference or cold-load stream, so there is no hydrogen protection | off: the data are treated as sky |
| `--threshold P` | network probability needed to flag a pixel. Lower flags more | calibrated value, 0.796 (about 0.02% false flags) |
| `--blank` | write NaN for flagged values instead of repaired values (for software that handles gaps) | repair |
| `--label-cols N` | text tables: how many leading columns are not spectrum values | detected |
| `--value-col N` | single-spectrum files: which column holds the power (0 = first) | 1 |
| `--spectra-in-columns` | text tables: each column is one spectrum | off |
| `--window N` | spectra in the running median that models the sky | 21 |
| `--model FILE` | use a different trained network: a `.hirfi` file from the HI RFI Cleaner program (for example one taught your own instrument's interference) or a weights `.npz` | built-in LRO-H1 network |
| `--no-plots` | don't draw the pictures | |
| `--protect MODE` | **hydrogen-line protection** (v1.1): inside the band where Galactic hydrogen can be, only flags above `--strong` sigma (and whole bad spectra) are kept. `auto`: for ezCol files the band is worked out for every spectrum from the header (site, pointing, frequencies, LSR correction); for other data −180…+180 km/s if the frequencies are known (FITS WCS, a frequency column, or `--freq-range`). Or `velocity:v1:v2`, `freq:f1:f2` (MHz), `channels:a:b`, `off` | `auto` |
| `--strong S` | flags inside the protected band are kept only above this many sigma | 7 |
| `--freq-range F1:F2` | first:last channel frequency in MHz, for tables / arrays that don't say | |
| `--az-offset DEG` | added to the azimuth in ezCol headers (pointing correction) | 0 |
| `--fill-gaps N` | **estimate missing spectra** (v1.1): time gaps of up to N spectra are filled by interpolation between the spectra either side; longer gaps are reported only. Needs times (ezCol, or a time column) | off |
| `--extend N` | also extrapolate N spectra before the first and after the last | off |
| `--fill-noise` | give estimated spectra noise like their neighbours | smooth |
| `--fill-missing` | estimate missing values (NaN / blank) from their neighbours | off |

Every estimated spectrum is listed in `<name>_estimated.json`; in ezCol files they are written between the
real ones in time order. Tested on LRO-H1 data with spectra removed on purpose: estimates were within about
1.2–1.4× the noise of a single spectrum of the true ones.

## From your own Python

```python
import hline_rfi
cleaned, mask, info = hline_rfi.clean_array(data, units="power", sky=True)
# data: (time, channel) or (time, n, channel); mask: True = flagged; info["bad"]: whole spectra
```

## What the data must be like

* **A series of spectra in time order**, at least 8 and preferably 64 or more. The network
  recognises interference by how it behaves in time and in frequency, so it can't clean one
  integrated spectrum on its own.
* **Raw or lightly processed power is best:** before baseline subtraction or calibration to
  temperature. Data with zero or negative values (baseline-subtracted) are shifted by a constant
  and still cleaned, but less well. On the same day, 0.15% of pixels were flagged after baseline
  subtraction compared with 0.41% for the raw power.
* Missing values (NaN) are allowed. They stay missing in the output.
* Any number of channels (at least 16) and any time step. Running time grows with the size of the
  data: about 6 s for 1300 × 256, and about 30 s for 640 × 1024.

## How well it works on other data

The built-in network learnt from LRO-H1 drift scans: 256 channels of 9.4 kHz and one spectrum
every ~10 s. I tested it on a day of LRO-H1 data it never saw, changed to mimic other instruments,
with known interference added. The table gives the fraction found, at 5σ / 15σ per pixel:

| Data | False flags (clean data) | Steady carrier | Intermittent carrier | Drifting carrier |
|---|---|---|---|---|
| 256 channels (native) | 0.019% | 0.33 / 0.39 | 0.13 / 0.38 | 0.33 / 1.00 |
| 128 channels (coarser) | 0.14% | 0.00 / 0.09 | 0.03 / 0.37 | 0.39 / 1.00 |
| 1024 channels (finer, simulated) | 0.000% | 0.17 / 1.00 | 0.20 / 0.49 | 0.14 / 1.00 |
| 256 channels, half the time resolution | 0.18% | 0.09 / 0.08 | 0.08 / 0.33 | 0.29 / 1.00 |

The routine works across resolutions. False flags stay low everywhere, and drifting carriers are
found reliably in all cases. Steady carriers are the hardest at coarse resolution or slow cadence.
A broadband burst that is an exact copy of the sky spectrum can't be told apart from a receiver
gain jump. The routine deliberately divides those out rather than flagging them; bursts with
spectral structure are found (53% at 15σ in the full evaluation).

**For a different instrument:** look at the `_rfi.png` pictures first. If the network misses
your local interference, or flags something real, open the data in the **HI RFI Cleaner**
program (Review & teach tab, ezCol files), mark the problems, train, and use the resulting model
here with `--model my_instrument.hirfi`.

## How it works (short)

For each stream:
1. Sudden receiver gain steps are measured and divided out.
2. Two residual waterfalls are made: power relative to a running median in time, and power
   relative to a running median in frequency.
3. A small U-Net (a convolutional neural network) gives every pixel an RFI probability.
4. Pixels above the threshold are flagged, plus isolated spikes above 7σ and a ±1-channel guard.
   In sky data, a steady narrow feature is flagged only if it lasts most of the file, because
   narrow cold hydrogen also looks steady for a while but drifts with the sky.
5. Spectra with more than 8% of channels flagged are flagged whole.
6. Flagged values are repaired by interpolating in time from clean neighbours (or across frequency
   for long-lasting carriers). Unflagged values are left untouched.

Rebuilding: `build_hline_rfi.py` makes `hline_rfi.py` from `hline_rfi_template.py`, the core
functions of `hi_rfi_clean.py` (copied unchanged) and the weights of a `.hirfi` model, for example
`python build_hline_rfi.py my_model.hirfi` to build in a model you trained yourself.
