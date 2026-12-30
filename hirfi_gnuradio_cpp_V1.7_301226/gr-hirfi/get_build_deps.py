"""get_build_deps.py V1.2_121226 - fetch the header files needed to build gr-hirfi against radioconda's GNU Radio 3.10,
WITHOUT changing radioconda: everything goes into gr-hirfi/deps.

radioconda already has GNU Radio's libraries and the compiled Boost 1.86 libraries; it lacks only
  * the Boost 1.86 headers and CMake files   (conda-forge libboost-headers / libboost-devel 1.86.0, build _3)
  * the pybind11 headers                      (pybind11 2.13.6, ABI 4 as GNU Radio 3.10.12 was built with)

Run with radioconda's Python (it has the zstandard module needed to unpack conda packages):
    C:\\ProgramData\\radioconda\\python.exe get_build_deps.py
About 15 MB is downloaded from conda.anaconda.org and files.pythonhosted.org.
"""
import glob
import io
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEPS = os.path.join(HERE, "deps")
CONDA = "https://conda.anaconda.org/conda-forge/win-64/"
PKGS = ["libboost-headers-1.86.0-h57928b3_3.conda", "libboost-devel-1.86.0-h91493d7_3.conda"]
PYBIND_JSON = "https://pypi.org/pypi/pybind11/2.13.6/json"


def pybind_url():
    import json
    with urllib.request.urlopen(PYBIND_JSON) as r:
        files = json.load(r)["urls"]
    return [f["url"] for f in files if f["filename"] == "pybind11-2.13.6-py3-none-any.whl"][0]


def fetch(url, dest):
    if not os.path.exists(dest):
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)
    return dest


def unpack_conda(path, dest):
    import zstandard
    z = zipfile.ZipFile(path)
    n = [x for x in z.namelist() if x.startswith("pkg-")][0]
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(z.read(n))), mode="r|") as t:
        t.extractall(dest, filter="data")


def main():
    dl = os.path.join(DEPS, "dl")
    os.makedirs(dl, exist_ok=True)
    for p in PKGS:
        unpack_conda(fetch(CONDA + p, os.path.join(dl, p)), os.path.join(DEPS, "boost"))
    whl = os.path.join(dl, "pybind11-2.13.6-py3-none-any.whl")
    if not os.path.exists(whl):
        fetch(pybind_url(), whl)
    zipfile.ZipFile(whl).extractall(os.path.join(DEPS, "pybind11"))
    # Boost's CMake files look for the import libraries next to them: copy radioconda's (small .lib files)
    lib = os.path.join(sys.prefix, "Library", "lib")
    out = os.path.join(DEPS, "boost", "Library", "lib")
    for f in glob.glob(os.path.join(lib, "boost_*.lib")):
        shutil.copy2(f, out)
    print("OK: headers in", DEPS)


if __name__ == "__main__":
    main()
