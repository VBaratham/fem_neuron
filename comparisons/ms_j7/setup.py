"""Download Mainen & Sejnowski 1996 (ModelDB 2488) into ./cells/ next to this
file, and compile its NMODL mechanisms via fem_neuron's compile_mods.

Run once::

    python comparisons/ms_j7/setup.py

The ms_j7 scenario reads ``cells/`` relative to its own directory. The
M&S archive is not redistributed inside this repository — ModelDB 2488 is
shared under ModelDB's default reuse policy, not an explicit FOSS
license, so we fetch on demand instead of vendoring.
"""
from __future__ import annotations
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
CELLS_DIR = HERE / "cells"
URL = "https://modeldb.science/download/2488"  # ModelDB direct-download endpoint
ARCHIVE_INNER = "cells"  # subdir inside the zip we want


def main() -> int:
    if (CELLS_DIR / "demofig1.hoc").is_file():
        print(f"already installed at {CELLS_DIR}")
    else:
        print(f"downloading ModelDB 2488 from {URL} …")
        with urllib.request.urlopen(URL) as resp:
            data = resp.read()
        print(f"  {len(data) / 1024:.1f} KiB; extracting …")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            tmp = HERE / "_modeldb_extract"
            tmp.mkdir(exist_ok=True)
            z.extractall(tmp)
        # Find the cells/ dir inside the extracted tree.
        candidates = list(tmp.rglob(ARCHIVE_INNER))
        if not candidates:
            sys.exit(f"no '{ARCHIVE_INNER}' dir found in archive")
        src = candidates[0]
        if CELLS_DIR.exists():
            shutil.rmtree(CELLS_DIR)
        shutil.move(str(src), str(CELLS_DIR))
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"  → {CELLS_DIR}")

    print("compiling NMODL mechanisms (this takes ~10s) …")
    # fem_nrnivmodl runs NEURON's nrnivmodl AND fem_neuron's codegen
    # translator in one shot, so the cells/ dir ends up with both
    # ``arch/libnrnmech.{so,dylib}`` for NEURON and a ``_fem_neuron_generated/``
    # tree of Python IonicModel subclasses for fem_neuron.
    rc = subprocess.run(["fem_nrnivmodl", str(CELLS_DIR)], text=True).returncode
    if rc != 0:
        print("fem_nrnivmodl failed", file=sys.stderr)
        return rc
    print(f"\nready: {CELLS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
