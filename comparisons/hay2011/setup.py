"""Download Hay et al. 2011 L5b pyramidal cell models (ModelDB 139653) into
./cells/ next to this file and compile the NMODL mechanisms with
fem_nrnivmodl.

Run once::

    python comparisons/hay2011/setup.py

Like the M&S scenario, the archive is fetched on demand rather than
redistributed (ModelDB's default reuse policy, no explicit license).
The .mod files are copied to the cells/ root so NEURON's compiled
library and fem_neuron's generated mechanisms are both auto-discovered
when the runner cd's there.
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
URL = "https://modeldb.science/download/139653"
ARCHIVE_ROOT = "L5bPCmodelsEH"


def main() -> int:
    if (CELLS_DIR / "models" / "L5PCtemplate.hoc").is_file():
        print(f"already installed at {CELLS_DIR}")
    else:
        print(f"downloading ModelDB 139653 from {URL} …")
        with urllib.request.urlopen(URL) as resp:
            data = resp.read()
        tmp = HERE / "_modeldb_extract"
        tmp.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(tmp)
        src = next(p for p in tmp.rglob(ARCHIVE_ROOT) if "__MACOSX" not in p.parts)
        if CELLS_DIR.exists():
            shutil.rmtree(CELLS_DIR)
        shutil.move(str(src), str(CELLS_DIR))
        shutil.rmtree(tmp, ignore_errors=True)
        for mod in (CELLS_DIR / "mod").glob("*.mod"):
            shutil.copy(mod, CELLS_DIR / mod.name)
        print(f"  → {CELLS_DIR}")

    print("compiling NMODL mechanisms …")
    rc = subprocess.run(["fem_nrnivmodl", str(CELLS_DIR)], text=True).returncode
    if rc != 0:
        print("fem_nrnivmodl failed", file=sys.stderr)
        return rc
    print(f"\nready: {CELLS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
