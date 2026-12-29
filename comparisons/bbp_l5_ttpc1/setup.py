"""Download the Blue Brain Project's L5_TTPC1_cADpyr232_1 cell model into
./cells/ next to this file and compile its NMODL mechanisms with
fem_nrnivmodl.

Run once::

    python comparisons/bbp_l5_ttpc1/setup.py

The package comes from the Neocortical Microcircuit Collaboration portal
(Markram et al. 2015; Ramaswamy et al. 2015) under CC BY-NC-SA 4.0 and is
fetched on demand rather than redistributed. Its synapses are left out:
their .mod files hold C code (VERBATIM) that the codegen can't translate,
and the comparison doesn't use them.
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
PACKAGE = "L5_TTPC1_cADpyr232_1"
URL = ("https://bbp.epfl.ch/nmc-portal/assets/documents/static/downloads-zip/"
       f"{PACKAGE}.zip")
SYNAPSE_STUB = """begintemplate synapses_0fb1ca4724
public load_synapses
proc load_synapses() { }
endtemplate synapses_0fb1ca4724
"""


def main() -> int:
    if (CELLS_DIR / "template.hoc").is_file():
        print(f"already installed at {CELLS_DIR}")
    else:
        print(f"downloading {URL} …")
        with urllib.request.urlopen(URL) as resp:
            data = resp.read()
        tmp = HERE / "_nmc_extract"
        tmp.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(tmp)
        shutil.move(str(tmp / PACKAGE), str(CELLS_DIR))
        shutil.rmtree(tmp, ignore_errors=True)
        for mod in (CELLS_DIR / "mechanisms").glob("*.mod"):
            if not mod.name.startswith("Prob"):
                shutil.copy(mod, CELLS_DIR / mod.name)
        (CELLS_DIR / "synapses" / "synapses.hoc").write_text(SYNAPSE_STUB)
        # On case-insensitive disks clang takes VERSION for C++'s <version>.
        (CELLS_DIR / "VERSION").rename(CELLS_DIR / "VERSION.txt")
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
