"""CLI: ``python -m fem_neuron.compile_mods <dir>`` — fem_neuron's `nrnivmodl`.

Walks a directory of NEURON `.mod` files and produces TWO compiled
artifacts side-by-side:

  1. ``<dir>/_fem_neuron_generated/<suffix>.py`` — Python `IonicModel`
     subclasses from the codegen pipeline. The shim's auto-discovery
     picks these up so `sec.insert("<suffix>")` works in user code.
  2. ``<dir>/<arch>/libnrnmech.{dylib,so}`` — the standard NEURON
     compiled mechanism library, produced by running ``nrnivmodl``
     in `<dir>`. Required when `h.load_file("model.hoc")` ingests a
     HOC that does ``insert <suffix>`` (the NEURON subprocess parser
     has to load these to recognize the suffix).

Running both is the moral equivalent of NEURON's `nrnivmodl <dir>`
plus our codegen — one command, one workflow. Use ``--no-nrnivmodl``
to skip the NEURON-side compile (e.g. on systems without a working
nrnivmodl, or if you only need the FEM solve and won't use HOC).

VERBATIM blocks raise ``NotImplementedError`` per the M6 limitation
note; the CLI prints which file/line tripped the check and continues
with the next mod file (so one bad mech doesn't block the rest of a
big channel library).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from ._codegen import extract_spec, parse_mod, write_python


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fem_nrnivmodl",
        description=__doc__.split("\n\n", 1)[0],
    )
    parser.add_argument(
        "mod_dir", type=Path,
        help="Directory containing one or more `.mod` files.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Where to write generated Python (default: <mod_dir>/_fem_neuron_generated).",
    )
    parser.add_argument(
        "--continue-on-error", action="store_true",
        help="Skip mod files that fail (e.g. VERBATIM); print the error and continue.",
    )
    parser.add_argument(
        "--no-nrnivmodl", action="store_true",
        help="Skip the NEURON-side compile (`nrnivmodl <dir>`). Use when "
             "you only need the FEM-side IonicModel classes and won't ingest "
             "HOC files.",
    )
    args = parser.parse_args(argv)

    mod_dir = args.mod_dir.resolve()
    if not mod_dir.is_dir():
        print(f"error: {mod_dir} is not a directory", file=sys.stderr)
        return 2

    out_dir = args.out_dir if args.out_dir else (mod_dir / "_fem_neuron_generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    init = out_dir / "__init__.py"
    if not init.exists():
        init.write_text(
            '"""GENERATED — IonicModel subclasses produced by '
            '`python -m fem_neuron.compile_mods`."""\n'
        )

    mod_paths = sorted(mod_dir.glob("*.mod"))
    if not mod_paths:
        print(f"warning: no `.mod` files found under {mod_dir}", file=sys.stderr)
        return 1

    n_ok, n_err = 0, 0
    for mod_path in mod_paths:
        try:
            spec = extract_spec(parse_mod(mod_path))
            target = out_dir / f"{spec.suffix}.py"
            write_python(spec, mod_path, target)
            print(f"  {mod_path.name:30s} -> {target.relative_to(out_dir.parent)}  (SUFFIX={spec.suffix})")
            n_ok += 1
        except NotImplementedError as exc:
            n_err += 1
            print(f"  {mod_path.name:30s} -> SKIP: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                return 1
        except Exception as exc:  # noqa: BLE001 — surface any codegen bug clearly
            n_err += 1
            print(f"  {mod_path.name:30s} -> ERROR: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            if not args.continue_on_error:
                raise

    print()
    print(f"FEM-side: compiled {n_ok} ok, {n_err} skipped/errored")
    print(f"output:   {out_dir}")

    # NEURON-side compile via nrnivmodl, unless skipped.
    if not args.no_nrnivmodl:
        nrn_status = _run_nrnivmodl(mod_dir)
        if nrn_status is not None:
            print(f"NEURON-side library: {nrn_status}")
        elif shutil.which("nrnivmodl"):
            return 1   # ran and failed; the error is already printed
    return 0 if n_err == 0 else 1


def _run_nrnivmodl(mod_dir: Path) -> Path | None:
    """Run `nrnivmodl <mod_dir>` and return the path to the resulting
    libnrnmech library, or None if `nrnivmodl` isn't available.

    nrnivmodl writes its output to `<CWD>/<arch>/` — we run it with CWD
    set to `mod_dir`'s parent (so the arch dir lands next to the .mods,
    matching NEURON's canonical layout). Resulting library:
    `<mod_dir>/<arch>/libnrnmech.{dylib,so}`.
    """
    nrnivmodl = shutil.which("nrnivmodl")
    if nrnivmodl is None:
        print(
            "warning: `nrnivmodl` not on PATH — skipping NEURON-side compile.",
            file=sys.stderr,
        )
        return None

    # nrnivmodl args: directory of mods (or "." for CWD). Output goes to
    # CWD/<arch>/. We chdir into mod_dir and run with arg ".".
    print(f"\nNEURON-side: running `nrnivmodl .` in {mod_dir} …")
    try:
        result = subprocess.run(
            [nrnivmodl, "."],
            cwd=mod_dir,
            capture_output=True, text=True,
        )
    except OSError as exc:
        print(f"error: nrnivmodl failed to launch: {exc}", file=sys.stderr)
        return None

    if result.returncode != 0:
        print("error: nrnivmodl exited non-zero. stderr:", file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        return None

    # Find the resulting library.
    candidates = list(mod_dir.glob("*/libnrnmech.dylib")) + list(
        mod_dir.glob("*/libnrnmech.so")
    )
    if not candidates:
        print(
            "warning: nrnivmodl succeeded but no libnrnmech library found "
            f"under {mod_dir}",
            file=sys.stderr,
        )
        return None
    return candidates[0]


if __name__ == "__main__":
    raise SystemExit(main())
