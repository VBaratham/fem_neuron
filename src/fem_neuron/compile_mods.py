"""CLI: ``python -m fem_neuron.compile_mods <dir>`` — fem_neuron's `nrnivmodl`.

Walks a directory of NEURON `.mod` files, parses each via the BBP nmodl
Python AST that ships with NEURON, runs the codegen pipeline
(`fem_neuron._codegen`), and emits a Python file per mechanism into
``<dir>/_fem_neuron_generated/<suffix>.py``. The output directory is a
regular Python package (we drop an ``__init__.py`` next to the
generated files) so the user can register the resulting `IonicModel`
subclasses with the shim::

    python -m fem_neuron.compile_mods ./mods/

    from fem_neuron import h
    h.load_mechanisms("./mods/_fem_neuron_generated")
    sec.insert("CaT")  # whatever SUFFIX the .mod declared

VERBATIM blocks raise ``NotImplementedError`` per the M6 limitation
note; the CLI prints which file/line tripped the check and continues
with the next mod file (so one bad mech doesn't block the rest of a
big channel library).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ._codegen import extract_spec, parse_mod, write_python


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m fem_neuron.compile_mods",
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
    print(f"compiled: {n_ok} ok, {n_err} skipped/errored")
    print(f"output:   {out_dir}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
