"""Registry of compiled-from-NMODL `IonicModel` subclasses.

Resolves NMODL `SUFFIX` strings (e.g. ``"hh"``, ``"na"``, ``"kca"``) to
the Python ``IonicModel`` subclass produced by
``python -m fem_neuron.compile_mods``. Powers the auto-discovery
documented in the README: when the shim starts up, it walks the current
working directory looking for ``_fem_neuron_generated/`` packages and
imports every ``<suffix>.py`` it finds, keyed by the SUFFIX string.

Mirrors NEURON's auto-detection of ``./<arch>/.libs/libnrnmech.so``
after ``nrnivmodl`` — compile once, your script just works.

The built-in ``pas`` and ``hh`` mechanisms are pre-registered.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Iterable


class _Registry:
    """Maps NMODL suffix → IonicModel subclass."""

    def __init__(self):
        self._suffix_to_cls: dict[str, type] = {}
        self._builtins: set[str] = set()
        # Track which directories we've already scanned, to keep
        # `discover` idempotent across repeated calls.
        self._scanned_dirs: set[Path] = set()

    # -------------------------------------------------------------------
    # Registration.
    # -------------------------------------------------------------------

    def register(self, suffix: str, cls: type, *, builtin: bool = False) -> None:
        """Register `cls` as the implementation for NMODL `SUFFIX <suffix>`.

        Re-registration is allowed (later registrations win) so a user can
        load mechanisms from multiple directories with the same suffix —
        only the most recently loaded wins, mirroring NEURON's behavior.
        """
        self._suffix_to_cls[suffix] = cls
        if builtin:
            self._builtins.add(suffix)

    def get(self, suffix: str) -> type | None:
        """Return the IonicModel subclass for `suffix`, or None if unknown."""
        return self._suffix_to_cls.get(suffix)

    def has(self, suffix: str) -> bool:
        return suffix in self._suffix_to_cls

    def is_builtin(self, suffix: str) -> bool:
        return suffix in self._builtins

    def known_suffixes(self) -> list[str]:
        return sorted(self._suffix_to_cls.keys())

    # -------------------------------------------------------------------
    # Auto-discovery.
    # -------------------------------------------------------------------

    def discover_default(self) -> list[str]:
        """Auto-discover compiled mechanisms in the CWD.

        Scans ``./_fem_neuron_generated/`` and ``./*/_fem_neuron_generated/``
        for ``<suffix>.py`` modules. Returns the list of newly registered
        suffixes.
        """
        cwd = Path.cwd()
        paths: list[Path] = []
        # Top-level
        top = cwd / "_fem_neuron_generated"
        if top.is_dir():
            paths.append(top)
        # One level down (matches the default `compile_mods` output layout
        # where the user runs `compile_mods ./mods/` and gets
        # `./mods/_fem_neuron_generated/`)
        for child in cwd.iterdir():
            if child.is_dir() and child.name != "_fem_neuron_generated":
                candidate = child / "_fem_neuron_generated"
                if candidate.is_dir():
                    paths.append(candidate)
        return self.discover(paths)

    def discover_neuron_libs_default(self) -> list[Path]:
        """Auto-discover NEURON `libnrnmech.{dylib,so}` libraries in CWD.

        Mirrors `discover_default` for the FEM-side codegen output, but
        finds the NEURON-side compiled mechanism libraries produced by
        `nrnivmodl` (also bundled into `compile_mods` as the NEURON-side
        compile). Path layout: `./<arch>/libnrnmech.*` or
        `./<subdir>/<arch>/libnrnmech.*`. Returns absolute paths.
        """
        cwd = Path.cwd()
        out = _find_libnrnmech_under(cwd)
        for child in cwd.iterdir():
            if child.is_dir():
                out.extend(_find_libnrnmech_under(child))
        return out

    def discover(self, paths: Iterable[Path | str]) -> list[str]:
        """Scan each `path` for `<suffix>.py` modules and register them.

        Returns the list of newly registered suffixes.
        """
        registered: list[str] = []
        for raw in paths:
            p = Path(raw).resolve()
            if not p.is_dir():
                continue
            if p in self._scanned_dirs:
                continue
            self._scanned_dirs.add(p)

            for py in sorted(p.glob("*.py")):
                if py.name.startswith("_"):  # skip __init__.py and friends
                    continue
                suffix = py.stem
                cls = _import_generated_module(py, suffix)
                if cls is None:
                    continue
                self.register(suffix, cls)
                registered.append(suffix)
        return registered


# -----------------------------------------------------------------------------
# Module loading helpers.
# -----------------------------------------------------------------------------


def _find_libnrnmech_under(root: Path) -> list[Path]:
    """Find any `libnrnmech.{dylib,so}` one level under `root`.

    Matches NEURON's `<arch>/libnrnmech.*` layout (e.g. `arm64/`, `x86_64/`)
    that `nrnivmodl` produces. Returns absolute paths.
    """
    if not root.is_dir():
        return []
    out: list[Path] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        for ext in ("dylib", "so"):
            p = child / f"libnrnmech.{ext}"
            if p.exists():
                out.append(p.resolve())
    return out


def _import_generated_module(py_path: Path, suffix: str) -> type | None:
    """Import the generated module and return the IonicModel subclass.

    The generated module always defines exactly one class whose name is
    ``<Suffix-capitalized>Generated`` (see ``_codegen.emit._class_name_for``),
    e.g. ``hh.py`` defines ``HhGenerated``. We look that up directly.

    Tolerates broken / partially-generated files: any import error
    (syntax error, missing reference, etc.) is reported to stderr and
    the file is skipped — auto-discovery shouldn't fail the whole
    directory because one mech hit a known codegen gap.
    """
    import warnings
    expected_class = suffix[0].upper() + suffix[1:] + "Generated"
    # Use a unique module name so multiple `_fem_neuron_generated/`
    # directories on disk don't shadow each other in `sys.modules`.
    mod_name = f"_fem_neuron_loaded.{py_path.parent.parent.name}.{suffix}"

    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001 - any failure → skip this mech
        sys.modules.pop(mod_name, None)
        warnings.warn(
            f"fem_neuron auto-discovery: skipping {py_path.name} "
            f"({type(exc).__name__}: {exc}).",
            stacklevel=3,
        )
        return None
    cls = getattr(mod, expected_class, None)
    return cls


# -----------------------------------------------------------------------------
# Module-level singleton, mirroring NEURON's process-global mechanism table.
# -----------------------------------------------------------------------------


_REGISTRY: _Registry | None = None


def get_registry() -> _Registry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _Registry()
        _REGISTRY.register("pas", _PassiveBuiltin, builtin=True)
        _REGISTRY.register("hh", _HhBuiltin, builtin=True)
    return _REGISTRY


# Sentinel classes for the built-in mechanisms — the FEM dispatch in
# `_validation/cylinder_compare.py` keys off these to take the
# legacy in-tree paths (cgx's PassiveLeak / HodgkinHuxley) rather than
# trying to instantiate them as codegen-emitted classes.


class _PassiveBuiltin:
    """Sentinel — the shim's built-in `pas` mechanism."""


class _HhBuiltin:
    """Sentinel — the shim's built-in `hh` mechanism."""
