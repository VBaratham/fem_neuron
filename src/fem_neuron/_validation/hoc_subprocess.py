"""Run NEURON's HOC parser in an isolated subprocess and return the
section graph as JSON.

M6.5 building block. The user calls ``h.load_file("model.hoc")`` on our
shim; the shim spawns a clean Python subprocess where it's safe to
``from neuron import h``, runs ``h.load_file(...)`` inside that
subprocess, and walks ``h.allsec()`` + ``sec.psection()`` to extract
the parsed cell description. The parent process deserializes that into
``_Section`` objects (next slice) so ``continuerun`` can route to the
FEM solver.

Why a subprocess: ``from neuron import h`` initializes NEURON's MPI
bindings via env-var detection (see ``feedback_neuron_mpiexec_hang.md``);
running it in the parent process would conflict with mpi4py + dolfinx +
cgx. The subprocess pattern, used elsewhere in this package, is the
established workaround.

Output schema (returned to parent as a JSON-able dict):
    {
        "sections": [
            {
                "name":     <str>,                 # h.secname(sec=sec)
                "L":        <float>,               # µm
                "diam":     <float>,               # µm  (uniform diam)
                "Ra":       <float>,               # Ω·cm
                "cm":       <float>,               # µF/cm²
                "nseg":     <int>,
                "pt3d":     [[x, y, z, diam], …]    # µm; empty if not set
                "parent":   {"name": <str>, "x": <float>} | None,
                "child_x":  <float>,                # 0 or 1, where on
                                                    # *this* sec the
                                                    # parent connects
                "mechanisms": {                     # density mechs
                    "<suffix>": {<param>: <float>, …},
                    …
                },
            },
            …
        ],
        "iclamps": [
            {"sec_name": <str>, "x": <float>,
             "delay": <float>, "dur": <float>, "amp": <float>},
            …
        ],
        "globals": {"celsius": <float>, "dt": <float>,
                    "tstop": <float> | None},
        # Plus mechanism-suffix → parameter list (for the codegen path
        # to know what the .mod file declared, since psection returns
        # the post-evaluation values not the source NMODL definition).
    }
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


# -----------------------------------------------------------------------------
# Public driver — callable from the shim (typically from rank 0 only).
# -----------------------------------------------------------------------------


def parse_hoc_subprocess(
    hoc_path: str | Path,
    *,
    extra_load_files: list[str] | None = None,
    nrn_load_dlls: list[str] | None = None,
    mech_global_specs: dict | None = None,
) -> dict:
    """Load `hoc_path` in a clean NEURON subprocess and return the parsed cell.

    Parameters
    ----------
    hoc_path : str | Path
        Path to the top-level HOC file (e.g. M&S's ``init.hoc``).
    extra_load_files : list[str] | None
        Additional HOC files to ``h.load_file`` after the main one. Useful
        when the model's ``init.hoc`` doesn't itself load morphology
        files.
    nrn_load_dlls : list[str] | None
        Compiled-mechanism shared libraries to ``h.nrn_load_dll`` before
        loading the HOC (since the HOC's ``insert <mech>`` calls require
        the mechanisms to be registered with NEURON first). Typically the
        ``./<arch>/.libs/libnrnmech.so`` produced by ``nrnivmodl``.
    mech_global_specs : dict[str, list[str]] | None
        ``{suffix: [param_names]}`` allow-list of NMODL GLOBAL parameters
        to query via ``h.<param>_<suffix>`` after the HOC loads. The
        caller (typically ``_HFacade.load_file``) builds this from the
        registered codegen classes' constructor kwargs so we capture
        any HOC-set GLOBAL overrides (e.g. M&S's ``vshift_na = -5``).

    Returns
    -------
    dict
        JSON-serializable description of the parsed cell. See module
        docstring for schema.
    """
    config = {
        "kind": "parse_hoc",
        "hoc_path": str(Path(hoc_path).resolve()),
        "extra_load_files": [str(p) for p in (extra_load_files or [])],
        "nrn_load_dlls": [str(p) for p in (nrn_load_dlls or [])],
        "mech_global_specs": dict(mech_global_specs or {}),
    }
    return _run_subprocess(config)


# -----------------------------------------------------------------------------
# Subprocess plumbing.
# -----------------------------------------------------------------------------


def _run_subprocess(config: dict) -> dict:
    """Invoke this module as a script in a clean MPI-free environment."""
    with tempfile.TemporaryDirectory(prefix="hoc_sub_") as tmp:
        tmp_path = Path(tmp)
        config_path = tmp_path / "config.json"
        out_path = tmp_path / "result.json"
        config_path.write_text(json.dumps(config))

        # Strip MPI env vars so NEURON doesn't try to init its own MPI —
        # same pattern as `neuron_subprocess.py`.
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith(("OMPI_", "MPICH_", "PMI_", "HYDRA_",
                                  "MPI_", "I_MPI_", "MV2_"))
        }
        for k in ("PMIX_RANK", "PMIX_NSPACE", "PMIX_SERVER_URI3",
                  "PMIX_GDS_MODULE", "OMPI_COMM_WORLD_RANK",
                  "OMPI_COMM_WORLD_SIZE", "OMPI_UNIVERSE_SIZE"):
            env.pop(k, None)

        cmd = [
            sys.executable, "-u", "-m",
            "fem_neuron._validation.hoc_subprocess",
            "--config", str(config_path), "--output", str(out_path),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"HOC subprocess failed (exit {res.returncode}):\n"
                f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
            )
        if not out_path.exists():
            raise RuntimeError(
                f"HOC subprocess finished but didn't produce {out_path}.\n"
                f"--- stdout tail ---\n{res.stdout[-2000:]}"
            )
        return json.loads(out_path.read_text())


# -----------------------------------------------------------------------------
# Entry point — runs in the *clean* subprocess; importing NEURON is OK here.
# -----------------------------------------------------------------------------


def _parse_hoc(config: dict) -> dict:
    """Inside the clean subprocess: actually load + walk the HOC."""
    from neuron import h

    h.load_file("stdrun.hoc")  # standard run-control library

    # Load any compiled mechanism libraries first (required so the HOC's
    # `insert <mech>` succeeds). NEURON also auto-loads from
    # `<cwd>/<arch>/libnrnmech.*` on import; if that's the same library
    # we'd be loading explicitly, the second load raises "user defined
    # name already exists" — treat that as benign (mechs are registered
    # exactly once, by NEURON's auto-load).
    for dll in config.get("nrn_load_dlls", []):
        try:
            ok = h.nrn_load_dll(dll)
        except RuntimeError as exc:
            if "already exists" in str(exc):
                continue
            raise
        if not ok:
            raise RuntimeError(f"h.nrn_load_dll({dll!r}) failed (returned 0)")

    # The main HOC. Resolve relative include paths from the directory
    # containing the file — many models do `xopen("subfile.hoc")` from
    # `init.hoc` which only works if CWD is right.
    hoc_path = Path(config["hoc_path"])
    cwd_before = Path.cwd()
    try:
        os.chdir(hoc_path.parent)
        ok = h.load_file(hoc_path.name)
        if not ok:
            raise RuntimeError(f"h.load_file({hoc_path}) returned 0")
        for extra in config.get("extra_load_files", []):
            ok = h.load_file(str(extra))
            if not ok:
                raise RuntimeError(f"h.load_file({extra}) returned 0")
    finally:
        os.chdir(cwd_before)

    # Many M&S-style HOC files describe sections by `L = …; diam = …`
    # plus topology and never call `pt3dadd` explicitly (e.g. M&S's
    # `cells/lcAS3.hoc`, the L3-Aspiny). Our branched mesher needs
    # pt3d. Asking NEURON to synthesize 3D coords from L + topology
    # via `define_shape()` is the canonical fix — populates h.n3d
    # with auto-placed points consistent with each section's L.
    # It also re-attaches every child to its parent's 3D position, undoing
    # deliberate moves; HOC that sets `fem_neuron_keep_shape = 1` opts out.
    try:
        if not getattr(h, "fem_neuron_keep_shape", 0):
            h.define_shape()
    except Exception:  # pragma: no cover - older NEURONs may name it differently
        pass

    return _serialize_h(h, mech_global_specs=config.get("mech_global_specs", {}))


def _serialize_h(h, *, mech_global_specs: dict | None = None) -> dict:
    """Walk h.allsec() + h's point-process collections and serialize."""
    sections = []
    for sec in h.allsec():
        sections.append(_serialize_section(h, sec))

    # Capture HOC-set mechanism GLOBAL parameters. ``psection['density_mechs']``
    # only carries RANGE values per-section; GLOBALs live as ``h.<param>_<suffix>``.
    # The caller passes a ``{suffix: [param_names]}`` allow-list of which
    # globals to query (built from the codegen classes' constructor kwarg
    # signatures — kwargs the channel actually accepts). M&S sets
    # ``vshift_na = -5`` this way and that override is critical for
    # matching its threshold-crossing behavior.
    mech_globals = _collect_mech_globals(h, mech_global_specs or {})

    # IClamps — NEURON keeps point processes alive on their parent
    # section. We collect them by walking h.allsec() and inspecting
    # the section.psection() output; that's authoritative for what
    # NEURON sees as attached to each section.
    iclamps = []
    for sec in h.allsec():
        psec = sec.psection()
        for pp in psec.get("point_processes", {}).get("IClamp", []):
            iclamps.append({
                "sec_name": h.secname(sec=sec),
                "x": float(pp.get_segment().x) if hasattr(pp, "get_segment") else 0.5,
                "delay": float(pp.delay),
                "dur":   float(pp.dur),
                "amp":   float(pp.amp),
            })

    globals_ = {
        "celsius": float(h.celsius),
        "dt":      float(h.dt),
        "tstop":   float(h.tstop) if hasattr(h, "tstop") else None,
        "v_init":  float(h.v_init) if hasattr(h, "v_init") else None,
    }

    return {
        "sections":     sections,
        "iclamps":      iclamps,
        "globals":      globals_,
        "mech_globals": mech_globals,
    }


def _collect_mech_globals(h, specs: dict) -> dict:
    """For each ``{suffix: [param_names]}`` spec, query ``h.<param>_<suffix>``
    and capture the value if NEURON recognises the symbol.

    Per-section RANGE PARAMETERs are captured separately via
    ``psection['density_mechs']``; this catches NMODL GLOBALs (and
    the ``PARAMETER`` defaults underlying RANGE vars when no section
    overrides them). The shim merges these into per-section
    ``_mech_params`` as a low-priority backstop, so a per-section
    HOC override of the same name still wins.
    """
    out = {}
    for suffix, names in specs.items():
        params = {}
        for name in names:
            symbol = f"{name}_{suffix}"
            try:
                val = getattr(h, symbol)
            except (AttributeError, TypeError):
                continue
            try:
                params[name] = float(val)
            except (TypeError, ValueError):
                continue
        if params:
            out[suffix] = params
    return out


def _serialize_section(h, sec) -> dict:
    """Convert one NEURON Section into a JSON-able dict."""
    name = h.secname(sec=sec)
    psec = sec.psection()

    # 3D points if `pt3dadd` was used — otherwise the section is
    # described only by L/diam.
    n3d = int(h.n3d(sec=sec))
    pt3d = []
    for i in range(n3d):
        pt3d.append([
            float(h.x3d(i, sec=sec)),
            float(h.y3d(i, sec=sec)),
            float(h.z3d(i, sec=sec)),
            float(h.diam3d(i, sec=sec)),
        ])

    # Parent connection — NEURON's SectionRef tells us the parent and
    # the orientation. ``parent_x`` is *where on the parent* this
    # section attaches; ``orientation`` is which end of the child is at
    # parent_x (typically 0, meaning child's `0` end attaches to the
    # parent at the given parent_x; less commonly 1).
    parent = None
    child_x = 0.0
    sref = h.SectionRef(sec=sec)
    if sref.has_parent():
        parent_sec = sref.parent
        parent = {
            "name": h.secname(sec=parent_sec),
            "x":    float(h.parent_connection(sec=sec)),
        }
        child_x = float(h.section_orientation(sec=sec))

    # Density mechanisms — psection['density_mechs'] is a nested dict
    # mapping mech-suffix to a {param: list-of-per-segment-values}.
    # We collapse to a single value per param when the values are
    # uniform across segments; otherwise keep them as a list.
    mechanisms = {}
    for mech_suffix, params in psec.get("density_mechs", {}).items():
        flat = {}
        for param, values in params.items():
            arr = list(values)
            if all(v == arr[0] for v in arr):
                flat[param] = float(arr[0])
            else:
                flat[param] = [float(v) for v in arr]
        mechanisms[mech_suffix] = flat

    # Per-section ion reversals + concentrations. ``psection['ions']``
    # is ``{ion_name: {ena|ek|eca|nai|nao|...: [per-segment-values]}}``
    # — these are the ASSIGNED-block values NEURON exposes after a
    # HOC like ``forall ena = 60`` (which does NOT show up under
    # ``density_mechs``). The shim captures them so we can later plumb
    # ena/ek/eca into the FEM problem (cgx today computes ion['E']
    # from initial concentrations via Nernst, which doesn't match
    # NEURON's "constant ena=60" semantics).
    ions = {}
    for ion_name, fields in psec.get("ions", {}).items():
        flat = {}
        for k, v in fields.items():
            arr = list(v)
            if not arr:
                continue
            if all(x == arr[0] for x in arr):
                flat[k] = float(arr[0])
            else:
                flat[k] = [float(x) for x in arr]
        if flat:
            ions[ion_name] = flat

    return {
        "name":   name,
        "L":      float(sec.L),
        "diam":   float(sec.diam),
        "Ra":     float(sec.Ra),
        "cm":     float(sec.cm),
        "nseg":   int(sec.nseg),
        "pt3d":   pt3d,
        "parent": parent,
        "child_x": child_x,
        "mechanisms": mechanisms,
        "ions": ions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    kind = config["kind"]
    if kind == "parse_hoc":
        out = _parse_hoc(config)
    else:
        raise ValueError(f"Unknown kind: {kind!r}")
    args.output.write_text(json.dumps(out, indent=2))
    print(f"HOC subprocess: wrote parsed cell ({len(out['sections'])} sections, "
          f"{len(out['iclamps'])} iclamps) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
