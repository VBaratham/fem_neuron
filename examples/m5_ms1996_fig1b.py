"""M&S 1996 Figure 1b end-to-end: drop-in NEURON workflow on j7 cell.

Mainen & Sejnowski 1996 published 4 cell figures (1a–1d), each on a
different morphology. fig1b uses cells/j7.hoc (Layer 4 Stellate,
93 sections, native pt3d reconstruction). Smallest section count of
the four pt3d cells. The model inserts all six published channels:
``pas`` and ``na`` everywhere, ``kv`` on soma+axon-hill+axon-iseg,
``km kca ca cad`` on dendritic sections — exercises the full
ca → cad → kca cross-mechanism chain we wired up in M5.

Workflow this script demonstrates::

    # nrnivmodl mod/                  ← canonical NEURON
    python -m fem_neuron.compile_mods cells/

    # from neuron import h            ← canonical NEURON
    from fem_neuron import h

    h.load_file("cells_wrapper.hoc")  # loads demofig1.hoc + calls fig1b()
    h.tstop = 20                      # short first run; full M&S is 1000 ms
    h.run()                           # equivalent to finitialize() + continuerun(tstop)

Expected wall time on a single-process machine: tens of minutes
(93-section graded FEM mesh, hundreds of timesteps). For real
M&S validation against NEURON, lift tstop to 1000 ms after a smoke
run confirms the AP morphology looks right.

This script:
  1. Generates a wrapper HOC that loads demofig1 and triggers fig1b.
  2. Runs `compile_mods` (both FEM-side codegen and nrnivmodl).
  3. Shells into the M&S directory and runs the simulation.
  4. Records V_m at soma(0.5) and prints peak / AHP / spike count.

Usage::

    # First time only — download M&S 1996 from ModelDB 2488:
    curl -s -L -o /tmp/ms_2488.zip 'https://modeldb.science/download/2488'
    unzip -q /tmp/ms_2488.zip -d /tmp/

    python examples/m5_ms1996_fig1b.py [--ms-dir /tmp/ms_2488/cells] [--tstop 20]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--ms-dir", type=Path, default=Path("/tmp/ms_2488/cells"),
        help="Path to the unzipped M&S ModelDB 2488 cells/ directory.",
    )
    parser.add_argument(
        "--tstop", type=float, default=20.0,
        help="Simulation time in ms (default 20 = enough for 1–2 APs). "
             "M&S's published protocol uses 1000 ms.",
    )
    parser.add_argument(
        "--skip-compile", action="store_true",
        help="Skip `compile_mods` (assume mods already compiled).",
    )
    parser.add_argument(
        "--primitive-shape", default="polygonal_prism",
        choices=["cylinder_cone", "polygonal_prism", "swept_polygonal_prism"],
        help="Mesh primitive (default: polygonal_prism — required to get past "
             "gmsh's 'periodic surface' failure on j7).",
    )
    parser.add_argument(
        "--fig", default="1b", choices=["1a", "1b", "1c", "1d"],
        help="Which M&S Fig 1 panel: "
             "1a=lcAS3 (L3 Aspiny, 1 section), "
             "1b=j7 (L4 Stellate, 81 sec — default), "
             "1c=j8 (L3 Pyramid, 105 sec — biggest), "
             "1d=j4a (small).",
    )
    parser.add_argument(
        "--cross-section-n", type=int, default=8,
        help="Polygon side count when primitive_shape is polygonal_prism. "
             "Default 8 = practical balance for j7-class cells.",
    )
    parser.add_argument(
        "--h-membrane-um", type=float, default=3.0,
        help="Mesh edge length near membrane. Default 3.0 µm = j7-tractable.",
    )
    parser.add_argument(
        "--simplify-pt3d", action="store_true", default=True,
        help="Use first+last pt3d only (one prism per section). On by default "
             "for j7-class cells.",
    )
    parser.add_argument(
        "--no-simplify-pt3d", dest="simplify_pt3d", action="store_false",
    )
    parser.add_argument(
        "--direct-solver", action="store_true",
        help="Use MUMPS direct solver. Required for large branched cells "
             "(>10 sections) — iterative solver hits matrix conditioning "
             "limits and produces zero V_m response (see commit 3ddec79).",
    )
    parser.add_argument(
        "--lhs-stride", type=int, default=1,
        help="reassemble_lhs_every N. With direct_solver, MUMPS factors "
             "1/N as often. Calibrated 2.14× speedup at N=10 on j7.",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output npz path (default: figures/m5_ms1996_fig1b_vm.npz).",
    )
    args = parser.parse_args()

    ms_dir: Path = args.ms_dir.resolve()
    if not (ms_dir / "demofig1.hoc").is_file():
        print(f"error: {ms_dir}/demofig1.hoc not found.", file=sys.stderr)
        print("       Download M&S 1996 from ModelDB 2488 first.", file=sys.stderr)
        return 2

    # Wrapper HOC that fires fig{1a|1b|1c|1d}() and sets tstop to our override.
    wrapper = ms_dir / f"_fig{args.fig}_wrapper.hoc"
    wrapper.write_text(f"""\
load_file("nrngui.hoc")
load_file("demofig1.hoc")
fig{args.fig}()
tstop = {args.tstop}
""")

    if not args.skip_compile:
        print(f"Compiling mods in {ms_dir} …")
        t0 = time.time()
        result = subprocess.run(
            [sys.executable, "-m", "fem_neuron.compile_mods", str(ms_dir),
             "--continue-on-error"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"compile_mods failed: {result.stderr}", file=sys.stderr)
            return 1
        print(f"  done in {time.time()-t0:.1f}s")

    # Switch CWD into the M&S directory so the shim's auto-discovery
    # (and NEURON's auto-load of ./<arch>/libnrnmech.dylib) finds the
    # compiled artifacts.
    print(f"\nSwitching CWD to {ms_dir} …")
    os.chdir(ms_dir)

    print("Importing fem_neuron.h (auto-discovers compiled mechs) …")
    from fem_neuron import h, config
    config.mesh.primitive_shape = args.primitive_shape
    config.mesh.cross_section_n = args.cross_section_n
    config.mesh.h_membrane_um = args.h_membrane_um
    config.mesh.simplify_pt3d_polyline = args.simplify_pt3d
    config.solver.direct_solver = args.direct_solver
    config.solver.reassemble_lhs_every = args.lhs_stride
    print(f"  config.mesh: primitive_shape={args.primitive_shape}, "
          f"n={args.cross_section_n}, h_membrane={args.h_membrane_um} µm, "
          f"simplify_pt3d={args.simplify_pt3d}")
    print(f"  config.solver: direct_solver={args.direct_solver}, "
          f"lhs_stride={args.lhs_stride}")
    print(f"  registered: {sorted(h._mech_registry.known_suffixes())}")
    print(f"  NEURON DLLs: {[str(p) for p in h._neuron_dlls]}")

    print("\nLoading wrapper HOC (demofig1 + fig1b()) …")
    t0 = time.time()
    h.load_file(str(wrapper))
    print(f"  parsed in {time.time()-t0:.1f}s — {len(h._sections)} sections, "
          f"{len(h._iclamps)} iclamp(s)")

    # Stash V_m at soma(0.5) for inspection.
    soma = next((s for s in h._sections if s.name == "soma"), None)
    if soma is None:
        # Some M&S morphologies name the soma differently; fall back to first.
        soma = h._sections[0]
        print(f"  soma not found; falling back to {soma.name!r}")
    v_vec = h.Vector().record(soma(0.5)._ref_v)
    t_vec = h.Vector().record(h._ref_t)

    print(f"\nh.tstop = {h.tstop} ms; h.dt = {h.dt} ms; "
          f"v_init = {h._v_init} mV; celsius = {h.celsius}°C")
    print(f"Running h.run() — this is the FEM solve, may take a while …")
    t0 = time.time()
    h.run()
    print(f"  done in {time.time()-t0:.1f}s")

    import numpy as np
    t = np.asarray(t_vec.to_python())
    v = np.asarray(v_vec.to_python())
    if len(v) == 0:
        print("error: no V_m samples recorded.", file=sys.stderr)
        return 1
    print(f"\nV_m at soma(0.5):")
    print(f"  range:  {v.min():.2f} to {v.max():.2f} mV")
    # Crude spike count: zero-crossings on a thresholded signal.
    above = v > 0.0
    n_spikes = int(np.sum(np.diff(above.astype(int)) == 1))
    print(f"  AP-like crossings of 0 mV (rising): {n_spikes}")

    # Save trace.
    out = args.out or (Path(__file__).parent / "figures" / "m5_ms1996_fig1b_vm.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        t_ms=t,
        v_mV=v,
        primitive_shape=args.primitive_shape,
        cross_section_n=args.cross_section_n,
        h_membrane_um=args.h_membrane_um,
        simplify_pt3d=args.simplify_pt3d,
        tstop_ms=args.tstop,
    )
    print(f"\nTrace saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
