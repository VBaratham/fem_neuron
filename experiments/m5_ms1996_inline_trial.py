"""Run one M&S j7 trial inline (no subprocess), so progress prints
flow live. Useful for diagnosing where the mesh build spends time.

Usage::

    cd /tmp/ms_2488/cells
    python -u <repo>/examples/m5_ms1996_inline_trial.py

Each phase prints with `+<delta>s` so you can spot the bottleneck.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ms-dir", type=Path, default=Path("/tmp/ms_2488/cells"))
    p.add_argument("--tstop", type=float, default=0.025)
    p.add_argument("--primitive-shape", default="polygonal_prism")
    p.add_argument("--cross-section-n", type=int, default=12)
    p.add_argument("--h-membrane-um", type=float, default=None)
    p.add_argument("--bridge-um", type=float, default=0.0)
    p.add_argument(
        "--simplify-pt3d", action="store_true",
        help="Use only first + last pt3d per section (one prism per "
             "section, no curvature detail). Drastically faster on "
             "real cells.",
    )
    args = p.parse_args()

    ms_dir = args.ms_dir.resolve()
    if not (ms_dir / "demofig1.hoc").is_file():
        print(f"error: {ms_dir}/demofig1.hoc not found", file=sys.stderr)
        return 2

    os.chdir(ms_dir)
    print(f"chdir → {ms_dir}", flush=True)

    from fem_neuron import h, config
    config.reset()
    config.mesh.primitive_shape = args.primitive_shape
    config.mesh.cross_section_n = args.cross_section_n
    if args.h_membrane_um is not None:
        config.mesh.h_membrane_um = args.h_membrane_um
    config.mesh.disconnected_ics_max_bridge_um = args.bridge_um
    config.mesh.simplify_pt3d_polyline = args.simplify_pt3d
    print(f"config: primitive_shape={args.primitive_shape}, n={args.cross_section_n}, "
          f"h_membrane_um={config.mesh.h_membrane_um}, bridge={args.bridge_um}, "
          f"simplify_pt3d={args.simplify_pt3d}",
          flush=True)

    wrapper = ms_dir / "_inline_wrapper.hoc"
    wrapper.write_text(f"""\
load_file("nrngui.hoc")
load_file("demofig1.hoc")
fig1b()
tstop = {args.tstop}
""")

    t0 = time.time()
    h.load_file(str(wrapper))
    print(f"[+{time.time()-t0:.1f}s] HOC parsed: {len(h._sections)} sections, "
          f"{len(h._iclamps)} iclamps", flush=True)
    print(f"tstop={h.tstop} ms, dt={h.dt} ms, v_init={h._v_init} mV", flush=True)

    t1 = time.time()
    try:
        h.run()
        print(f"[+{time.time()-t1:.1f}s] h.run() OK", flush=True)
        return 0
    except Exception as exc:
        print(f"[+{time.time()-t1:.1f}s] h.run() FAIL: "
              f"{type(exc).__name__}: {exc}", flush=True)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
