"""Why does the FEM's V_e differ from NEURON's line-source estimate?

Puts NEURON's own membrane currents into three volume conductors, then
compares with the FEM's V_e:

  line     line sources in open space (the usual line-source estimate)
  surface  the same currents spread over the FEM's membrane, open space
  3D cell  the same, with the cell interior an insulator (P1 solve on the
           FEM's own ECS mesh, walls at 0 V)
  FEM      the FEM run itself: its own currents

line -> surface is source shape, surface -> 3D cell is the cell body
blocking current (plus the mesh's error), 3D cell -> FEM is different
membrane currents.

Usage (needs trace_{neuron,fem}.TAG.npz and the run's mesh in the cache)::
    python comparisons/ve_decomposition.py ms_j7_diag --tag veacc
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGES = [("line", "NEURON currents, line sources", "#2a78d6", "-"),
          ("cell3d", "NEURON currents, 3D cell", "#1baf7a", (0, (4, 2))),
          ("fem", "FEM", "#eb6834", "-")]


def _scenario(name: str):
    spec = importlib.util.spec_from_file_location("_scen", HERE / name / "scenario.py")
    m = importlib.util.module_from_spec(spec)
    # Scenarios import fem_neuron, which latches the cwd's compiled mechanisms.
    own = HERE / name / "cells"
    os.chdir(own if own.is_dir() else HERE / "ms_j7" / "cells")
    spec.loader.exec_module(m)
    os.chdir(m.WORKING_DIR)
    return m


def neuron_currents(name: str, out: str) -> None:
    """Run the scenario in NEURON, recording every segment's current (nA)."""
    m = _scenario(name)
    from neuron import h
    vecs, segs = [], []

    class Proxy:
        def __getattr__(self, k):
            if k != "load_file":
                return getattr(h, k)

            def load_file(*a):
                r = h.load_file(*a)
                h.CVode().use_fast_imem(1)
                if any(s.n3d() == 0 for s in h.allsec()):
                    h.define_shape()
                for s in h.allsec():
                    p = np.array([[s.x3d(i), s.y3d(i), s.z3d(i)] for i in range(s.n3d())])
                    arc = np.array([s.arc3d(i) for i in range(s.n3d())]) / s.L
                    at = lambda x: np.array([np.interp(x, arc, p[:, k]) for k in range(3)])
                    for g in s:
                        w = 0.5 / s.nseg
                        vecs.append(h.Vector().record(g._ref_i_membrane_))
                        segs.append((s.name(), g.x, w, at(g.x - w), at(g.x + w)))
                return r
            return load_file

        def __setattr__(self, k, v):
            setattr(h, k, v)

    o = m.run(Proxy())
    np.savez(out, i=np.array([v.to_python() for v in vecs]), t=o["t_ms"],
             name=[s[0] for s in segs], x=[s[1] for s in segs], w=[s[2] for s in segs],
             a=[s[3] for s in segs], b=[s[4] for s in segs])


def mesh_spec(name: str, out: str) -> None:
    """The mesh cache key and sections the FEM run used."""
    m = _scenario(name)
    import fem_neuron._validation.cell_compare as cc
    import fem_neuron.mesh.branched as branched
    from fem_neuron import h
    from fem_neuron.config import config

    def capture(spec, *a, **k):
        secs = [(s.points_um[0], s.points_um[-1]) for s in spec.sections]
        with open(out, "wb") as f:
            pickle.dump((branched._mesh_cache_key(spec), secs), f)
        os._exit(0)

    branched.cylinder_branched_to_xdmf = capture
    cc.cylinder_branched_to_xdmf = capture
    with config.override(m.META["fem_config"]):
        m.run(h)


def _line_potential(a, b, p, rmin=0.1) -> float:
    """4*pi*sigma*V per unit current of a uniform line source a-b at p."""
    u = b - a
    length = np.linalg.norm(u)
    s0, s1 = (a - p) @ u / length, (b - p) @ u / length
    r = np.sqrt(max((a - p) @ (a - p) - s0 * s0, rmin**2))
    return (np.arcsinh(s1 / r) - np.arcsinh(s0 / r)) / length


def transfer_matrices(cur, key: str, secs, probes: np.ndarray):
    """V_e per unit segment current, times sigma (1/µm), for each conductor."""
    import meshio
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    from scipy.spatial import cKDTree

    from fem_neuron.mesh.branched import TAG_ECS, TAG_MEMBRANE_BASE
    cache = Path(os.environ.get("FEM_NEURON_MESH_CACHE",
                                Path.home() / ".cache/fem_neuron/meshes"))
    m = meshio.read(cache / f"{key}.msh")
    P = m.points

    def tagged(kind):
        bl = [(c.data, d) for c, d in zip(m.cells, m.cell_data["gmsh:physical"]) if c.type == kind]
        return np.vstack([x[0] for x in bl]), np.concatenate([x[1] for x in bl])

    T, tt = tagged("tetra")
    F, ft = tagged("triangle")
    T, mem, sec_of = T[tt == TAG_ECS], F[ft >= TAG_MEMBRANE_BASE], ft[ft >= TAG_MEMBRANE_BASE] - TAG_MEMBRANE_BASE
    mid = P[mem].mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(P[mem[:, 1]] - P[mem[:, 0]], P[mem[:, 2]] - P[mem[:, 0]]), axis=1)

    # Segment -> membrane facets: by section, then by position along its axis.
    names = cur["name"].tolist()
    order = list(dict.fromkeys(names))
    rows = {k: [j for j, q in enumerate(names) if q == k] for k in order}
    starts = {k: cur["a"][v[0]] for k, v in rows.items()}
    stops = {k: cur["b"][v[-1]] for k, v in rows.items()}
    kept = {}
    unmatched = []       # connector pieces the mesher adds (no NEURON section)
    for i, (a, b) in enumerate(secs):
        gap, k = min(((np.linalg.norm(a - starts[k]) + np.linalg.norm(b - stops[k]), k)
                      for k in order if k not in kept), default=(np.inf, None))
        if gap < 3.0:
            kept[k] = i
        else:
            unmatched.append(i)
    merged = [k for k in order if k not in kept]
    print(f"{len(kept)} sections matched to the mesh; {len(merged)} merged into "
          f"neighbours {merged[:6]}; {len(unmatched)} mesh pieces without a section")
    bare = [k for k, i in kept.items() if not (sec_of == i).any()]
    if bare:
        print("sections with no membrane in the mesh:",
              ", ".join(f"{k} (L {np.linalg.norm(secs[kept[k]][1] - secs[kept[k]][0]):.1f} µm)" for k in bare))
        kept = {k: i for k, i in kept.items() if k not in bare}
    facets = []
    for j, k in enumerate(names):
        centre = 0.5 * (cur["a"][j] + cur["b"][j])
        if k in kept:
            f = np.where(sec_of == kept[k])[0]
            a, b = secs[kept[k]]
            u = np.clip((mid[f] - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            off = np.abs(u - cur["x"][j]) - cur["w"][j]
            f = f[off <= max(off.min(), 0) + 1e-9]
        else:   # merged into or buried in a neighbour: use the nearest membrane
            d = np.linalg.norm(mid - centre, axis=1)
            f = np.where(d <= d.min() + 1.0)[0]
        facets.append(f)

    n = len(P)
    D = P[T][:, 1:] - P[T][:, :1]
    inv = np.linalg.inv(D)
    g = np.concatenate([-inv.sum(2, keepdims=True), inv], axis=2)
    K = np.einsum("nki,nkj->nij", g, g) * (np.abs(np.linalg.det(D)) / 6)[:, None, None]
    A = coo_matrix((K.ravel(), (np.repeat(T, 4, axis=1).ravel(), np.tile(T, (1, 4)).ravel())),
                   shape=(n, n)).tocsr()
    lo, hi = P.min(axis=0), P.max(axis=0)
    free = np.zeros(n, bool)
    free[T] = True
    free &= ~((np.abs(P - lo) < 1e-3) | (np.abs(P - hi) < 1e-3)).any(axis=1)
    free = np.where(free)[0]
    A = A[free][:, free]
    precond = diags(1 / A.diagonal())
    tree = cKDTree(P[T].mean(axis=1))

    shape = (len(probes), len(names))
    line, surface, cell3d = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for q, p in enumerate(probes):
        line[q] = [_line_potential(a, b, p) for a, b in zip(cur["a"], cur["b"])]
        inv_r = 1 / np.linalg.norm(mid - p, axis=1)
        # Reciprocity: one solve per probe gives V_e from every facet.
        for e in tree.query(p, k=6000)[1]:
            w = g[e].T @ (p - P[T[e, 0]])
            w[0] += 1
            if (w > -1e-9).all():
                break
        else:
            raise RuntimeError(f"probe {p} is not in the ECS")
        rhs = np.zeros(n)
        rhs[T[e]] = w
        sol, info = cg(A, rhs[free], rtol=1e-7, maxiter=20000, M=precond)
        if info:
            raise RuntimeError(f"CG did not converge at probe {p}")
        v = np.zeros(n)
        v[free] = sol
        v = v[mem].mean(axis=1)
        for j, f in enumerate(facets):
            weight = area[f] / area[f].sum()
            surface[q, j], cell3d[q, j] = weight @ inv_r[f], weight @ v[f]
    return line / (4 * np.pi), surface / (4 * np.pi), cell3d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("scenario")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--plot-radii", type=float, nargs=3, default=(20, 40, 100))
    ap.add_argument("--stage", choices=("currents", "mesh"), help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.stage:
        return {"currents": neuron_currents, "mesh": mesh_spec}[args.stage](args.scenario, args.out)

    d = HERE / args.scenario
    with tempfile.TemporaryDirectory() as tmp:
        outs = {s: f"{tmp}/{s}" + (".npz" if s == "currents" else "") for s in ("currents", "mesh")}
        # One at a time: both write the scenario's temporary HOC wrapper.
        for stage, out in outs.items():
            subprocess.run([sys.executable, __file__, args.scenario, "--tag", args.tag,
                            "--stage", stage, "--out", out], stdout=subprocess.DEVNULL, check=True)
        cur = dict(np.load(outs["currents"]))
        with open(outs["mesh"], "rb") as f:
            key, secs = pickle.load(f)

    nrn, fem = (np.load(d / f"trace_{b}.{args.tag}.npz") for b in ("neuron", "fem"))
    t, probes = fem["t_ms"], fem["probes_um"]
    ve = {k: z["v_e_uV"] if z["v_e_uV"].shape[0] == len(probes) else z["v_e_uV"].T
          for k, z in (("recorded", nrn), ("fem", fem))}
    from fem_neuron._validation.line_source import cgx_sigma_e_S_per_m
    unit = 1e3 / cgx_sigma_e_S_per_m()      # nA/µm/(S/m) -> µV
    line, surface, cell3d = transfer_matrices(cur, key, secs, probes)
    ve.update(line=line @ cur["i"] * unit, surface=surface @ cur["i"] * unit,
              cell3d=cell3d @ cur["i"] * unit)
    r = np.linalg.norm(probes, axis=1)
    w = t > 1.1
    err = np.abs(ve["line"] - ve["recorded"])[:, w].max()
    print(f"line sources vs the recorded estimate: max difference {err:.3f} µV")
    print("r (µm)".ljust(34), *(f"{x:6.0f}" for x in r))
    for k in ("line", "surface", "cell3d", "fem"):
        print(f"{k:8s} peak-to-peak (µV)".ljust(34), *(f"{x:6.2f}" for x in np.ptp(ve[k][:, w], axis=1)))
        print(f"{k:8s} minimum (µV)".ljust(34), *(f"{x:6.2f}" for x in ve[k][:, w].min(axis=1)))
    for a, b in (("line", "surface"), ("surface", "cell3d"), ("cell3d", "fem"), ("line", "fem")):
        print(f"rms {a} -> {b} (µV)".ljust(34),
              *(f"{x:6.2f}" for x in np.sqrt(((ve[a] - ve[b])[:, w] ** 2).mean(axis=1))))
    np.savez(d / f"ve_decomposition.{args.tag}.npz", t_ms=t, r_um=r, **ve)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surf = "#1a1a19", "#6b6a66", "#e4e3de", "#fcfcfb"
    peak = t[int(fem["v_mV"].argmax())]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=surf)
    for ax, want in zip(axes, args.plot_radii):
        q = int(np.abs(r - want).argmin())
        for k, label, color, ls in STAGES:
            ax.plot(t, ve[k][q], color=color, ls=ls, lw=2, label=label)
        ax.set_title(f"{r[q]:.0f} µm from the origin", loc="left", fontweight="bold", color=ink)
        ax.set(xlim=(peak - 1, peak + 2), xlabel="t (ms)")
        ax.set_facecolor(surf)
        ax.grid(color=grid, lw=1)
        ax.tick_params(colors=muted)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("V_e (µV)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = d / "ve_decomposition.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
