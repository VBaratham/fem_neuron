"""Graded gmsh mesh: a branched cell ICS (multiple connected cylinders)
embedded in an outer box, with cell size graded by distance from the
membrane surface.

For M4 stage 3a we assume all sections share a single diameter — branches
form a Y or T junction with cylinders of equal radius. Variable-diameter
support (M4 stage 3b) and arbitrary SWC trees (M4 stage 3c) follow.

Geometry-build strategy:
  1. For each section, build a chain of `gmsh.addCylinder(p_i, p_{i+1}, r)`
     calls along the section's pt3d polyline.
  2. Boolean-fuse all the section cylinders into a single solid (the cell
     ICS). gmsh OCC's `fuse` removes internal cap interfaces, leaving a
     clean Y- or branched-tube solid.
  3. Add the outer box.
  4. Boolean-fragment box ∪ ICS to get separate ICS and ECS volumes that
     share the membrane interface.
  5. Tag with cgx convention (1=ICS, 2=ECS, 3=outer, 4=membrane).
  6. Distance+threshold size field over the membrane surface.

Output: cgx-compatible XDMF (mesh + cell tags + facet tags).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile

import numpy as np
from mpi4py import MPI

import dolfinx
import gmsh

from fem_neuron.mesh.cylinder import (
    TAG_ICS, TAG_ECS, TAG_OUTER, TAG_MEMBRANE,
)
from fem_neuron.mesh._primitives import add_segment_primitive


@dataclass(frozen=True)
class SectionPath:
    """A single section's geometry: a polyline of (x, y, z) points (in µm)
    plus per-point diameters (µm).

    NEURON's `pt3dadd(x, y, z, diam)` supports a different diameter at each
    point along a section (tapered sections — M&S's hillock/iseg, dendrite
    tips narrowing toward leaves, etc.). When `diameters_um` has more than
    one unique value, the mesher emits `addCone` primitives between
    adjacent pt3d points instead of `addCylinder`. Uniform diameter
    sections still go through the cylinder path.

    The legacy `diameter_um` (singleton) keyword is accepted for
    back-compat: it's converted to a uniform per-point array.
    """
    points_um: np.ndarray            # shape (n, 3) — pt3d coordinates in µm
    diameter_um: float | None = None
    diameters_um: np.ndarray | None = None  # shape (n,) — per-point diameters

    def __post_init__(self):
        if self.points_um.shape[0] < 2:
            raise ValueError("SectionPath needs at least 2 points (start, end).")
        # Resolve the diameter representation: prefer per-point if given,
        # else broadcast singleton.
        if self.diameters_um is not None:
            d = np.asarray(self.diameters_um, dtype=np.float64)
            if d.shape != (self.points_um.shape[0],):
                raise ValueError(
                    f"diameters_um shape {d.shape} doesn't match "
                    f"points_um (need length {self.points_um.shape[0]})"
                )
            if (d <= 0).any():
                raise ValueError("All per-point diameters must be positive.")
            object.__setattr__(self, "diameters_um", d)
        elif self.diameter_um is not None:
            if self.diameter_um <= 0:
                raise ValueError("SectionPath diameter must be positive.")
            d = np.full(self.points_um.shape[0], float(self.diameter_um))
            object.__setattr__(self, "diameters_um", d)
        else:
            raise ValueError(
                "SectionPath needs either `diameter_um` or `diameters_um`."
            )

    @property
    def is_tapered(self) -> bool:
        """True if any consecutive pair of pt3d points have different diameters."""
        d = self.diameters_um
        return bool(np.any(np.abs(np.diff(d)) > 1e-9))

    @property
    def max_diameter_um(self) -> float:
        """Largest diameter across all pt3d points (used for ECS box padding)."""
        return float(np.max(self.diameters_um))


@dataclass(frozen=True)
class BranchedMeshSpec:
    """Spec for a branched cell ICS in a graded outer box."""

    sections: list                     # list[SectionPath]
    ecs_pad_um: float                  # box pad beyond cell bounding box
    h_membrane_um: float = 1.0
    h_outer_um: float = 80.0
    grade_distance_um: float | None = None
    # Tet-quality post-processing: gmsh's Netgen optimizer typically
    # repositions interior vertices to improve worst-element quality.
    # Off by default for backwards-compat; on noticeably improves the
    # FEM-vs-NEURON match in our M4 diagnostic.
    optimize_netgen: bool = False
    # Per-section facet tags. When False (default): every membrane facet
    # gets `TAG_MEMBRANE` (= 4), matching the cylinder mesher's
    # convention — fine for uniform-mechanism cells. When True: each
    # input section gets its own membrane tag `TAG_MEMBRANE_BASE + i`
    # (i = 0, 1, …) — needed for per-section mechanism heterogeneity
    # (M&S-style HOC where soma has hh+pas, dendrites have pas only).
    # Membrane surfaces go to the section whose own surface they lie on.
    per_section_tags: bool = False
    # Per-section mesh refinement: indices of sections (into ``sections``)
    # that should get a finer h_membrane override. Used for thin axon
    # sections (M&S iseg/hill, diam < 2 µm) that need sub-diameter mesh
    # resolution to reproduce the cable equation's effective axial
    # resistance. Implemented as a SECOND distance+threshold size field
    # constrained to the listed sections' membrane surfaces, combined
    # with the global field via Min.
    refined_section_indices: tuple[int, ...] = ()
    refined_h_membrane_um: float = 0.3
    refined_grade_distance_um: float = 5.0

    @property
    def cell_bbox_um(self) -> tuple[np.ndarray, np.ndarray]:
        """Min/max (x,y,z) of all section pt3d points combined, in µm.

        Used to size the outer box. The actual cylinders extend a bit
        beyond their endpoint points (radius worth in any direction at
        the caps), so we pad by max diameter when sizing the box.
        """
        all_pts = np.vstack([s.points_um for s in self.sections])
        return all_pts.min(axis=0), all_pts.max(axis=0)

    @property
    def membrane_tags(self) -> list[int]:
        """The list of facet tags that constitute the cell membrane.

        With `per_section_tags=False`: one bulk tag (`TAG_MEMBRANE`).
        With `per_section_tags=True`: one tag per input section,
        starting at `TAG_MEMBRANE_BASE` (= 100). Caller and mesher
        share this convention so no return-value plumbing is needed.
        """
        if self.per_section_tags:
            return [TAG_MEMBRANE_BASE + i for i in range(len(self.sections))]
        return [TAG_MEMBRANE]


# Per-section membrane tag base. Must avoid colliding with the existing
# TAG_ICS / TAG_ECS / TAG_OUTER / TAG_MEMBRANE constants and any
# TAG_INTERIOR helpers.
TAG_MEMBRANE_BASE = 100


def _mesh_cache_dir() -> Path:
    """Cache dir for built meshes. Override via FEM_NEURON_MESH_CACHE env var."""
    import os
    explicit = os.environ.get("FEM_NEURON_MESH_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    return Path.home() / ".cache" / "fem_neuron" / "meshes"


def _repair_disconnected_joints(
    gmsh, spec, solids: list[int], primitive_shape: str, n_sides: int,
) -> list[int]:
    """Reconnect ICS components left by a joint-overlap-free global fuse.

    Flat-capped primitives meeting at an angle can touch only along a
    line, so OCC keeps them apart. For every section outside the largest
    component, add a short prism of its start diameter reaching back
    along its axis into whatever it joins, and fuse those few pieces in.
    Works on copies; if a repair fuse fails or doesn't reduce the count,
    the unrepaired solids are returned.
    """
    occ = gmsh.model.occ
    main = max(solids, key=lambda t: occ.getMass(3, t))
    # OCC's fuse history doesn't list most consumed inputs, so find the
    # detached sections geometrically: first-segment midpoints inside a
    # minor component's bounding box.
    boxes = [np.array(occ.getBoundingBox(3, t)) for t in solids if t != main]
    detached = []
    for k, sec in enumerate(spec.sections):
        if k == 0 or len(sec.points_um) < 2:
            continue
        mid = 0.5 * (sec.points_um[0] + sec.points_um[1])
        if any(np.all(mid >= b[:3] - 1e-6) and np.all(mid <= b[3:] + 1e-6) for b in boxes):
            detached.append(k)
    if not detached:
        return solids
    for frac in (0.5, 0.25):
        copies = [t for _, t in occ.copy([(3, t) for t in solids])]
        pieces = []
        for k in detached:
            pts, d = spec.sections[k].points_um, spec.sections[k].diameters_um
            axis = pts[1] - pts[0]
            L = float(np.linalg.norm(axis))
            if L <= 0:
                continue
            u = axis / L
            ext = min(frac * float(d[0]), frac * L)
            tag = add_segment_primitive(
                gmsh, pts[0] - u * ext, pts[0] + u * ext,
                float(d[0]), float(d[0]),
                primitive_shape=primitive_shape, n_sides=n_sides,
            )
            if tag is not None:
                pieces.append(tag)
        try:
            out, _ = occ.fuse([(3, t) for t in copies], [(3, t) for t in pieces])
            repaired = [t for dim, t in out if dim == 3]
        except Exception:
            repaired = []
        if repaired and len(repaired) < len(solids):
            occ.remove([(3, t) for t in solids], recursive=True)
            print(f"[branched mesh] joint repair (overlap {frac:g}·d on "
                  f"{len(detached)} sections): {len(solids)} → "
                  f"{len(repaired)} ICS components", flush=True)
            return repaired
        leftovers = [(3, t) for t in repaired] or (
            [(3, t) for t in copies + pieces])
        try:
            occ.remove(leftovers, recursive=True)
        except Exception:
            pass
    print(f"[branched mesh] joint repair failed; keeping {len(solids)} "
          f"ICS components", flush=True)
    return solids


def _tet_quality(x: np.ndarray) -> np.ndarray:
    """Mean-ratio quality of tets ``x`` (n, 4, 3): 1 for a regular tet,
    0 for a flat one."""
    e = np.stack([x[:, j] - x[:, i] for i, j in
                  ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], axis=1)
    vol = np.abs(np.einsum("ij,ij->i", e[:, 0], np.cross(e[:, 1], e[:, 2]))) / 6.0
    return 12.0 * (3.0 * vol) ** (2.0 / 3.0) / np.einsum("ijk,ijk->i", e, e)


def _signed_vol(a, b, c, d) -> float:
    return float(np.dot(b - a, np.cross(c - a, d - a))) / 6.0


def _remove_slivers(gmsh, q_min: float = 1e-3, max_passes: int = 5) -> tuple[int, int]:
    """Lift near-flat tets in the current gmsh model by nudging one node.

    HXT can leave zero-volume tets whose four nodes all sit on the
    boundary: on a flat side face of a polygonal prism, or across a
    section thinner than h_membrane (no interior nodes). No smoother or
    local flip fixes these — every retriangulation of co-planar nodes is
    flat too — and they make the KNP-EMI system singular (j7 went NaN at
    rest with SICN 1e-14).

    For each tet below ``q_min`` (mean-ratio quality), try moving each of
    its nodes off the tet's best-fit plane by 1e-3…3e-2 of its longest
    edge; keep the move that most raises the worst quality among that
    node's tets, provided all of them stay positively oriented. Moves are
    nanometres on micron-scale tets, so the surface shifts negligibly;
    connectivity and tags are untouched. Returns (bad tets before, after).
    """
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = np.zeros((int(ntags.max()) + 1, 3))
    xyz[ntags.astype(np.int64)] = coords.reshape(-1, 3)
    tets = []
    for _, ent in gmsh.model.getEntities(3):
        types, _, nodes = gmsh.model.mesh.getElements(3, ent)
        for t, nd in zip(types, nodes):
            if t != 4:   # linear tets only
                return 0, 0
            tets.append(nd.astype(np.int64).reshape(-1, 4))
    if not tets:
        return 0, 0
    tets = np.concatenate(tets)
    q = _tet_quality(xyz[tets])
    bad = np.where(q < q_min)[0]
    n_before = len(bad)
    if n_before == 0:
        return 0, 0
    x = xyz[tets]
    vol = np.einsum("ij,ij->i", x[:, 1] - x[:, 0],
                    np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))
    sign = 1.0 if np.median(vol) > 0 else -1.0   # gmsh's orientation
    order = np.argsort(tets.ravel(), kind="stable")
    sorted_nodes = tets.ravel()[order]

    def tets_of(n):
        lo, hi = np.searchsorted(sorted_nodes, [n, n + 1])
        return order[lo:hi] // 4

    def score(ts):
        xx = xyz[tets[ts]]
        v = np.einsum("ij,ij->i", xx[:, 1] - xx[:, 0],
                      np.cross(xx[:, 2] - xx[:, 0], xx[:, 3] - xx[:, 0]))
        if np.any(sign * v <= 0):
            return -1.0
        return float(_tet_quality(xx).min())

    moved = set()
    for _ in range(max_passes):
        bad = [b for b in bad if q[b] < q_min]
        if not bad:
            break
        for b in sorted(bad, key=lambda k: q[k]):
            if q[b] >= q_min:
                continue
            pts = xyz[tets[b]]
            normal = np.linalg.svd(pts - pts.mean(axis=0))[2][-1]
            L = max(np.linalg.norm(pts[i] - pts[j]) for i in range(4) for j in range(i))
            best = (score(np.array([b])), None, None)
            for n in tets[b]:
                ts = tets_of(n)
                base, x0 = score(ts), xyz[n].copy()
                best_n = (base, None)
                for f in (1e-3, 3e-3, 1e-2, 3e-2):
                    for sgn in (1.0, -1.0):
                        xyz[n] = x0 + sgn * f * L * normal
                        sc = score(ts)
                        if sc > best_n[0]:
                            best_n = (sc, xyz[n].copy())
                xyz[n] = x0
                if best_n[1] is not None and best_n[0] > best[0]:
                    best = (best_n[0], n, best_n[1])
            if best[1] is not None:
                n = best[1]
                xyz[n] = best[2]
                ts = tets_of(n)
                q[ts] = _tet_quality(xyz[tets[ts]])
                moved.add(int(n))
    n_after = int((q < q_min).sum())
    for n in moved:
        gmsh.model.mesh.setNode(n, xyz[n].tolist(), [])
    return n_before, n_after


def _n_sides() -> int:
    """Polygon side count of the configured primitive (large = round)."""
    from fem_neuron.config import config as _fc
    if _fc.mesh.primitive_shape == "cylinder_cone":
        return 10**6
    return int(_fc.mesh.cross_section_n)


def _count_ics_loops(tets: np.ndarray) -> int:
    """Closed loops in a tetrahedral volume (genus of its surface).

    A branching cell has none; a loop means two processes that only pass
    near each other were fused, which short-circuits them.
    """
    faces = np.sort(np.concatenate(
        [np.delete(tets, k, axis=1) for k in range(4)]), axis=1)
    faces, counts = np.unique(faces, axis=0, return_counts=True)
    surf = faces[counts == 1]
    edges = np.unique(np.concatenate([surf[:, [0, 1]], surf[:, [1, 2]], surf[:, [0, 2]]]), axis=0)
    verts, idx = np.unique(edges, return_inverse=True)
    idx = idx.reshape(-1, 2)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(verts)
    n_surfaces, _ = connected_components(
        coo_matrix((np.ones(len(idx)), (idx[:, 0], idx[:, 1])), shape=(n, n)), directed=False)
    return int(round(n_surfaces - (n - len(edges) + len(surf)) / 2))


def _postprocess_msh(
    spec: BranchedMeshSpec, msh_path: Path, cache_msh: Path | None,
) -> None:
    """Lift slivers and assign per-section membrane tags on a written .msh
    (fresh or from the cache), saving changes back to both, so meshes
    cached before either fix get repaired once."""
    import shutil
    if not gmsh.isInitialized():
        gmsh.initialize()
    gmsh.clear()
    verbosity = gmsh.option.getNumber("General.Verbosity")
    gmsh.option.setNumber("General.Verbosity", 1)
    try:
        gmsh.open(str(msh_path))
        n_before, n_after = _remove_slivers(gmsh)
        if n_before:
            print(f"[branched mesh] near-flat tets (mean ratio < 1e-3): "
                  f"{n_before} → {n_after}", flush=True)
        n_retagged = 0
        if spec.per_section_tags:
            n_retagged = _retag_membrane(gmsh, spec.sections, _n_sides())
            if n_retagged:
                print(f"[branched mesh] {n_retagged} membrane surfaces moved "
                      f"to the section they lie on", flush=True)
        tets = [gmsh.model.mesh.getElementsByType(4, int(vol))[1]
                for vol in gmsh.model.getEntitiesForPhysicalGroup(3, TAG_ICS)]
        n_loops = _count_ics_loops(np.concatenate(tets).reshape(-1, 4).astype(np.int64))
        if n_loops:
            print(f"[branched mesh] WARNING: {n_loops} false contact(s): sections "
                  f"that only pass close to each other were fused, which "
                  f"short-circuits them. Move one apart.", flush=True)
        if n_after < n_before or n_retagged:
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.write(str(msh_path))
            if cache_msh is not None and cache_msh.is_file():
                shutil.copyfile(msh_path, cache_msh)
    finally:
        gmsh.clear()
        gmsh.option.setNumber("General.Verbosity", verbosity)


def _mesh_cache_key(spec: BranchedMeshSpec) -> str:
    """Compute a deterministic cache key from the mesh-defining inputs.

    Hashes:
      - per-section pt3d points + diameters (the geometry)
      - mesh sizing (ecs_pad, h_membrane, h_outer, grade_distance)
      - per_section_tags flag
      - config.mesh.primitive_shape + cross_section_n (mesher dispatch)
      - optimize_netgen flag

    Same inputs → same key → cache reuse. Anything that changes the
    resulting .msh should change the key.
    """
    import hashlib
    from fem_neuron.config import config as _fc
    h = hashlib.sha256()
    h.update(b"far-field-v2")  # h_outer holds past grade_distance
    if _fc.mesh.joint_overlap == "repair":
        h.update(b"joint-repair-v1")
    elif _fc.mesh.joint_overlap == "angled":
        h.update(b"joint-overlap-v2")
    elif _fc.mesh.joint_overlap == "all":
        h.update(b"joint-overlap-all")
    if _fc.mesh.optimize_threshold != 0.3:
        h.update(f"opt-threshold-{_fc.mesh.optimize_threshold}".encode())
    for sec in spec.sections:
        h.update(sec.points_um.tobytes())
        h.update(sec.diameters_um.tobytes())
    h.update(repr((
        float(spec.ecs_pad_um),
        float(spec.h_membrane_um),
        float(spec.h_outer_um),
        spec.grade_distance_um and float(spec.grade_distance_um),
        bool(spec.per_section_tags),
        bool(spec.optimize_netgen),
        _fc.mesh.primitive_shape,
        int(_fc.mesh.cross_section_n),
        tuple(int(i) for i in spec.refined_section_indices),
        float(spec.refined_h_membrane_um),
        float(spec.refined_grade_distance_um),
    )).encode())
    return h.hexdigest()[:16]


def cylinder_branched_to_xdmf(spec: BranchedMeshSpec, out_stem: Path) -> Path:
    """Build (or load from cache) a graded gmsh mesh of a branched cell.

    Returns the cell-tags XDMF path (same file holds facet tags too).

    Caching: if a mesh with matching content-hash already exists under
    ``~/.cache/fem_neuron/meshes/`` (or ``$FEM_NEURON_MESH_CACHE``),
    we copy it to out_stem instead of running gmsh. Same inputs always
    produce the same .msh file, so this is safe by construction.
    Disable via env: ``FEM_NEURON_MESH_CACHE_DISABLE=1``.
    """
    import os, shutil
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mesh_path = out_stem.with_suffix(".xdmf")
    facets_path = out_stem.parent / f"{out_stem.name}_facets.xdmf"
    msh_path = out_stem.parent / f"{out_stem.name}.msh"

    # Outer box: bound the cell + pad
    cell_min, cell_max = spec.cell_bbox_um
    max_diam = max(s.max_diameter_um for s in spec.sections)
    pad = spec.ecs_pad_um
    box_min = cell_min - pad - max_diam / 2
    box_max = cell_max + pad + max_diam / 2
    grade_d = spec.grade_distance_um if spec.grade_distance_um is not None else pad

    # Cache lookup. Rank 0 checks; others wait at the barrier below.
    cache_disabled = bool(os.environ.get("FEM_NEURON_MESH_CACHE_DISABLE"))
    cache_key = _mesh_cache_key(spec) if not cache_disabled else None
    cache_msh = _mesh_cache_dir() / f"{cache_key}.msh" if cache_key else None

    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        if cache_msh is not None and cache_msh.is_file():
            print(
                f"[branched mesh cache HIT] {cache_msh} → {msh_path}",
                flush=True,
            )
            shutil.copyfile(cache_msh, msh_path)
        else:
            _build_branched_mesh_rank0(spec, box_min, box_max, grade_d, msh_path)
            if cache_msh is not None:
                cache_msh.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(msh_path, cache_msh)
                print(
                    f"[branched mesh cache STORE] {msh_path} → {cache_msh}",
                    flush=True,
                )
        _postprocess_msh(spec, msh_path, cache_msh)
    comm.Barrier()
    mesh, ct, ft = dolfinx.io.gmshio.read_from_msh(
        str(msh_path), MPI.COMM_WORLD, gdim=3,
    )
    ct.name = "ct"
    ft.name = "ft"
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, mesh_path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(ct, mesh.geometry)
        f.write_meshtags(ft, mesh.geometry)
    with dolfinx.io.XDMFFile(MPI.COMM_WORLD, facets_path, "w") as f:
        f.write_mesh(mesh)
        f.write_meshtags(ft, mesh.geometry)
    if comm.rank == 0:
        try:
            msh_path.unlink()
        except FileNotFoundError:
            pass

    n_local = mesh.topology.index_map(mesh.topology.dim).size_local
    n_global = mesh.topology.index_map(mesh.topology.dim).size_global
    if comm.rank == 0:
        print(
            f"[branched mesh] {len(spec.sections)} sections, "
            f"pad={pad}µm; h={spec.h_membrane_um}→{spec.h_outer_um}µm "
            f"over {grade_d}µm; cells={n_global} (local on rank 0: {n_local})"
        )
    return mesh_path


def _build_branched_mesh_rank0(spec, box_min, box_max, grade_d, msh_path):
    """Build the gmsh model + write the .msh file. Rank 0 only.

    Factored out so the rank-0 guard at the call site stays a thin
    `if rank == 0:` wrapper rather than a deeply-indented block.
    """
    pad = spec.ecs_pad_um
    # gmsh state can get into a wedged state across multiple calls in
    # the same process. Use isInitialized + clear.
    try:
        already = bool(gmsh.isInitialized())
    except Exception:
        already = False
    if not already:
        gmsh.initialize()
    gmsh.clear()
    # On big morphologies, gmsh's own progress logs are useful — bump
    # the Terminal verbosity so we see "Meshing 3D..." live.
    gmsh.option.setNumber("General.Terminal", 1)
    import time as _time
    _t_phase = _time.time()
    def _phase(msg):
        nonlocal _t_phase
        now = _time.time()
        print(f"[branched mesh phase] +{now - _t_phase:.1f}s  {msg}", flush=True)
        _t_phase = now
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    # Real-cell reconstructions (M&S j7 et al.) produce many cone
    # primitives at branch points whose tips are arbitrarily close
    # together. The default RandomFactor (1e-9) trips
    # "Identical points in triangulation". Bumping it lets the
    # 3D mesher perturb coincident vertices enough to triangulate.
    gmsh.option.setNumber("Mesh.RandomFactor", 1e-5)
    # OCC repair options for thin / sliver / nearly-coincident
    # geometry from real cell morphologies. Sew faces that should
    # share boundaries; fix degenerate edges (zero-length / tiny
    # arcs); fix small geometric issues OCC's import would otherwise
    # propagate to the mesh.
    gmsh.option.setNumber("Geometry.OCCSewFaces", 1)
    gmsh.option.setNumber("Geometry.OCCFixDegenerated", 1)
    gmsh.option.setNumber("Geometry.OCCFixSmallEdges", 1)
    gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1)
    # The HXT 3D mesher is faster + more robust on complex geometry
    # than the default Delaunay. Pairs well with our graded sizing.
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    from fem_neuron.config import config as _fc
    gmsh.option.setNumber("Mesh.OptimizeThreshold", _fc.mesh.optimize_threshold)
    try:
        gmsh.model.add("branched_cell")
        _phase(f"start: {len(spec.sections)} sections")

        # Build per-segment primitives. Shape dispatched via config:
        # - cylinder_cone (default): gmsh OCC addCylinder/addCone
        # - polygonal_prism / swept_polygonal_prism: N-gon prisms via
        #   extrude (uniform) or addThruSections (tapered). Sidesteps
        #   the periodic-surface failure on dense reconstructions
        #   (M&S j7 et al.)
        #
        # Two-stage fuse for performance: real cells produce hundreds-
        # to-thousands of segment primitives. A single global fuse is
        # OCC O(N^2-ish) and dominates wall clock on M&S-class
        # reconstructions. We instead fuse intra-section first (avg
        # ~10-20 segments per section) then fuse the per-section
        # solids globally (~few dozen to hundreds). Total work drops
        # roughly by the average-segments-per-section factor.
        from fem_neuron.config import config as _fem_config
        primitive_shape = _fem_config.mesh.primitive_shape
        n_sides = _fem_config.mesh.cross_section_n
        _phase(f"primitive_shape={primitive_shape!r}, n_sides={n_sides}")
        per_section_segment_tags: list[list[int]] = []
        # Unit directions of segments ending at each (rounded) point, to
        # find what a segment's start joins onto.
        ends_at: dict[tuple, list[np.ndarray]] = {}
        for sec_path in spec.sections:
            q = sec_path.points_um
            for i in range(q.shape[0] - 1):
                d = q[i + 1] - q[i]
                n = float(np.linalg.norm(d))
                if n > 0:
                    ends_at.setdefault(tuple(np.round(q[i + 1], 3)), []).append(d / n)
        cos_bend = float(np.cos(np.radians(10.0)))
        for k, sec_path in enumerate(spec.sections):
            pts = sec_path.points_um
            diams = sec_path.diameters_um
            sec_tags: list[int] = []
            for i in range(pts.shape[0] - 1):
                p0 = pts[i]
                # Flat-capped primitives meeting at an angle touch only
                # along a line, which OCC's fuse leaves as separate
                # solids. Pull each segment's start back into whatever
                # precedes it so the joint overlaps in volume. In 'angled'
                # mode, joints within 10° of straight are left alone: they
                # already share their end cap, and overlapping them makes
                # near-coplanar lateral faces that OCC fused into
                # self-intersecting solids (NaN on M&S j7).
                axis = pts[i + 1] - p0
                L = float(np.linalg.norm(axis))
                overlap = _fem_config.mesh.joint_overlap
                if overlap in ("angled", "all") and (i > 0 or k > 0) and L > 0:
                    u = axis / L
                    preds = ends_at.get(tuple(np.round(p0, 3)), [])
                    if (overlap == "all" or not preds
                            or min(float(u @ d) for d in preds) < cos_bend):
                        p0 = p0 - u * min(0.5 * float(diams[i]), 0.5 * L)
                tag = add_segment_primitive(
                    gmsh,
                    p0, pts[i + 1],
                    float(diams[i]), float(diams[i + 1]),
                    primitive_shape=primitive_shape,
                    n_sides=n_sides,
                )
                if tag is not None:  # None = zero-length segment, skip
                    sec_tags.append(tag)
            per_section_segment_tags.append(sec_tags)
        n_segments = sum(len(t) for t in per_section_segment_tags)
        _phase(f"built {n_segments} segment primitives")

        # Intra-section pre-fuse — turn each section's segment list into
        # a single solid. For sections with one segment, no fuse is needed.
        per_section_solid_tags: list[int] = []
        for sec_tags in per_section_segment_tags:
            if not sec_tags:
                continue
            if len(sec_tags) == 1:
                per_section_solid_tags.append(sec_tags[0])
                continue
            fused, _map = gmsh.model.occ.fuse(
                [(3, sec_tags[0])],
                [(3, t) for t in sec_tags[1:]],
            )
            sec_solids = [t for dim, t in fused if dim == 3]
            if not sec_solids:
                raise RuntimeError(
                    f"intra-section gmsh.fuse produced no 3D output: {fused}"
                )
            # If the section's segments form a non-overlapping chain (e.g.
            # because pt3d points moved slightly), `fuse` may return
            # multiple solids. Carry them all forward into the global
            # fuse; the multi-component-ICS path downstream will absorb
            # any residual disconnections.
            per_section_solid_tags.extend(sec_solids)
        _phase(f"intra-section pre-fuse: {len(per_section_solid_tags)} solids")

        if not per_section_solid_tags:
            raise ValueError(
                "No primitives generated — every section had zero length?"
            )

        # Global fuse of per-section solids into the cell ICS. Real
        # reconstructions can produce multiple disconnected components
        # here (sections that don't physically overlap their parents);
        # we keep all of them as ICS sub-volumes (multi-component
        # support, see commit b403cfc).
        if len(per_section_solid_tags) == 1:
            ics_tags_pre_frag = [per_section_solid_tags[0]]
        else:
            fused, _map = gmsh.model.occ.fuse(
                [(3, per_section_solid_tags[0])],
                [(3, t) for t in per_section_solid_tags[1:]],
            )
            ics_tags_pre_frag = [t for dim, t in fused if dim == 3]
            if not ics_tags_pre_frag:
                raise RuntimeError(f"gmsh.fuse produced no 3D output: {fused}")
            if (_fem_config.mesh.joint_overlap == "repair"
                    and len(ics_tags_pre_frag) > 1):
                _phase(f"global fuse: {len(ics_tags_pre_frag)} ICS components; repairing")
                ics_tags_pre_frag = _repair_disconnected_joints(
                    gmsh, spec, ics_tags_pre_frag, primitive_shape, n_sides,
                )
        _phase(f"global fuse: {len(ics_tags_pre_frag)} ICS components")

        # Outer box
        Bx_lo, By_lo, Bz_lo = box_min
        Bx_hi, By_hi, Bz_hi = box_max
        box_tag = gmsh.model.occ.addBox(
            float(Bx_lo), float(By_lo), float(Bz_lo),
            float(Bx_hi - Bx_lo), float(By_hi - By_lo), float(Bz_hi - Bz_lo),
        )

        # Fragment box vs ICS volumes — produces ICS sub-solids + the
        # ECS outside.
        frags, _ = gmsh.model.occ.fragment(
            [(3, box_tag)],
            [(3, t) for t in ics_tags_pre_frag],
        )
        gmsh.model.occ.synchronize()
        _phase(f"box fragment: {sum(1 for d, _ in frags if d == 3)} 3D pieces")

        # All 3D outputs after fragment are either ICS components or the
        # single ECS. The ECS is the LARGEST by mass (it surrounds the
        # whole cell); everything else is part of ICS.
        masses: dict[int, float] = {}
        for dim, tag in frags:
            if dim != 3:
                continue
            masses[tag] = gmsh.model.occ.getMass(3, tag)
        if not masses:
            raise RuntimeError("Fragment produced no 3D volumes.")
        sorted_tags = sorted(masses, key=masses.get)
        vol_ecs = sorted_tags[-1]
        ics_vols = [t for t in sorted_tags if t != vol_ecs]
        if not ics_vols:
            raise RuntimeError(f"No ICS volumes after fragment; masses={masses}")

        # Membrane = surfaces shared between any ICS and ECS.
        # Outer wall = surfaces only on ECS.
        ecs_surfs = set(s for _, s in gmsh.model.getBoundary([(3, vol_ecs)], oriented=False))
        ics_surfs: set[int] = set()
        for ic in ics_vols:
            ics_surfs |= set(s for _, s in gmsh.model.getBoundary([(3, ic)], oriented=False))
        mem_surfs = sorted(ics_surfs & ecs_surfs)
        outer_surfs = sorted(ecs_surfs - ics_surfs)

        gmsh.model.addPhysicalGroup(3, ics_vols, TAG_ICS)
        gmsh.model.addPhysicalGroup(3, [vol_ecs], TAG_ECS)
        gmsh.model.addPhysicalGroup(2, outer_surfs, TAG_OUTER)
        # Classify membrane surfaces by section when either per-section
        # tags or per-section refinement is requested. The bucket list
        # ``buckets[i]`` is the surfaces belonging to section i.
        if spec.per_section_tags or spec.refined_section_indices:
            buckets = _classify_surfaces(
                gmsh.model, mem_surfs, spec.sections, _n_sides(),
            )
        else:
            buckets = []
        if spec.per_section_tags:
            # cgx's `gamma_tags` handles a list of facet markers as the
            # membrane union, so no other code paths need to change.
            for i, surfs in enumerate(buckets):
                if surfs:
                    gmsh.model.addPhysicalGroup(
                        2, surfs, TAG_MEMBRANE_BASE + i,
                    )
        else:
            gmsh.model.addPhysicalGroup(2, mem_surfs, TAG_MEMBRANE)

        # Size field: graded by distance from membrane surfaces
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", mem_surfs)
        f_th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMin", spec.h_membrane_um)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMax", spec.h_outer_um)
        gmsh.model.mesh.field.setNumber(f_th, "DistMin", 0.0)
        gmsh.model.mesh.field.setNumber(f_th, "DistMax", grade_d)
        # Without this the field is unbounded past grade_d and the
        # far ECS gets ~1 mm tets instead of h_outer, which cost 20-50%
        # of V_e (tests/test_ecs_far_field.py).
        gmsh.model.mesh.field.setNumber(f_th, "StopAtDistMax", 0)

        # Optional per-section refinement: a second Distance+Threshold
        # field scoped to the membrane surfaces of selected sections
        # (typically thin axon hillock + initial segment). Combined with
        # the global field via Min so we take the FINER of the two
        # everywhere. Tapers from refined_h_membrane_um at the surface
        # to spec.h_membrane_um (the global membrane size) over
        # refined_grade_distance_um, after which the global field takes
        # over and continues grading to h_outer.
        active_field = f_th
        if spec.refined_section_indices and buckets:
            refined_surfs = []
            for i in spec.refined_section_indices:
                if 0 <= i < len(buckets):
                    refined_surfs.extend(buckets[i])
            if refined_surfs:
                f_dist_r = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(
                    f_dist_r, "SurfacesList", refined_surfs,
                )
                f_th_r = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(f_th_r, "InField", f_dist_r)
                gmsh.model.mesh.field.setNumber(
                    f_th_r, "SizeMin", spec.refined_h_membrane_um,
                )
                gmsh.model.mesh.field.setNumber(
                    f_th_r, "SizeMax", spec.h_membrane_um,
                )
                gmsh.model.mesh.field.setNumber(f_th_r, "DistMin", 0.0)
                gmsh.model.mesh.field.setNumber(
                    f_th_r, "DistMax", spec.refined_grade_distance_um,
                )
                gmsh.model.mesh.field.setNumber(f_th_r, "StopAtDistMax", 1)
                f_min = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(
                    f_min, "FieldsList", [f_th, f_th_r],
                )
                active_field = f_min
                _phase(
                    f"per-section refinement: {len(refined_surfs)} surfaces "
                    f"in {len(spec.refined_section_indices)} sections, "
                    f"h={spec.refined_h_membrane_um}µm "
                    f"over {spec.refined_grade_distance_um}µm"
                )
            else:
                _phase("refined_section_indices set but no surfaces matched")

        gmsh.model.mesh.field.setAsBackgroundMesh(active_field)
        _phase("size field set; entering 3D mesh generate")

        gmsh.model.mesh.generate(3)
        _phase("3D mesh generated")
        if spec.optimize_netgen:
            gmsh.model.mesh.optimize("Netgen")
            _phase("Netgen optimize done")

        gmsh.write(str(msh_path))
        n_segments = sum(len(t) for t in per_section_segment_tags)
        print(
            f"[branched mesh rank0] {len(spec.sections)} sections, "
            f"{n_segments} segments → {len(per_section_solid_tags)} "
            f"per-section solids → {len(ics_tags_pre_frag)} ICS pre-frag, "
            f"pad={pad}µm; "
            f"h={spec.h_membrane_um}→{spec.h_outer_um}µm over {grade_d}µm; "
            f".msh written to {msh_path}"
        )
    finally:
        # Don't gmsh.finalize(); gmsh.clear() at the next call resets
        # state without the re-init flakiness we saw before.
        pass


def _distance_to_section_surface(
    pts: np.ndarray, sec: SectionPath, n_sides: int,
) -> np.ndarray:
    """Distance (µm) from points (n, 3) to the surface of a section's
    capped frusta. Zero anywhere between an ``n_sides`` polygon's apothem
    and circumradius, so a prism's flat faces score 0 for their own
    section."""
    best = np.full(len(pts), np.inf)
    d = sec.diameters_um
    for k in range(len(sec.points_um) - 1):
        a, axis = sec.points_um[k], sec.points_um[k + 1] - sec.points_um[k]
        L = float(np.linalg.norm(axis))
        if L < 1e-12:
            continue
        u = axis / L
        t = (pts - a) @ u
        r = np.linalg.norm(pts - a - t[:, None] * u, axis=1)
        R = 0.5 * (d[k] + (d[k + 1] - d[k]) * np.clip(t / L, 0.0, 1.0))
        apothem = R * np.cos(np.pi / n_sides)
        radial = np.where(r > R, r - R, np.minimum(r - apothem, 0.0))
        axial = np.maximum(-t, t - L)
        inside = (radial <= 0) & (axial <= 0)
        dist = np.where(
            inside, np.minimum(-radial, -axial),
            np.hypot(np.maximum(radial, 0.0), np.maximum(axial, 0.0)),
        )
        best = np.minimum(best, dist)
    return best


def _closest_section(
    pts: np.ndarray, weights: np.ndarray, sections: list, n_sides: int,
) -> int:
    """Section whose own surface lies closest, on average, to ``pts``.

    Comparing centerlines instead handed most of a soma to its children
    whenever their paths start inside it: on M&S j7 the soma kept 27% of
    its membrane, and 128 µm² of it got the hillock's and initial
    segment's Na density.
    """
    scores = [
        float(np.average(_distance_to_section_surface(pts, sec, n_sides), weights=weights))
        for sec in sections
    ]
    return int(np.argmin(scores))


def _classify_surfaces(gmsh_model, mem_surfs: list[int], sections: list, n_sides: int,
                       ) -> list[list[int]]:
    """``buckets[i]`` = the CAD membrane surfaces belonging to section i,
    judged from points sampled along each surface's boundary curves."""
    buckets: list[list[int]] = [[] for _ in sections]
    for surf in mem_surfs:
        pts = []
        for _, c in gmsh_model.getBoundary([(2, surf)], oriented=False):
            lo, hi = gmsh_model.getParametrizationBounds(1, c)
            pts.append(gmsh_model.getValue(1, c, np.linspace(lo[0], hi[0], 5)))
        pts = np.concatenate(pts).reshape(-1, 3)
        buckets[_closest_section(pts, np.ones(len(pts)), sections, n_sides)].append(surf)
    return buckets


def _retag_membrane(gmsh, sections: list, n_sides: int) -> int:
    """Reassign per-section membrane tags on a meshed model, scoring each
    surface by its triangles. Returns how many surfaces changed section."""
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = np.zeros((int(ntags.max()) + 1, 3))
    xyz[ntags.astype(np.int64)] = coords.reshape(-1, 3)
    old = {
        int(e): p for _, p in gmsh.model.getPhysicalGroups(2) if p >= TAG_MEMBRANE_BASE
        for e in gmsh.model.getEntitiesForPhysicalGroup(2, p)
    }
    new = {}
    for e in old:
        tri = xyz[gmsh.model.mesh.getElementsByType(2, e)[1].astype(np.int64).reshape(-1, 3)]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        new[e] = TAG_MEMBRANE_BASE + _closest_section(
            tri.mean(axis=1), area + 1e-30, sections, n_sides)
    changed = sum(new[e] != old[e] for e in old)
    if changed:
        gmsh.model.removePhysicalGroups([(2, p) for p in set(old.values())])
        for p in sorted(set(new.values())):
            gmsh.model.addPhysicalGroup(2, [e for e in new if new[e] == p], p)
    return changed

