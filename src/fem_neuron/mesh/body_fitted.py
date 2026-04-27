"""Body-fitted graded mesh: cell ICS as a triangulated surface produced
by AlphaMeshSwc from an SWC file, embedded in an outer ECS box, then
volumetrically meshed by TetGen.

Compared to `fem_neuron.mesh.branched.cylinder_branched_to_xdmf`:

  - Branched mesher: gmsh OCC builds the cell as fused cylinders, then
    boolean-fragments with a box. The fuse step over a Y or T junction
    produces measurably worse tet quality near the seam (~5–11 mV V_m
    bias vs NEURON in the M4 diagnostic).
  - Body-fitted mesher: cell triangulation comes from AMS (alpha-wrap
    of the SWC frustum union — one continuous watertight surface, no
    OCC seams). We hand TetGen a `.poly` PLC of cell + axis-aligned
    box and let it tetrahedralize the two regions in one pass.

The cell triangulation comes from AlphaMeshSwc (GPL-3.0, separate
repo). We invoke it as an external CLI subprocess; we do NOT vendor
it because of the GPL.

Output: cgx-compatible XDMF (mesh + cell tags + facet tags), with the
same TAG_ICS=1, TAG_ECS=2, TAG_OUTER=3, TAG_MEMBRANE=4 convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import numpy as np
from mpi4py import MPI

import dolfinx

from fem_neuron.mesh.cylinder import (
    TAG_ICS, TAG_ECS, TAG_OUTER, TAG_MEMBRANE,
)


# -----------------------------------------------------------------------------
# AMS / TetGen path discovery
# -----------------------------------------------------------------------------


def _resolve_ams_root() -> Path:
    """Locate the AlphaMeshSwc clone."""
    env = os.environ.get("FEM_NEURON_AMS_ROOT")
    if env:
        p = Path(env)
        if (p / "mesh_swc.py").exists():
            return p
        raise RuntimeError(
            f"FEM_NEURON_AMS_ROOT={env} but mesh_swc.py not found there"
        )
    candidates = [
        Path.home() / "claude" / "Alpha_Mesh_Swc",
        Path.home() / "code" / "Alpha_Mesh_Swc",
        Path.home() / "Alpha_Mesh_Swc",
    ]
    for c in candidates:
        if (c / "mesh_swc.py").exists():
            return c
    raise RuntimeError(
        "Could not find AlphaMeshSwc. Clone it from "
        "https://github.com/AlexMcSD/Alpha_Mesh_Swc and either "
        "set FEM_NEURON_AMS_ROOT or place at one of: "
        + ", ".join(str(c) for c in candidates)
    )


def _tetgen_binary() -> Path:
    """The TetGen binary bundled with AMS, on macOS."""
    return _resolve_ams_root() / "src" / "tetgen" / "mac64" / "tetgen"


# -----------------------------------------------------------------------------
# Spec + driver
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class BodyFittedMeshSpec:
    """Spec for a body-fitted cell mesh embedded in an outer box."""

    swc_path: Path                     # input SWC file
    ecs_pad_um: float                  # box pad beyond cell bounding box
    h_outer_um: float = 80.0           # tet edge target in outer ECS
    # AMS alpha-wrap parameter (fraction of bbox diagonal). None lets
    # AMS pick a default based on the SWC's smallest radius.
    alpha_fraction: float | None = None
    # Set to keep the AMS PLY around for inspection.
    ply_keep_path: Path | None = None
    # TetGen quality bound (lower = better quality, more cells).
    tetgen_quality: float = 1.4


def cylinder_body_fitted_to_xdmf(spec: BodyFittedMeshSpec, out_stem: Path) -> Path:
    """Build a body-fitted cell + outer ECS box mesh.

    Returns the cell-tags XDMF path (same file holds facet tags too).
    """
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    mesh_path = out_stem.with_suffix(".xdmf")
    facets_path = out_stem.parent / f"{out_stem.name}_facets.xdmf"

    with tempfile.TemporaryDirectory(prefix="bf_") as work:
        work = Path(work)

        # 1. Run AMS on the SWC → watertight PLY of cell surface.
        ply_path = _run_ams(spec.swc_path, work / "ams", spec.alpha_fraction)
        if spec.ply_keep_path is not None:
            shutil.copy(ply_path, spec.ply_keep_path)

        import trimesh
        cell_mesh = trimesh.load_mesh(str(ply_path), process=False)
        if not cell_mesh.is_watertight:
            print(
                f"[body_fitted] WARN: cell PLY is not watertight "
                f"(faces={len(cell_mesh.faces)}). Proceeding anyway."
            )
        cell_verts = np.asarray(cell_mesh.vertices)
        cell_faces = np.asarray(cell_mesh.faces)
        cell_min = cell_verts.min(axis=0)
        cell_max = cell_verts.max(axis=0)
        print(
            f"[body_fitted] cell PLY: {cell_verts.shape[0]} verts, "
            f"{cell_faces.shape[0]} faces, "
            f"bbox=[{cell_min.round(1)}, {cell_max.round(1)}] µm"
        )

        # 2. Box around the cell.
        pad = spec.ecs_pad_um
        box_lo = cell_min - pad
        box_hi = cell_max + pad
        box_corners = np.array([
            [box_lo[0], box_lo[1], box_lo[2]],
            [box_hi[0], box_lo[1], box_lo[2]],
            [box_hi[0], box_hi[1], box_lo[2]],
            [box_lo[0], box_hi[1], box_lo[2]],
            [box_lo[0], box_lo[1], box_hi[2]],
            [box_hi[0], box_lo[1], box_hi[2]],
            [box_hi[0], box_hi[1], box_hi[2]],
            [box_lo[0], box_hi[1], box_hi[2]],
        ])
        # 12 triangles, indices into box_corners. CCW outward.
        box_tris = np.array([
            [0, 2, 1], [0, 3, 2],          # z=lo
            [4, 5, 6], [4, 6, 7],          # z=hi
            [0, 1, 5], [0, 5, 4],          # y=lo
            [3, 7, 6], [3, 6, 2],          # y=hi
            [0, 4, 7], [0, 7, 3],          # x=lo
            [1, 2, 6], [1, 6, 5],          # x=hi
        ])

        # 3. Region anchors:
        #    - ICS: a point strictly inside the cell. The bbox-centre may
        #      fall outside (e.g. for a Y-junction), so we use the
        #      first cell-vertex offset slightly along its inward normal.
        ics_anchor = _interior_point_in_cell(cell_mesh)
        #    - ECS: a point strictly inside the box but well outside the
        #      cell. A box corner shifted inward by 5% of the box span.
        ecs_anchor = box_lo + 0.05 * (box_hi - box_lo)

        # 4. Write the .poly PLC + run TetGen.
        poly_path = work / "scene.poly"
        _write_tetgen_poly(
            poly_path,
            verts=np.vstack([cell_verts, box_corners]),
            cell_faces=cell_faces,                                    # 0-based
            box_faces=box_tris + cell_verts.shape[0],
            ics_anchor=ics_anchor, ecs_anchor=ecs_anchor,
            ics_region=TAG_ICS, ecs_region=TAG_ECS,
        )
        max_vol = (spec.h_outer_um ** 3) / 6.0
        cmd = [
            str(_tetgen_binary()),
            f"-pq{spec.tetgen_quality}a{max_vol:.4g}AQ",
            str(poly_path),
        ]
        print(f"[body_fitted] tetgen: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"TetGen failed (exit {res.returncode}):\n"
                f"--- stdout ---\n{res.stdout}\n"
                f"--- stderr ---\n{res.stderr}"
            )

        # 5. Convert TetGen output → gmsh .msh → dolfinx (via gmshio).
        # Going through gmshio is the only path I've found that keeps
        # the cell ordering consistent between mesh and meshtags;
        # building a dolfinx mesh + meshtags by hand renumbers cells
        # and the tags get scrambled.
        tg_stem = poly_path.parent / (poly_path.stem + ".1")
        msh_path = work / "scene.msh"
        _tetgen_to_gmsh_msh(
            tg_stem, msh_path,
            box_lo_um=box_lo, box_hi_um=box_hi,
            tag_membrane=TAG_MEMBRANE, tag_outer=TAG_OUTER,
        )
        mesh, ct, ft = dolfinx.io.gmshio.read_from_msh(
            str(msh_path), MPI.COMM_WORLD, gdim=3,
        )

        # 6. Write XDMF the way cgx expects.
        ct.name = "ct"
        ft.name = "ft"
        with dolfinx.io.XDMFFile(MPI.COMM_WORLD, mesh_path, "w") as f:
            f.write_mesh(mesh)
            f.write_meshtags(ct, mesh.geometry)
            f.write_meshtags(ft, mesh.geometry)
        with dolfinx.io.XDMFFile(MPI.COMM_WORLD, facets_path, "w") as f:
            f.write_mesh(mesh)
            f.write_meshtags(ft, mesh.geometry)

        n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
        n_nodes = mesh.geometry.x.shape[0]
        print(
            f"[body_fitted] {spec.swc_path.name}: pad={pad}µm, "
            f"h_outer={spec.h_outer_um}µm; "
            f"nodes={n_nodes}, cells={n_cells}"
        )
        return mesh_path


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _run_ams(swc: Path, out_dir: Path, alpha_fraction: float | None) -> Path:
    """Invoke AMS as a subprocess. Returns the path to the cell PLY."""
    swc = Path(swc).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ams_root = _resolve_ams_root()
    cmd = ["python", "mesh_swc.py", str(swc), "--output_dir", str(out_dir)]
    if alpha_fraction is not None:
        cmd += ["--alpha", str(alpha_fraction)]
    print(f"[body_fitted] AMS: {' '.join(cmd)} (cwd={ams_root})")
    res = subprocess.run(cmd, cwd=str(ams_root), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"AlphaMeshSwc failed (exit {res.returncode}):\n"
            f"--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
        )
    expected = out_dir / (swc.stem + ".ply")
    if not expected.exists():
        raise RuntimeError(
            f"AMS finished but didn't produce {expected}. "
            f"stdout tail:\n{res.stdout[-1000:]}"
        )
    return expected


def _interior_point_in_cell(cell_mesh) -> np.ndarray:
    """Return a 3D point strictly inside the cell mesh.

    Strategy: pick a face, take its centroid, step a small distance
    along its inward-pointing normal. Falls back to the bbox centre if
    that fails the contains() check.
    """
    face_idx = 0
    centroid = cell_mesh.triangles_center[face_idx]
    normal = cell_mesh.face_normals[face_idx]
    diag = float(np.linalg.norm(cell_mesh.bounding_box.extents))
    step = max(1e-3, 1e-4 * diag)
    candidate = centroid - step * normal
    try:
        if cell_mesh.contains([candidate])[0]:
            return candidate
    except Exception:
        pass
    return cell_mesh.center_mass.copy()


def _write_tetgen_poly(
    path: Path, *,
    verts: np.ndarray,
    cell_faces: np.ndarray,    # (N_cell, 3) 0-based vertex indices
    box_faces: np.ndarray,     # (12, 3) 0-based vertex indices
    ics_anchor: np.ndarray,
    ecs_anchor: np.ndarray,
    ics_region: int,
    ecs_region: int,
):
    """Emit a TetGen-format .poly PLC file."""
    n_v = verts.shape[0]
    n_facets = cell_faces.shape[0] + box_faces.shape[0]
    lines: list[str] = []
    lines.append(f"# Body-fitted cell + ECS box for fem_neuron")
    lines.append(f"# vertices: dim 3, no attrs, no boundary marker")
    lines.append(f"{n_v} 3 0 0")
    for i, v in enumerate(verts):
        lines.append(f"{i + 1} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        # TetGen .poly indexes from 1.

        # (one vertex per line)
    lines.append(f"# facets: count, boundary marker present (1=yes)")
    lines.append(f"{n_facets} 1")
    # Cell triangles → boundary marker = TAG_MEMBRANE
    for tri in cell_faces:
        lines.append(f"1 0 {TAG_MEMBRANE}")            # 1 polygon, 0 holes, marker
        lines.append(f"3 {tri[0]+1} {tri[1]+1} {tri[2]+1}")
    # Box triangles → boundary marker = TAG_OUTER
    for tri in box_faces:
        lines.append(f"1 0 {TAG_OUTER}")
        lines.append(f"3 {tri[0]+1} {tri[1]+1} {tri[2]+1}")
    # Holes section: none (we use regions instead).
    lines.append("0")
    # Regions section: assigns a tag to each connected volumetric region.
    lines.append(f"# regions: count")
    lines.append("2")
    a = ics_anchor; b = ecs_anchor
    # region_id  x  y  z  attribute  max_volume
    # max_volume = -1 means "use the global -a value"
    lines.append(f"1 {a[0]:.6f} {a[1]:.6f} {a[2]:.6f} {ics_region} -1")
    lines.append(f"2 {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {ecs_region} -1")
    path.write_text("\n".join(lines) + "\n")


def _tetgen_to_gmsh_msh(
    stem: Path, msh_path: Path, *,
    box_lo_um: np.ndarray, box_hi_um: np.ndarray,
    tag_membrane: int, tag_outer: int,
):
    """Convert TetGen .node/.ele/.face → Gmsh-format .msh (v2.2 ASCII).

    Cell physical tags = TetGen region attributes (so TAG_ICS / TAG_ECS
    propagate cleanly). Facet physical tags are assigned by location:
    membrane = facet between an ICS-region tet and an ECS-region tet,
    outer = facet on the box bounding plane. Other faces are dropped.
    """
    nodes_path = stem.parent / f"{stem.name}.node"
    eles_path = stem.parent / f"{stem.name}.ele"

    coords, _node_attrs = _read_tetgen_nodes(nodes_path)
    cells, region_tags = _read_tetgen_eles(eles_path)
    n_v = coords.shape[0]
    n_c = cells.shape[0]

    # Identify outer/membrane facets by location + region adjacency.
    # Build a dict (sorted v-triple) → list of (cell_idx, region_tag)
    # to detect ICS↔ECS facets.
    face_to_cells: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for ci in range(n_c):
        v = cells[ci]
        # 4 faces per tet — combinations of 3 of 4 vertices
        for f in (
            (v[0], v[1], v[2]),
            (v[0], v[1], v[3]),
            (v[0], v[2], v[3]),
            (v[1], v[2], v[3]),
        ):
            key = tuple(sorted(f))
            face_to_cells.setdefault(key, []).append(
                (ci, int(region_tags[ci]))
            )

    membrane_faces: list[tuple[int, int, int]] = []
    outer_faces: list[tuple[int, int, int]] = []
    tol_um = 1e-3
    for key, owners in face_to_cells.items():
        if len(owners) == 1:
            # Boundary face: check if it's on a box plane.
            v = np.array(key)
            v_xyz = coords[v]
            on_box = False
            for axis in range(3):
                if np.all(np.isclose(v_xyz[:, axis], box_lo_um[axis], atol=tol_um)):
                    on_box = True; break
                if np.all(np.isclose(v_xyz[:, axis], box_hi_um[axis], atol=tol_um)):
                    on_box = True; break
            if on_box:
                outer_faces.append(key)
        elif len(owners) == 2:
            r0, r1 = owners[0][1], owners[1][1]
            if (r0 == TAG_ICS and r1 == TAG_ECS) or (r0 == TAG_ECS and r1 == TAG_ICS):
                membrane_faces.append(key)

    print(
        f"[body_fitted] msh export: {n_v} verts, {n_c} tets; "
        f"{len(membrane_faces)} membrane, {len(outer_faces)} outer facets"
    )

    # Write Gmsh 2.2 ASCII .msh.
    with open(msh_path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write("$PhysicalNames\n")
        f.write("4\n")
        f.write(f'3 {TAG_ICS} "ICS"\n')
        f.write(f'3 {TAG_ECS} "ECS"\n')
        f.write(f'2 {tag_outer} "outer"\n')
        f.write(f'2 {tag_membrane} "membrane"\n')
        f.write("$EndPhysicalNames\n")
        f.write("$Nodes\n")
        f.write(f"{n_v}\n")
        for i, c in enumerate(coords):
            f.write(f"{i+1} {c[0]:.9g} {c[1]:.9g} {c[2]:.9g}\n")
        f.write("$EndNodes\n")
        f.write("$Elements\n")
        n_facets = len(membrane_faces) + len(outer_faces)
        f.write(f"{n_facets + n_c}\n")
        eid = 1
        # Type 2 = 3-node triangle. Type 4 = 4-node tetrahedron.
        # Format: id type n_tags physical elementary [node1 ...]
        for tri in outer_faces:
            f.write(f"{eid} 2 2 {tag_outer} {tag_outer} "
                    f"{tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
            eid += 1
        for tri in membrane_faces:
            f.write(f"{eid} 2 2 {tag_membrane} {tag_membrane} "
                    f"{tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
            eid += 1
        for ci in range(n_c):
            phys = int(region_tags[ci])
            v = cells[ci]
            f.write(f"{eid} 4 2 {phys} {phys} "
                    f"{v[0]+1} {v[1]+1} {v[2]+1} {v[3]+1}\n")
            eid += 1
        f.write("$EndElements\n")


def _tetgen_to_dolfinx_legacy(
    stem: Path, *,
    box_lo: np.ndarray, box_hi: np.ndarray,
    tag_membrane: int, tag_outer: int,
):
    """Read TetGen .node/.ele/.face into a dolfinx Mesh + cell/facet tags.

    Returns (mesh, cell_tags, facet_tags). Cell tags carry the region
    attribute that TetGen wrote. Facet tags use the face boundary
    markers we set in the .poly (TAG_MEMBRANE for cell faces, TAG_OUTER
    for box faces). Other facets (interior) get tag 0 and are dropped.
    """
    # `stem` looks like ".../scene.1"; we want ".../scene.1.node" — but
    # Path.with_suffix replaces ".1" with ".node". Build the strings.
    nodes_path = stem.parent / f"{stem.name}.node"
    eles_path = stem.parent / f"{stem.name}.ele"
    faces_path = stem.parent / f"{stem.name}.face"

    coords, _node_attrs = _read_tetgen_nodes(nodes_path)
    cells, region_tags = _read_tetgen_eles(eles_path)
    face_verts, face_markers = _read_tetgen_faces(faces_path)

    # IMPORTANT: cgx applies `mesh_conversion_factor=1e-6` to convert
    # the dolfinx mesh's coords (in µm, written by gmsh) to meters.
    # The branched mesher relies on this — gmsh outputs µm coords and
    # cgx scales them on load. We must do the same here: keep TetGen's
    # µm coords, do NOT pre-scale to meters.
    import basix.ufl
    elem = basix.ufl.element(
        "Lagrange", basix.CellType.tetrahedron, 1, shape=(3,),
    )
    domain = dolfinx.mesh.create_mesh(
        MPI.COMM_WORLD, cells.astype(np.int64), coords,
        e=elem,
    )

    # Cell tags from TetGen region attributes.
    n_cells = cells.shape[0]
    ct = dolfinx.mesh.meshtags(
        domain, domain.topology.dim,
        np.arange(n_cells, dtype=np.int32),
        region_tags.astype(np.int32),
    )

    # Facet tags: identify membrane vs outer-wall facets geometrically.
    # Membrane = facet between an ICS cell (region tag = TAG_ICS) and an
    # ECS cell (region tag = TAG_ECS). Outer = facet on the box boundary
    # (centroid coincides with one of the 6 box planes within tol).
    fdim = domain.topology.dim - 1
    domain.topology.create_entities(fdim)
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    f_to_c = domain.topology.connectivity(fdim, domain.topology.dim)
    domain.topology.create_connectivity(fdim, 0)
    f_to_v = domain.topology.connectivity(fdim, 0)

    n_facets = domain.topology.index_map(fdim).size_local
    # cell -> region_tag lookup (in dolfinx cell index order)
    cell_region = ct.values   # already in dolfinx order, shape (n_cells,)

    # Coords are in µm (cgx applies its own mesh_conversion_factor=1e-6
    # to convert to meters internally). Stay in µm for the facet test.
    coords = domain.geometry.x
    box_lo_um = box_lo
    box_hi_um = box_hi
    tol_um = 1e-3   # 1 nm in µm

    facet_indices = []
    facet_values = []
    for fi in range(n_facets):
        cells_ = f_to_c.links(fi)
        verts = f_to_v.links(fi)
        v_coords = coords[verts]
        on_box = False
        for axis in range(3):
            if np.all(np.isclose(v_coords[:, axis], box_lo_um[axis], atol=tol_um)):
                on_box = True
                break
            if np.all(np.isclose(v_coords[:, axis], box_hi_um[axis], atol=tol_um)):
                on_box = True
                break
        if on_box:
            facet_indices.append(fi)
            facet_values.append(tag_outer)
            continue
        if len(cells_) == 2:
            r0, r1 = cell_region[int(cells_[0])], cell_region[int(cells_[1])]
            if (r0 == TAG_ICS and r1 == TAG_ECS) or (r0 == TAG_ECS and r1 == TAG_ICS):
                facet_indices.append(fi)
                facet_values.append(tag_membrane)

    ft = dolfinx.mesh.meshtags(
        domain, fdim,
        np.asarray(facet_indices, dtype=np.int32),
        np.asarray(facet_values, dtype=np.int32),
    )
    print(
        f"[body_fitted] facet tags: {sum(v == tag_membrane for v in facet_values)} "
        f"membrane, {sum(v == tag_outer for v in facet_values)} outer"
    )
    return domain, ct, ft


def _read_tetgen_nodes(p: Path):
    """Parse a TetGen .node file. Returns (coords[N,3], attrs[N,k])."""
    arr = np.loadtxt(p, comments="#")
    if arr.ndim == 1:   # header on one line, then 1 node
        arr = arr.reshape(1, -1)
    # First row may or may not be a header; np.loadtxt skips comment lines
    # but TetGen's first non-comment row IS the count header. Detect by
    # checking if its first column is the total node count or an id.
    header = np.loadtxt(p, max_rows=1, comments="#")
    n_nodes = int(header[0])
    n_attrs = int(header[2]) if header.size >= 3 else 0
    body = np.loadtxt(p, skiprows=1, comments="#", max_rows=n_nodes)
    if body.ndim == 1:
        body = body.reshape(1, -1)
    # Columns: id, x, y, z, [attrs ...], [boundary marker]
    coords = body[:, 1:4]
    attrs = body[:, 4:4 + n_attrs] if n_attrs > 0 else np.zeros((n_nodes, 0))
    return coords, attrs


def _read_tetgen_eles(p: Path):
    """Parse a TetGen .ele file. Returns (cells[N,4], region_tags[N])."""
    header = np.loadtxt(p, max_rows=1, comments="#")
    n_cells = int(header[0])
    n_per_cell = int(header[1])           # should be 4 for tets
    n_attrs = int(header[2]) if header.size >= 3 else 0
    body = np.loadtxt(p, skiprows=1, comments="#", max_rows=n_cells)
    if body.ndim == 1:
        body = body.reshape(1, -1)
    cells = body[:, 1:1 + n_per_cell].astype(np.int64) - 1   # 1-based → 0-based
    if n_attrs > 0:
        region_tags = body[:, 1 + n_per_cell].astype(np.int32)
    else:
        region_tags = np.zeros(n_cells, dtype=np.int32)
    unique, counts = np.unique(region_tags, return_counts=True)
    print(
        f"[body_fitted] tetgen .ele: n_cells={n_cells}, n_attrs={n_attrs}, "
        f"region tags: {dict(zip(unique.tolist(), counts.tolist()))}"
    )
    return cells, region_tags


def _read_tetgen_faces(p: Path):
    """Parse a TetGen .face file. Returns (face_verts[N,3], markers[N])."""
    header = np.loadtxt(p, max_rows=1, comments="#")
    n_faces = int(header[0])
    n_markers = int(header[1]) if header.size >= 2 else 0
    body = np.loadtxt(p, skiprows=1, comments="#", max_rows=n_faces)
    if body.ndim == 1:
        body = body.reshape(1, -1)
    face_verts = body[:, 1:4].astype(np.int64) - 1
    markers = (
        body[:, 4].astype(np.int32) if n_markers > 0
        else np.zeros(n_faces, dtype=np.int32)
    )
    return face_verts, markers


def _facet_indices_from_vertices(domain, face_verts: np.ndarray) -> np.ndarray:
    """Map (n, 3) arrays of vertex indices to dolfinx facet indices."""
    fdim = domain.topology.dim - 1
    f_to_v = domain.topology.connectivity(fdim, 0)
    if f_to_v is None:
        domain.topology.create_connectivity(fdim, 0)
        f_to_v = domain.topology.connectivity(fdim, 0)

    # Build a hashmap from (sorted v-triplet) → facet index.
    n_facets = domain.topology.index_map(fdim).size_local
    facet_lookup: dict[tuple[int, int, int], int] = {}
    for i in range(n_facets):
        v = tuple(sorted(int(j) for j in f_to_v.links(i)))
        if len(v) == 3:
            facet_lookup[v] = i

    out = np.full(face_verts.shape[0], -1, dtype=np.int64)
    for i, fv in enumerate(face_verts):
        key = tuple(sorted(int(j) for j in fv))
        out[i] = facet_lookup.get(key, -1)
    missing = (out < 0).sum()
    if missing > 0:
        print(
            f"[body_fitted] WARN: {missing}/{out.size} TetGen faces had "
            f"no dolfinx facet match; dropping them."
        )
    out = out[out >= 0]
    return out
