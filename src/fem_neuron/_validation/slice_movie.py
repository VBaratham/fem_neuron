"""Render an MP4 of V_m (colored cable line) and V_e (heatmap) over time
on a 2D slice through a cgx KNP-EMI problem.

Usage pattern:
    extractor = SliceExtractor(problem, plane="y=0", grid_um=1.5,
                                bbox_um=((-300, -300, -100), (300, 300, 300)))
    snapshots = [extractor.eval_snapshot(problem) for _ in range(n_steps)]
    write_movie(snapshots, t_ms_array, out_path="movie.mp4")

The extractor evaluates phi_e at a 2D grid of points in the chosen plane
(masked to ECS cells) and phi_m on membrane DOFs whose 3D coords lie
within `slice_thickness_um` of the plane (then projected onto it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math

import numpy as np


@dataclass
class SliceSnapshot:
    """One frame's worth of slice data."""
    phi_e_grid: np.ndarray           # (n_z, n_x) ECS phi in V; NaN in ICS / outside
    phi_m_pts: np.ndarray            # (n_mem, 3) projected (x, z, phi_m_V) — y already collapsed
    t_s: float


class SliceExtractor:
    """Build a 2D evaluation grid on a chosen plane through a cgx mesh,
    then evaluate phi_e and locate V_m membrane DOFs on each timestep.

    `plane` is one of "x=0", "y=0", "z=0" (axis-aligned only for v0).
    The 2D plot axes are chosen so the cable axis is horizontal:
        y=0 → axes are (z horizontal, x vertical)
        x=0 → axes are (z horizontal, y vertical)
        z=0 → axes are (x horizontal, y vertical)

    `bbox_um` is ((xlo,ylo,zlo), (xhi,yhi,zhi)) in microns. The grid
    spans the two non-fixed axes within those bounds.
    """

    def __init__(
        self,
        problem,
        plane: str,
        bbox_um: tuple[tuple[float, float, float], tuple[float, float, float]],
        grid_um: float = 2.0,
        slice_thickness_um: float = 5.0,
        max_dof_dist_um: float | None = None,
    ):
        import dolfinx
        import dolfinx.geometry as dgeom

        self.problem = problem
        self.plane = plane
        self.grid_um = grid_um
        self.slice_thickness_um = slice_thickness_um

        # Parse plane spec
        if "=" not in plane:
            raise ValueError("plane must look like 'y=0', 'x=10', etc.")
        axis_label, val_str = plane.split("=")
        self.fixed_axis = {"x": 0, "y": 1, "z": 2}[axis_label.strip()]
        self.fixed_value_um = float(val_str)
        self.fixed_value_m = self.fixed_value_um * 1e-6

        # Horizontal axis = highest of the two free axes (so cable along
        # z is horizontal for y=0 / x=0 slices).
        free_axes = [a for a in range(3) if a != self.fixed_axis]
        self.h_axis, self.v_axis = free_axes[1], free_axes[0]

        (xlo, ylo, zlo), (xhi, yhi, zhi) = bbox_um
        bbox_lo = np.array([xlo, ylo, zlo])
        bbox_hi = np.array([xhi, yhi, zhi])
        h_vals = np.arange(bbox_lo[self.h_axis], bbox_hi[self.h_axis] + grid_um, grid_um)
        v_vals = np.arange(bbox_lo[self.v_axis], bbox_hi[self.v_axis] + grid_um, grid_um)
        self.h_um = h_vals
        self.v_um = v_vals
        self._grid_shape = (v_vals.size, h_vals.size)

        H, V = np.meshgrid(h_vals, v_vals, indexing="xy")
        # Flat 2D grid points in meters (in mesh frame).
        pts_um = np.zeros((H.size, 3), dtype=np.float64)
        pts_um[:, self.h_axis] = H.ravel()
        pts_um[:, self.v_axis] = V.ravel()
        pts_um[:, self.fixed_axis] = self.fixed_value_um
        self._grid_pts_m = pts_um * 1e-6

        # Restrict the grid to points within slice_thickness/2 of the slicing
        # plane. (Currently every point is exactly on the plane, so this is
        # always True; placeholder for non-axis-aligned planes.)
        # Instead, the slice_thickness is used for selecting MEMBRANE DOFs
        # near the plane (next block) and for selecting ECS DOFs to use as
        # interpolation sources (only those within ±half slice_thickness).
        thick_m = slice_thickness_um * 1e-6 / 2.0

        mesh = problem.mesh
        tdim = mesh.topology.dim
        fdim = tdim - 1

        # Membrane facets cached for the phi_m DOF block below.
        membrane_facets = problem.boundaries.indices[problem.boundaries.values == 4]

        # "In ECS" decision via cell tags + remember the cell idx for
        # Function.eval. We DON'T snap grid points to nearest DOFs;
        # instead we evaluate the FE basis at the exact grid point,
        # giving a smooth (CG1: linearly-interpolated) value independent
        # of where mesh DOFs happen to land. This produces smooth
        # heatmaps regardless of graded-mesh resolution.
        bb_tree = dgeom.bb_tree(mesh, tdim)
        candidates = dgeom.compute_collisions_points(bb_tree, self._grid_pts_m)
        colliding = dgeom.compute_colliding_cells(mesh, candidates, self._grid_pts_m)
        ecs_cell_set = set(int(c) for c in problem.subdomains.indices[
            problem.subdomains.values == 2
        ])
        n_pts = self._grid_pts_m.shape[0]
        in_ecs_mask = np.zeros(n_pts, dtype=bool)
        ecs_cell_for_pt = np.full(n_pts, -1, dtype=np.int64)
        for i in range(n_pts):
            links = colliding.links(i)
            for c in links:
                ci = int(c)
                if ci in ecs_cell_set:
                    in_ecs_mask[i] = True
                    ecs_cell_for_pt[i] = ci
                    break
        self._grid_valid_mask = in_ecs_mask
        self._ecs_pts_m = self._grid_pts_m[in_ecs_mask]
        self._ecs_cell_idx = ecs_cell_for_pt[in_ecs_mask]
        self._ecs_pt_local_idx = np.flatnonzero(in_ecs_mask)
        n_valid = int(in_ecs_mask.sum())
        print(
            f"[slice] plane={plane}, grid {len(h_vals)}×{len(v_vals)} "
            f"({n_pts} pts); {n_valid} inside ECS"
        )

        # Membrane phi_m DOFs in the slicing slab
        phi_m = problem.phi_m_prev
        mem_phi_m_dofs = dolfinx.fem.locate_dofs_topological(
            phi_m.function_space, fdim, membrane_facets
        )
        mem_coords_m = phi_m.function_space.tabulate_dof_coordinates()[mem_phi_m_dofs]
        in_slab_m = np.abs(
            mem_coords_m[:, self.fixed_axis] - self.fixed_value_m
        ) < thick_m
        self._mem_dofs_slab = mem_phi_m_dofs[in_slab_m]
        self._mem_coords_slab_m = mem_coords_m[in_slab_m]
        print(f"[slice] {len(self._mem_dofs_slab)} membrane phi_m DOFs in slab")

    def eval_snapshot(self, t_s: float) -> SliceSnapshot:
        """Evaluate phi_e at the exact ECS grid points via the FE basis
        (CG1: linear interpolation), then read phi_m at slab membrane
        DOFs. Returns a SliceSnapshot ready to plot.
        """
        p = self.problem
        phi_e_func = p.wh[1][p.N_ions]
        full = np.full(self._grid_pts_m.shape[0], np.nan, dtype=np.float64)
        if self._ecs_pts_m.shape[0] > 0:
            vals = phi_e_func.eval(self._ecs_pts_m, self._ecs_cell_idx)
            full[self._ecs_pt_local_idx] = vals.ravel()
        phi_e_grid = full.reshape(self._grid_shape)

        phi_m_arr = p.phi_m_prev.x.array[self._mem_dofs_slab]
        coords_um = self._mem_coords_slab_m * 1e6
        h_vals = coords_um[:, self.h_axis]
        v_vals = coords_um[:, self.v_axis]
        phi_m_pts = np.column_stack([h_vals, v_vals, phi_m_arr])
        return SliceSnapshot(phi_e_grid=phi_e_grid, phi_m_pts=phi_m_pts, t_s=t_s)


def write_movie(
    snapshots: list[SliceSnapshot],
    extractor: SliceExtractor,
    out_path: Path,
    title: str = "",
    fps: int = 12,
    v_e_clim_uV: tuple[float, float] | None = None,
    v_m_clim_mV: tuple[float, float] | None = None,
):
    """Write an MP4. Each frame: phi_e heatmap on the slice + V_m colored
    points overlaid on the cable membrane locations.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h_um = extractor.h_um
    v_um = extractor.v_um

    if v_e_clim_uV is None:
        all_phi_e = np.concatenate(
            [s.phi_e_grid[~np.isnan(s.phi_e_grid)] for s in snapshots
             if np.any(~np.isnan(s.phi_e_grid))]
        )
        if all_phi_e.size > 0:
            lo, hi = np.percentile(all_phi_e, [1, 99]) * 1e6
            v_e_clim_uV = (float(lo), float(hi))
        else:
            v_e_clim_uV = (-1.0, 1.0)

    if v_m_clim_mV is None:
        all_phi_m = np.concatenate([s.phi_m_pts[:, 2] for s in snapshots])
        lo, hi = np.percentile(all_phi_m, [1, 99]) * 1e3
        v_m_clim_mV = (float(lo), float(hi))

    fig, ax = plt.subplots(figsize=(9, 6))
    H, V = np.meshgrid(h_um, v_um)
    pcm = ax.pcolormesh(
        H, V, snapshots[0].phi_e_grid * 1e6,
        cmap="RdBu_r", vmin=v_e_clim_uV[0], vmax=v_e_clim_uV[1],
        shading="auto",
    )
    cbar = fig.colorbar(pcm, ax=ax, label="V_e [µV]", pad=0.01)

    sc = ax.scatter(
        snapshots[0].phi_m_pts[:, 0],
        snapshots[0].phi_m_pts[:, 1],
        c=snapshots[0].phi_m_pts[:, 2] * 1e3,
        cmap="viridis",
        vmin=v_m_clim_mV[0], vmax=v_m_clim_mV[1],
        s=8, edgecolors="k", linewidths=0.2,
    )
    cbar2 = fig.colorbar(sc, ax=ax, label="V_m [mV]", pad=0.07)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{'xyz'[extractor.h_axis]} [µm]")
    ax.set_ylabel(f"{'xyz'[extractor.v_axis]} [µm]")
    ttl = ax.set_title(f"{title}  |  t = {snapshots[0].t_s*1e3:.2f} ms")

    writer = FFMpegWriter(fps=fps, bitrate=2000,
                         metadata=dict(artist="fem_neuron"))
    with writer.saving(fig, str(out_path), dpi=110):
        for snap in snapshots:
            pcm.set_array((snap.phi_e_grid * 1e6).ravel())
            sc.set_offsets(snap.phi_m_pts[:, :2])
            sc.set_array(snap.phi_m_pts[:, 2] * 1e3)
            ttl.set_text(f"{title}  |  t = {snap.t_s*1e3:.2f} ms")
            writer.grab_frame()
    plt.close(fig)
    print(f"[slice movie] wrote {out_path}")
