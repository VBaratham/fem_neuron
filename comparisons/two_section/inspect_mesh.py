"""Inspect the two-section mesh at the soma-axon junction.

Builds the mesh by re-running the branched mesher with the same spec,
then examines:
  1. ICS volume — total + cross-section at various y values
  2. Membrane surface — area, breakdown by section
  3. The actual interface where axon's ICS connects to soma's ICS
  4. Cross-section geometry at the soma-axon junction

Also produces a 3D scatter/wireframe rendering of the mesh.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dolfinx as dfx
from mpi4py import MPI

from fem_neuron.mesh.branched import (
    BranchedMeshSpec, cylinder_branched_to_xdmf, SectionPath,
    TAG_ICS, TAG_ECS, TAG_OUTER, TAG_MEMBRANE,
)
from fem_neuron.config import config

# Build the same spec as comparisons/two_section/scenario.py
config.mesh.primitive_shape = "polygonal_prism"
config.mesh.cross_section_n = 12
config.mesh.h_membrane_um = 1.5
config.mesh.h_outer_um = 30.0
config.mesh.grade_distance_um = 100.0
config.mesh.ecs_pad_um = 200.0

# Two cylinders matching scenario.py: fat soma along z, thin axon along y
soma_path = SectionPath(
    points_um=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]]),
    diameters_um=np.array([20.0, 20.0]),
)
axon_path = SectionPath(
    points_um=np.array([[0.0, 0.0, 10.0], [0.0, 500.0, 10.0]]),
    diameters_um=np.array([2.0, 2.0]),
)
spec = BranchedMeshSpec(
    sections=[soma_path, axon_path],
    ecs_pad_um=200.0,
    h_membrane_um=1.5,
    h_outer_um=30.0,
    grade_distance_um=100.0,
    per_section_tags=False,
)

work = Path("/tmp/two_section_inspect")
work.mkdir(exist_ok=True)
cylinder_branched_to_xdmf(spec, work / "branched")
# Read from the cached .msh directly (the build process cleans up the
# /tmp .msh after converting to XDMF).
from fem_neuron.mesh.branched import _mesh_cache_key
cache_key = _mesh_cache_key(spec)
msh_path = Path.home() / ".cache" / "fem_neuron" / "meshes" / f"{cache_key}.msh"
print(f"reading from {msh_path}")

from dolfinx.io import gmshio
mesh, cell_tags, facet_tags = gmshio.read_from_msh(
    str(msh_path), MPI.COMM_WORLD, gdim=3,
)
mesh.topology.create_connectivity(2, mesh.topology.dim)

print("=" * 60)
print("MESH INSPECTION: two_section (soma + 500 µm axon)")
print("=" * 60)

# Cell tags
ics_cells = cell_tags.indices[cell_tags.values == TAG_ICS]
ecs_cells = cell_tags.indices[cell_tags.values == TAG_ECS]
print(f"\nVolume cells:")
print(f"  ICS tets: {len(ics_cells)}")
print(f"  ECS tets: {len(ecs_cells)}")

# Get cell centroids
geom = mesh.geometry.x
conn = mesh.topology.connectivity(mesh.topology.dim, 0)


def cell_centroid(c):
    verts = conn.links(c)
    return geom[verts].mean(axis=0)


ics_centroids_um = np.array([cell_centroid(int(c)) for c in ics_cells])

# Cross-sections at various y (along axon length)
print(f"\nICS cross-section vs y (along axon, z fixed near axon axis):")
print(f"  y range:    {ics_centroids_um[:, 1].min():.1f} to {ics_centroids_um[:, 1].max():.1f} µm")
y_bins = [-25, 0, 5, 10, 15, 20, 50, 100, 200, 500]
for y0, y1 in zip(y_bins[:-1], y_bins[1:]):
    in_band = (
        (ics_centroids_um[:, 1] >= y0) & (ics_centroids_um[:, 1] < y1)
        & (np.abs(ics_centroids_um[:, 2] - 10.0) < 2.5)
        & (np.abs(ics_centroids_um[:, 0]) < 5.0)
    )
    print(f"  y ∈ [{y0:>4d}, {y1:>4d}) at z≈10±2.5, |x|<5:  {in_band.sum():>5d} ICS tets")

# Membrane facet locations
print(f"\nMembrane facets (tag=4):")
mem_facets = facet_tags.indices[facet_tags.values == TAG_MEMBRANE]
print(f"  count: {len(mem_facets)}")
mesh.topology.create_connectivity(mesh.topology.dim - 1, 0)
fconn = mesh.topology.connectivity(mesh.topology.dim - 1, 0)
mem_centroids_um = np.array([
    geom[fconn.links(int(f))].mean(axis=0) for f in mem_facets
])
print(f"  y range: {mem_centroids_um[:, 1].min():.1f} to {mem_centroids_um[:, 1].max():.1f} µm")
print(f"  z range: {mem_centroids_um[:, 2].min():.1f} to {mem_centroids_um[:, 2].max():.1f} µm")

# How many membrane facets are at axon's lateral surface vs soma's?
# Heuristic: axon membrane has y > 10, |x| ~ 1, |z-10| ~ 1
# Soma membrane has 0<z<20, sqrt(x²+y²)~10
axon_mem_mask = (
    (mem_centroids_um[:, 1] > 10)
    & (np.sqrt(mem_centroids_um[:, 0]**2 + (mem_centroids_um[:, 2]-10)**2) < 2.0)
)
soma_mem_mask = (
    (mem_centroids_um[:, 2] >= 0) & (mem_centroids_um[:, 2] <= 20)
    & (np.sqrt(mem_centroids_um[:, 0]**2 + mem_centroids_um[:, 1]**2) > 8.0)
    & ~axon_mem_mask
)
print(f"  classified as axon lateral: {axon_mem_mask.sum()}")
print(f"  classified as soma surface: {soma_mem_mask.sum()}")
print(f"  unclassified: {len(mem_facets) - axon_mem_mask.sum() - soma_mem_mask.sum()}")

# Junction inspection: ICS cells near y=10 (where axon exits soma)
print(f"\nJunction zone (y ∈ [-2, 12], focused on axon path):")
near_junction = (
    (ics_centroids_um[:, 1] > -2)
    & (ics_centroids_um[:, 1] < 12)
    & (np.abs(ics_centroids_um[:, 2] - 10.0) < 3.0)
    & (np.abs(ics_centroids_um[:, 0]) < 3.0)
)
print(f"  ICS tets in junction zone: {near_junction.sum()}")
print(f"  Their xy area (rough effective cross-section near y=10):")
for y_target in [0, 5, 10, 12, 15]:
    band = (
        (ics_centroids_um[:, 1] > y_target - 1)
        & (ics_centroids_um[:, 1] < y_target + 1)
    )
    if band.sum() > 0:
        xy_area_proxy = band.sum() * (1.5)**3 / 2.0  # rough tet vol → cross-section
        print(f"    y ≈ {y_target}:  {band.sum()} tets, ~{xy_area_proxy:.1f} µm³ in 2-µm slab")

# 2D plot: ICS centroid scatter, top-down (xy projection) and side (yz projection)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Top-down view (xy): focus on junction area
ax = axes[0, 0]
mask = ics_centroids_um[:, 1] < 30
ax.scatter(ics_centroids_um[mask, 0], ics_centroids_um[mask, 1],
           s=2, alpha=0.4, color="C0", label="ICS centroids")
mem_mask_close = mem_centroids_um[:, 1] < 30
ax.scatter(mem_centroids_um[mem_mask_close, 0], mem_centroids_um[mem_mask_close, 1],
           s=2, alpha=0.4, color="C3", label="membrane facets")
# Outlines
theta = np.linspace(0, 2*np.pi, 100)
ax.plot(10*np.cos(theta), 10*np.sin(theta), 'k--', alpha=0.5, label="soma outline (xy)")
ax.set_xlabel("x (µm)")
ax.set_ylabel("y (µm)")
ax.set_title("Top-down (xy) — junction area, y < 30")
ax.legend(fontsize=8)
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_xlim(-15, 15)
ax.set_ylim(-15, 30)

# Side view (yz): focus on junction area
ax = axes[0, 1]
ax.scatter(ics_centroids_um[mask, 1], ics_centroids_um[mask, 2],
           s=2, alpha=0.4, color="C0")
ax.scatter(mem_centroids_um[mem_mask_close, 1], mem_centroids_um[mem_mask_close, 2],
           s=2, alpha=0.4, color="C3")
# soma outline (yz at z=0..20, y=±10): rectangle
ax.plot([-10, 10, 10, -10, -10], [0, 0, 20, 20, 0], 'k--', alpha=0.5)
# axon outline (yz at y=0..500, z=10±1)
ax.plot([0, 30, 30, 0, 0], [9, 9, 11, 11, 9], 'k:', alpha=0.5)
ax.set_xlabel("y (µm)")
ax.set_ylabel("z (µm)")
ax.set_title("Side (yz) — soma vs axon, y < 30")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.set_xlim(-15, 30)
ax.set_ylim(-2, 22)

# Histogram of ICS y coords (junction area)
ax = axes[1, 0]
ax.hist(ics_centroids_um[mask, 1], bins=40, color="C0", alpha=0.7)
ax.axvline(10, color="k", linestyle="--", label="soma surface y=10")
ax.set_xlabel("y (µm)")
ax.set_ylabel("# ICS tets")
ax.set_title("ICS tet count vs y")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Membrane facet histogram
ax = axes[1, 1]
ax.hist(mem_centroids_um[:, 1], bins=40, color="C3", alpha=0.7, range=(-5, 50))
ax.axvline(10, color="k", linestyle="--", label="soma surface y=10")
ax.set_xlabel("y (µm)")
ax.set_ylabel("# membrane facets")
ax.set_title("Membrane facet count vs y (junction zone)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.suptitle("two_section mesh at soma-axon junction", fontweight="bold")
plt.tight_layout()
out = Path(__file__).parent / "junction_inspection.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"\nsaved {out}")
