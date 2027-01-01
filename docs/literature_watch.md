# Literature watch — fem_neuron

Monthly automated scan for new EMI / KNP-EMI / neuron-FEM literature and tooling. Most recent entries first.

---

## 2027-01-01 — January 2027 watch (window: 2026-12-01 → 2027-01-01)

*1 minor item. No new arXiv/bioRxiv papers found citing arXiv:2512.03224 or on 3D EMI/KNP-EMI neurons (searches returned only known work). Repo activity checked via public web pages (the `gh` API was not authorized for these repos). knp-emi-cgx, EMIx quiet; nEuronMI and Alpha_Mesh_Swc not checked successfully (partial).*

## 2026-12-15 — emimesh: separate_cells multiprocessing fix for platforms without fork

- **Type:** repo-activity
- **Source:** https://github.com/scientificcomputing/emimesh/commits/main
- **Authors / Maintainers:** Marius Causemann (Simula Research Laboratory)
- **Relevance:** Two small commits (df3bc23, 8cb28f7) make the `separate_cells` process pool use spawn where fork is unavailable (Windows), plus a regression test. Follow-up to the Nov 23 feature; no action needed in fem_neuron.

---

## 2026-12-01 — December 2026 watch (window: 2026-11-01 → 2026-12-01)

*2 items found. arXiv: Centofanti/Benedusi et al. multi-GPU EMI acceleration in FEniCSx (arXiv:2611.03181, Nov 2). Repo activity: emimesh adds `separate_cells` integer-programming feature for EM reconstructions (Nov 23), plus joint-surface speedup and topology-repair updates (Nov 7–8). knp-emi-cgx, EMIx, Alpha_Mesh_Swc, nEuronMI quiet.*

---

## 2026-11-23 — emimesh: separate_cells via integer programming (HiGHS)

- **Type:** repo-activity
- **Source:** https://github.com/scientificcomputing/emimesh/commit/3874eb0
- **Authors / Maintainers:** Marius Causemann (Simula Research Laboratory)
- **Relevance:** Adds a new `separate_cells` operation that removes remaining inter-cell contacts in multi-cell EM image segmentation after `separate_labels` runs — without disconnecting any cell piece and without creating new topological pinches. The algorithm casts each contact site as a small binary integer program solved with HiGHS: free voxels near the contact are either kept, converted to ECS, or reassigned, subject to separation, connectivity, and pinch-prevention constraints, with voxels-changed as the objective. Sites are solved in parallel across eight colour groups (deterministic, block-parallelisable). The example in the readme changes 11 voxels to separate a pair of touching fan-shaped neurites. This is specifically relevant to the EM-reconstruction path in emimesh, not directly to SWC-derived geometries — but it rounds out emimesh as the most complete option for mesh generation from segmented EM data, which may become fem_neuron's recommended multi-cell workflow once M3 (multi-section morphologies) lands.

---

## 2026-11-08 — emimesh: joint_surface O(n) speedup and cap guard

- **Type:** repo-activity
- **Source:** https://github.com/scientificcomputing/emimesh/commit/8eccf0e
- **Authors / Maintainers:** Marius Causemann (Simula Research Laboratory)
- **Relevance:** Two smaller changes merged in the `speedup-joint-surface` branch: (1) an `_compact` helper replaces `np.unique(..., return_inverse=True)` in `joint_surface` with an O(n) boolean-mask + flatnonzero remap, eliminating a sort-and-deduplicate step on the vertex index array; (2) a cap-guard ensures that cap faces on cut planes never fold. No benchmark numbers are given but the O(n) path removes the dominant bottleneck for large multi-block volumes. Minor improvement to emimesh performance; no action needed in fem_neuron.

---

## 2026-11-02 — Centofanti, Pachev, Steyer, Trotter, Benedusi: multi-GPU EMI in FEniCSx (arXiv:2611.03181)

- **Type:** preprint
- **Source:** https://arxiv.org/abs/2611.03181
- **Authors / Maintainers:** Edoardo Centofanti, Benjamin Pachev, Joshua Steyer, James D. Trotter, Pietro Benedusi (Simula / EPFL)
- **Relevance:** Extends cuDOLFINx — a GPU-enabled extension of DOLFINx — to assemble mixed-dimensional interface problems (specifically the EMI model) on GPUs, paired with GPU-resident Krylov solvers and AMG preconditioning. Benchmarked on 3D cardiac geometries with up to 8000 cells and 22M DOFs on a single NVIDIA GH200 node: assembly equivalent to ~2 CPU nodes (144-core) in strong scaling; solver faster than CPU at all tested scales on a realistic geometry. Code is open-source (no link given in the abstract). **Cardiac focus, not neural** — but Benedusi is a co-author of the scalable KNP-EMI SIAM SISC paper already in our prior art, and cuDOLFINx is a potential path for GPU-accelerating fem_neuron's FEM assembly and solve when problem sizes exceed what a single CPU node can handle. Suggests checking whether cuDOLFINx exposes the same `dolfinx` API so that our FEniCSx code could be run on GPU without code changes.

---

## 2026-11-01 — November 2026 watch (window: 2026-08-01 → 2026-11-01)

*0 new papers found. Repo activity: emimesh major overhaul (surface_nets, fill_handles, quadratic meshes, imagemesh migration); andreavs/neuro-electrodiffusion-viz adds realistic neuron geometries (new repo, not previously tracked); knp-emi-cgx, EMIx, Alpha_Mesh_Swc, nEuronMI quiet.*

---

## 2026-10-27 — emimesh: surface_nets, fill_handles, quadratic meshes, imagemesh migration

- **Type:** repo-activity
- **Source:** https://github.com/scientificcomputing/emimesh/commits/main
- **Authors / Maintainers:** Marius Causemann (Simula Research Laboratory)
- **Relevance:** Burst of ~35 commits from October 3–27, 2026 — the biggest single-month overhaul of emimesh to date. Four substantive changes: (1) **surface_nets** replaces the previous surface-extraction step, producing a cleaner multi-label surface that better separates cells from ECS; (2) **fill_handles** closes topological tunnels through cell membranes (morphological artifacts in EM segmentation that would create non-simply-connected intracellular domains — exactly the kind of defect that breaks the FEM solve); (3) **optional quadratic meshes** — setting `meshing: curved: true` promotes tetrahedra to 10-node elements and snaps nodes to the input surface, reducing mean surface distance from 3.4 nm to 1.0 nm and cell volume error from 7.5% to 1.9%; (4) **imagemesh migration** — the image-processing layer was moved into a new `imagemesh` package with a numba-based parallel resampler replacing dask. The output is still XDMF with a `label` array (1=ECS, 2…N=cells), read directly by FEniCSx. The quadratic-mesh feature is potentially useful for fem_neuron: curving could reduce the membrane-area/volume discrepancies that contribute to V_m mismatch in realistic morphologies.

---

## 2026-10-16 — andreavs/neuro-electrodiffusion-viz: realistic neuron and spiny-dendrite KNP-EMI meshes

- **Type:** repo-activity
- **Source:** https://github.com/andreavs/neuro-electrodiffusion-viz/issues/63 and PR #89
- **Authors / Maintainers:** Andreas V. Solbrå and contributors
- **Relevance:** New repo not previously tracked. Browser-based KNP-EMI visualization tool with its own Rust/WASM `ed-emi` / `ed-knp` solver. In October 2026, PR #89 added three gmsh-generated tetrahedral meshes for realistic neuron geometries: a stylised neuron (soma + apical/basal dendrites + axon; 30k tets), a spiny dendrite with five spines (15k tets), and a Hay 2011 L5b pyramidal cell (soma + proximal dendrites; 19k tets). Meshes are generated with gmsh 4.15.2 + OpenCASCADE via boolean union/fragment of tubes, balls, and ellipsoids — the same approach fem_neuron currently uses and that fails for realistic cells due to internal-interface artifacts. This project's gmsh scripts (`tools/meshes/generate.py`) are worth examining: they impose strict quality guards (mesh split detection, minimum tet quality 1e-3) and refine near the membrane, which may inform fixes to our mesher. The browser solver does not need to match NEURON cable physics, so this is not evidence that the gmsh-OCC approach solves fem_neuron's core problem — but the mesh-generation scripts are the most concretely reusable item from this run.

---

## 2026-08-01 — August 2026 watch (window: 2026-05-01 → 2026-08-01)

*2 papers found. Repo activity: emimesh one minor fix (May 26, _vtk import); knp-emi-cgx, EMIx, Alpha_Mesh_Swc, nEuronMI quiet.*

---

## 2026-08-24 — Gatti, Benedusi, Pezzuto: myelinated-axon EMI/KNP-EMI (DD28 Springer, forthcoming)

- **Type:** book-chapter (forthcoming — due August 24, 2026)
- **Source:** https://link.springer.com/book/9783032269454 (Lecture Notes in Computational Science and Engineering, ISBN 978-3-032-26945-4)
- **Authors / Maintainers:** Alessandro Gatti, Pietro Benedusi, Simone Pezzuto
- **Relevance:** Chapter in the DD28 (28th International Conference on Domain Decomposition Methods, KAUST 2024) Springer proceedings, not yet shipped as of this run. Uses both the EMI framework and the KNP-EMI extension to simulate action-potential propagation in 3D myelinated and unmyelinated axon bundles at the cellular level, with finite element discretization and tailored iterative solvers. Benedusi is the same author as the SIAM SISC scalable-solver paper already in our prior art; Pezzuto brings cardiac-EMI expertise (cross-pollination). The myelinated-axon geometry and ephaptic coupling results are a direct validation target for fem_neuron once multi-section morphologies are supported (M3). Watch for arXiv companion paper — none posted as of this run.

---

## 2026-05-29 — Masri, Kirk, Hauge, Kuchta: DG method for EMI (IMA J. Num. Analysis)

- **Type:** paper
- **Source:** https://doi.org/10.1093/imanum/drag012 (preprint: https://arxiv.org/abs/2411.02646)
- **Authors / Maintainers:** Rami Masri, Keegan L. A. Kirk, Eirill Hauge, Miroslav Kuchta
- **Relevance:** Published online May 29, 2026 in IMA Journal of Numerical Analysis. Formulates and fully analyses interior-penalty discontinuous Galerkin (IP-DG) methods for the time-dependent EMI cell-by-cell model, including optimal a-priori error estimates in energy and L² norms. Kuchta (Simula) is the same author as the CutFEM-EMI paper in our prior art. The DG approach delivers local conservation, which matters for long-time simulations where CG can drift in ion mass balance. Not an immediate replacement for our cgx CG formulation, but if fem_neuron encounters conservation issues in KNP-EMI simulations this paper provides the theoretical grounding and convergence rates for a future DG upgrade path. The IP-DG interface treatment (bilinear form on Γ coupling u_i, u_e through the capacitive BC) may also be reusable for our mixed-dimensional interface assembly in FEniCSx.

---

## 2026-05-01 — May 2026 watch (window: 2025-12-01 → 2026-05-01)

*First run; start date set to 2025-12-01 per protocol.*

---

## 2026-04-03 — Alpha_Mesh_Swc: 0-indexed SWC support and reorder fix

- **Type:** repo-activity
- **Source:** https://github.com/SpinDoctorMRI/Alpha_Mesh_Swc/commits/main
- **Authors / Maintainers:** SpinDoctorMRI group
- **Relevance:** Two commits landed on April 3, 2026: `feat: include swc files with index starting at 0` and `fix: improve reorder swc`. The first is directly relevant — NeuroMorpho SWC exports are supposed to be 1-indexed but some files start at 0; our SWC parser should be audited against the same edge case. The reorder fix may also expose gaps in fem_neuron's tree-builder if we share the same SWC traversal assumptions.

---

## 2026-02-02 — scientificcomputing/emimesh: module refactor + test suite

- **Type:** repo-activity
- **Source:** https://github.com/scientificcomputing/emimesh
- **Authors / Maintainers:** Jørgen S. Dokken, Marius Causemann (Simula Research Laboratory)
- **Relevance:** Two PRs merged Feb 2, 2026. PR #6 refactored the codebase from a monolithic script into a proper Python package (`emimesh`), made `webknossos` an optional dependency, and fixed CLI naming. PR #7 added a test suite with CI. The tool is now more importable and testable as a library. Worth evaluating `emimesh` as an alternative mesh pipeline for SWC-derived geometries alongside our custom gmsh-OCC path: its interface to FEniCSx is designed by the same Simula group that wrote knp-emi-cgx and it may handle multi-component ICS differently than our current approach.

---

## 2026-01-21 — hherlyng/knp-emi-cgx: iterative solver stabilisation, glia flag, nullspace

- **Type:** repo-activity
- **Source:** https://github.com/hherlyng/knp-emi-cgx/commits/main
- **Authors / Maintainers:** Halvor Herlyng (Simula Research Laboratory)
- **Relevance:** Burst of commits from Nov 2025 through Jan 21, 2026 on our primary vendored dependency. Substantive changes: (1) abstract ODE class refactor + `solver init` refactor; (2) nullspace method implementation for iterative KSP (removes the need for a Dirichlet pin when the system has a nullspace from pure Neumann BCs); (3) glia flag enabling glia-cell modeling; (4) option to `pin phi_e` variable; (5) conda lock file for reproducible environments; (6) default ksp_rtol set to 1e-9. Items (2) and (6) are directly relevant to M4.5 (iterative solver warm-start, KSP config). We should re-sync our vendor copy against these commits — particularly the nullspace and ODE-class changes, which may conflict with our cgx patches.

---

## 2025-11-xx — Benedusi, Ellingsrud, Herlyng, Rognes: scalable KNP-EMI solvers (SIAM SISC)

- **Type:** paper
- **Source:** https://epubs.siam.org/doi/10.1137/24M1644717 (preprint: https://arxiv.org/abs/2403.04491)
- **Authors / Maintainers:** Pietro Benedusi, Ada J. Ellingsrud, Halvor Herlyng, Marie E. Rognes
- **Relevance:** SIAM Journal on Scientific Computing publication (DOI 10.1137/24M1644717) of the March 2024 arXiv preprint. Published approximately November 2025 — technically one month before this watch window, included here because it did not appear in any earlier watch. The paper designs an implicit-explicit time discretization + mixed FEM + algebraic multigrid block-diagonal GMRES preconditioner for the full KNP-EMI system, demonstrated at 10⁸ DOFs on 256 cores. This is the state-of-the-art scalable solver for our physics model and the primary paper to read before implementing M4.5 iterative-solver improvements in fem_neuron. The preconditioner structure (block-diagonal on the ion-concentration/potential split) is directly adoptable through cgx's KSP configuration layer.

---

## 2025-11-xx — Ellingsrud, Benedusi, Kuchta: DG splitting solver for Nernst-Planck (SIAM SISC)

- **Type:** paper
- **Source:** https://epubs.siam.org/doi/10.1137/24M1653367 (preprint: https://arxiv.org/abs/2404.08320)
- **Authors / Maintainers:** Ada J. Ellingsrud, Pietro Benedusi, Miroslav Kuchta
- **Relevance:** SIAM publication (DOI 10.1137/24M1653367) of the April 2024 arXiv preprint. Develops an operator-splitting + discontinuous Galerkin approach for the electroneutral Nernst-Planck / KNP-EMI equations, targeting a multiplier-free interface coupling that avoids the Lagrange-multiplier saddle point. Exact SIAM publication date not confirmed but likely late 2025. Less directly actionable than the Benedusi scalable-solver paper, but relevant if cgx's continuous-Galerkin formulation runs into conservation issues at long simulation times — the DG approach has better local conservation properties and could be a future fallback.

---

*Items already in PROJECT_PLAN.md prior-art section and not re-reported: Herlyng et al. arXiv:2512.03224; Jæger & Tveito 2026 (Frontiers); Benedusi CutFEM arXiv:2306.03001; nEuronMI; Alpha_Mesh_Swc original paper (HAL-04913819). No new papers with confirmed post-2025-12-01 arXiv / bioRxiv submission dates were found in this window — the dominant activity is SIAM publication of 2024 preprints and repo maintenance.*
