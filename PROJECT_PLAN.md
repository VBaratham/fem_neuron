# fem_neuron — Project Plan

A Python library that is a drop-in replacement for [NEURON](https://neuron.yale.edu/), solving a 3D finite element model on a mesh derived from the cell morphology, instead of the 1D cable equation that NEURON uses on a connected tree of cylinders.

```python
# Goal: this works unchanged.
from fem_neuron import h        # ← only line that changes
soma = h.Section(name="soma")
soma.insert("hh")
...
h.finitialize(-65)
h.continuerun(50)
```

## Motivation

The primary scientific motivation is **realistic simulation of extracellular potentials**. NEURON's cable equation gives intracellular V(x,t) along a 1D tree, and the standard practice for V_e is the **line-source approximation (LSA)**: treat each compartment's transmembrane current as a uniform line source in an infinite homogeneous medium and integrate analytically. That approach is fine for far-field LFP but breaks down close to the membrane (e.g. for nearby microelectrode arrays or detailed local field models). A 3D FEM treatment of the full EMI (Extracellular/Membrane/Intracellular) system gives us a self-consistent intra- and extracellular potential everywhere in the volume.

## Architectural decisions

| Decision | Choice | Notes |
| --- | --- | --- |
| Physics model | **KNP-EMI** (Kirchhoff–Nernst–Planck + EMI) for all milestones | Drift-diffusion concentration fields per ion in both domains, on top of EMI's two-domain Poisson. Heavier than pure EMI but needed for Ca-dependent channels (KCa, SK, BK), long sims where reversal potentials drift, and dense-MEA regimes where extracellular K⁺ accumulation matters. We initially planned EMI for M1–M2; cgx's EMI module turned out broken upstream (missing `setup_constants`/`setup_source_terms`, hardcoded ionic-model whitelist, broken `setup_mms` import). KNP-EMI runs cleanly so we use it throughout. |
| FEM library | **FEniCSx** (`dolfinx`) | Active development; legacy FEniCS is EOL. Pinned to Python 3.11 + dolfinx 0.9 + multiphenicsx 0.3.9 due to a nanobind binding bug at 0.4.dev1 / Python 3.12+. |
| Solver core | **Vendored `hherlyng/knp-emi-cgx`** under `src/fem_neuron/_vendor/cgx/` | MIT-licensed; clean `IonicModel._eval(ion_idx)` ABC is the seam we plug NEURON-style mechanisms into. Mesh tag convention: `1=ICS, 2=ECS, 3=outer, 4=membrane`. |
| Morphology format | **SWC + HOC** | SWC parser at M4. HOC ingest at M6.5 via a NEURON subprocess (since `from neuron import h` initializes MPI in ways that conflict with our mpi4py + dolfinx + cgx lifecycle — see `feedback_neuron_mpiexec_hang`). |
| Mesh generation | **`gmsh-python`** (graded ECS, branched morphologies); **Alpha_Mesh_Swc** as an optional external CLI for SWC→msh | AMS is GPL-3.0 — depend on as external tool, not vendored. |
| NMODL handling | **AST codegen** via BBP `nmodl` package | Walk AST with `SympySolverVisitor` + `SympyConductanceVisitor` + `KineticBlockVisitor`; emit `IonicModel` subclass. Console script `fem_nrnivmodl` wraps codegen + `nrnivmodl`. VERBATIM blocks are intentionally NotImplementedError. |
| Time stepping | Implicit FEM linear solve, operator-split explicit ODE update on the membrane | Mirrors NEURON's staggered scheme. Rush–Larsen for gating in cgx-builtin HH; forward Euler in our codegen path. |
| API surface | **Build minimum viable to run benchmarks** | Track unimplemented surface in this doc. Avoid corner-painting. |
| User-facing modeling decisions | **Configurable via `fem_neuron.config` + per-section `sec.fem.<option>`** (M4.7) | Decisions reasonable researchers disagree on (mesh primitive count, h_membrane, sub-mesh-section merge threshold, ICS bridging threshold, KSP rtol, ODE substeps, …) flow through a single config surface — not hardcoded. Catalog in `docs/configuration.md`. |

## Prior art

A research pass found no project matching the spec (`from fem_neuron import h` style drop-in, EMI on SWC-derived meshes for realistic V_e). Closest prior art:

- **`MiroK/nEuronMI`** — FEM EMI simulator (legacy FEniCS), parametric/idealized geometries only, no SWC, no NEURON API. Ancestor of Buccino et al. 2019 *J. Neural Engineering* probe-effect paper.
- **`scientificcomputing/EMIx`** — meta-repo of four EMI implementations:
  - `pietrobe/EMIx` — pure EMI, legacy FEniCS
  - `hherlyng/knp-emi-cgx` — KNP-EMI in FEniCSx; **our chosen physics core**. Recent application: Herlyng et al. (2025), *Modeling and simulation of electrodiffusion in dense reconstructions of cerebral tissue*, [arXiv:2512.03224](https://arxiv.org/abs/2512.03224).
  - `adajel/KNP-EMI-DG` — DG, legacy FEniCS
  - Benedusi CutFEM (arXiv 2306.03001) — pure EMI, FEniCSx
- **`Alpha_Mesh_Swc`** (HAL-04913819, *Briefings in Bioinformatics* 2025) — SWC → tetrahedral mesh, tested on 1,000 NeuroMorpho cells. GPL-3.0.
- **Jæger et al. 2026** (*Front. Comput. Neurosci.*) — most recent EMI-on-neurons paper. MFEM (C++), idealized morphologies only.
- **Tveito/Mardal/Rognes 2021 textbook** — *Modeling Excitable Tissue: The EMI Framework* — canonical reference.

Adjacent (NOT EMI):
- **Line-source approximation (LSA)** — the standard practice we're trying to improve on. Computed in-house (`_validation/line_source.py`).
- **BMTK ComsolMod** / **PyFibers** / **PNPy** — one-way coupling: precomputed FEM field → NEURON axons. Not self-consistent.
- **NEURON `rxd.extracellular`** — coarse-grained reaction-diffusion grid, macroscopic.

## Validation hierarchy

Every tier compares **two axes**:

1. **V_m vs. NEURON (or analytic where available)** — confirms the FEM reproduces the cable solution where the cable equation is accurate.
2. **V_e vs. LSA** — apply LSA to per-segment transmembrane currents from NEURON and from FEM, compare against the FEM-direct V_e at the same probe positions. The FEM-vs-LSA gap is the headline diagnostic of this project.

Tiers 0–8:

| Tier | Test | V_m baseline | V_e baseline (LSA) | Notes |
| --- | --- | --- | --- | --- |
| 0 | Passive cylinder, single segment, current step | analytic cable + NEURON | LSA on equivalent NEURON sim | sanity check; FEM and LSA should agree closely in the far-field |
| 1 | Passive cylinder, spatially extended | analytic Rall + NEURON | LSA | first chance to see near-membrane V_e divergence |
| 2 | Single-compartment HH (sphere) | NEURON | LSA | spike-driven V_e — point/line-source assumption is borderline for a sphere |
| 3 | Branched passive Y-junction | analytic Rall + NEURON | LSA | current-division effects on V_e at branchpoints |
| 4 | Branched HH | NEURON | LSA | propagation effects on V_e |
| 5 | **Mainen & Sejnowski 1996** L4/L5 reconstruction (Na/K/Ca/KCa/Ih) | NEURON | LSA | first realistic morphology + active channels |
| 6 | **Hay et al. 2011** L5 PC (BBP-style channels) | NEURON | LSA | dendritic Ca spikes, BAC firing, EAP shape |
| 7 | **Blue Brain L5 PC** from BBP portal | NEURON via BluePyOpt | LSA | full firing repertoire |
| 8 | Two-cell ephaptic / probe-coupled | nEuronMI / Buccino 2019 | LSA (cannot see probe geometry) | V_e at MEA electrodes; LSA *cannot* see the probe — this is where the approximation breaks |

**Quantitative metrics** (standard in the EMI/LFP literature, e.g. Buccino 2019, Jæger 2026):
- V_m(t) RMSE at soma and distal dendrite, per tier
- **V_e RMSE between FEM and LSA** at standard MEA electrode positions, per tier — the headline plot
- Spike-time precision (jitter, Δt of first spike)
- Conduction velocity along axon
- EAP waveform cosine similarity, peak-amplitude ratio, MEA footprint spread (tier 5+)

## Milestones

**Goal of "drop-in" replacement:** support the NEURON Python API broadly enough that real published models — including HOC-based ones, with arbitrary NMODL channels and synaptic networks — can swap `from neuron import h` to `from fem_neuron import h` with at most a thin compatibility-layer port.

### Done

- **M0 — scaffolding.** ✅ Package layout, env, smoke tests; cgx vendored; `multiphenicsx`×`dolfinx 0.10` blocker resolved.
- **M1 — passive cylinder.** ✅ End-to-end FEM stack on a 200-µm cylinder; V_m matches analytic + NEURON. cgx Dirichlet-BC bug discovered and fixed along the way (concentration pins at the outer wall were corrupting phi_e on small boxes).
- **M2 — `h` shim, minimal.** ✅ `h.Section`, `Section.insert("pas"|"hh")`, `Segment.pas/hh`, `IClamp`, `Vector.record(seg._ref_v|h._ref_t)`, `finitialize`, `continuerun`. Acceptance test confirms 0.0000 mV equivalence with the direct API.
- **M3 — HH single compartment.** ✅ AP peak/AHP match NEURON to 2-3 mV when reversal potentials are aligned; cgx Rush–Larsen + 25 ODE substeps per PDE step.
- **M3.5 — Graded ECS mesh + V_e validation.** ✅ `cylinder_graded` (gmsh OCC + Distance/Threshold size field). With mm-scale boxes, FEM-direct V_e tracks LSA(NEURON) and LSA(FEM) within 5-20% across r=6 µm to r=900 µm. After fixing an `i_membrane` units bug (per-segment current is in nA when `cvode.use_fast_imem(1)`, NOT mA/cm²), LSA(NEU) vs LSA(FEM) agreed to 5-7% — i.e. NEURON and FEM produce essentially the same membrane currents on M1, contrary to earlier "real KNP-EMI vs cable physics gap" claims (those were numerical, not physics).
- **M4 — branched passive + SWC ingest.** ✅ All five stages: SWC parser + tree builder, `Section.connect()` topology, branched gmsh-OCC mesher (`fem_neuron.mesh.branched`), end-to-end `continuerun` routing for branched cells, `Import3d_*` HOC-compat wrappers (`Import3d_SWC_read`, `Import3d_GUI`, `Import3d_Neurolucida3` — last raises NotImplementedError pointing at SWC). Y-junction symmetry holds to <0.1 mV. **Open M4-followup:** Y-junction V_m vs NEURON has a residual ~13 mV bias at M3.5-grade settings, traced to gmsh OCC `fragment(box, fused_cylinders)` producing worse tet quality at branch points than the simpler cylinder_graded path; body-fitted / cut-FEM rewrite at M4.5 is the realistic fix.

### In progress

- **M4.5 — Performance pass.** Iterative solver, MPI parallelism, body-fitted meshes for branched morphologies. Required before M5+ (realistic morphologies have 10M+ DOFs; naive direct solver scales as O(n^1.5)). Status: KSP rtol stays at cgx default 1e-8 (relaxation gives 70+ mV V_m drift with no speedup — see `feedback_no_rtol_relaxation`); MPI + warm-start + LHS-stride re-test pending. See "Performance parity" entry below for the cost analysis and stacked optimization roadmap.

- **M4.6 — Mesh robustness on real reconstructions.** ✅ **M&S j7 mesh build unblocked (2026-04-28).** Configurable switches in `fem_neuron.config.mesh.*` cover the path: `primitive_shape="polygonal_prism"` replaces round primitives with N-gon prisms (non-periodic flat lateral surface, sidesteps the "Impossible to mesh periodic surface" failure); `simplify_pt3d_polyline=True` collapses each section's polyline to first+last (drops 1502 segments → 87); `cross_section_n=8` and `h_membrane_um=3.0` keep the mesh tractable. Two-stage fuse (intra-section pre-fuse, then global) addresses OCC's `fuse` cost on hundreds of solids. End-to-end mesh build on j7 takes ~5 min wall clock for 173K tets.
  - **Adjacent (still open): bridge close disconnected ICS components.** Switch implemented (`disconnected_ics_max_bridge_um`) and unit-tested; not yet exercised on j7 since multi-component ICS is accepted today and j7 produces only 2 components.
  - **Future swept_polygonal_prism mode** (smoother handling of curving sections via per-pt3d polygons sharing orientation) is enum-reserved in the config but currently falls through to per-segment polygonal_prism.

- **M4.7 — Configurable modeling levers.** ✅ **Framework built (2026-04-28).** `fem_neuron.config` nested dataclass with five sub-namespaces (mesh / codegen / solver / bio / compare); typo guard + valid-value enforcement; `snapshot()` returns reproducibility-grade dict (auto-embedded in `result.extra["config_snapshot"]`); `show_options()` discoverability helper; `api_version` for forward-compat. Per-field `_HELP` table is the single source of truth for `tools/gen_config_doc.py` which regenerates the option table in `docs/configuration.md`. Existing hardcoded knobs (h_threshold, mesh sizing, ksp_rtol) wired through. Per-section overrides (`sec.fem.<option>`) deferred — not yet needed for any open workflow.
  - 21 tests pass; option set documented at `docs/configuration.md`.
  - Will keep adding switches as new modeling decisions surface during M5/M6 work.

- **M5 — Mainen & Sejnowski end-to-end.** **First successful FEM step on j7 (2026-04-28).** `cells/j7.hoc` (L4-stellate, 93 sections) loads through `h.load_file()`, builds a 173K-tet mesh with the M4.6 polygonal-prism + simplify-pt3d switches, sets up the FEM problem with all 6 codegen-emitted M&S channels (na/kv/km/ca/cad/kca) registered per-section, and completes one `h.run()` step in ~10 min wall clock. Demonstrates the full architectural chain from HOC ingest through codegen-emitted IonicModels through the FEM solve.
  - Mechanism codegen: ✅ all 6 channels compile cleanly through the M6 pipeline; INITIAL-block parameter plumbing fix landed during M5 work so codegen-emitted `_init` correctly references NMODL PARAMETERs by bare name.
  - HOC ingest: ✅ done.
  - Per-section heterogeneity: ✅ done.
  - Mesh robustness on j7: ✅ done via M4.6 switches.
  - **Next:** lift `tstop` from 0.025 ms (one step) to physiological values (e.g. 50 ms covering an AP, eventually 1000 ms for the published M&S protocol), compare V_m at soma(0.5) vs NEURON. Per-step cost ~10s suggests 50 ms = ~5 hours wall clock; M4.5 perf work (warm-start, MPI, LHS reuse) likely needed before full validation.

- **M6 — Arbitrary NMODL.** **Architectural pipeline ✅ shipped.** BBP `nmodl` AST → `SympySolverVisitor` + `SympyConductanceVisitor` + `KineticBlockVisitor` → emit IonicModel subclass; `fem_nrnivmodl` console script wraps codegen + `nrnivmodl` side-by-side; auto-discovery tolerates partially-broken codegen output. Cross-mechanism ion plumbing routes shared variables (`p._ica`, `p._cai`, `p._eca`, …) so KCa can read [Ca]_i set by Ca channels. Coverage as shipped: DERIVATIVE blocks (cnexp + Sympy-symbolic), BREAKPOINT conductance/reversal pattern, KINETIC blocks (Sympy-symbolic). VERBATIM { … C code … } blocks are intentionally NotImplementedError (see `project_m6_verbatim_limitation`). POINT_PROCESS deferred to M7.

- **M6.5 — HOC adopt + drop-in coverage.** Architectural pieces ✅ landed: HOC subprocess parser, `h.run()` (NEURON's stdrun.hoc wrapper), multi-mechanism per section in FEM dispatch, variable-diameter sections via `addCone`, per-section parameter overrides, per-section mechanism heterogeneity, `fem_nrnivmodl` console script, multi-component ICS support, sub-mesh-resolution merge-into-parent, gmsh repair flags (`OCCSewFaces` / `OCCFix*` / `Mesh.RandomFactor`), per-tag C_M via cgx `KNPEMIx_problem` variational-form refactor (`set_C_M_per_tag`, `_C_M_for(gamma_tag)`) — proper plumbing through the existing `dS(gamma_tag)` integration, not a paper-over. **Remaining:** tighten coverage as more M&S-class HOC scripts pass; cover Hay 2011 / BBP cell templates as benchmarks once M5 closes.

### Future

- **M7 — Synapses (ExpSyn, NetStim, NetCon).** Event-driven point processes; small event queue on the timestep grid; synaptic conductance via a new `IonicModel` subclass. Unlocks 2-cell and small-network simulations (the realistic upper bound for what 3D EMI can compute).

- **M8 — Blue Brain single-cell validation.** Take a published Hay/BBP cell (HOC + NMODL + morphology), port via M6/M6.5, compare V_m + V_e against NEURON.

- **M9 — Further performance.** KNP-EMI-specific preconditioner tuning; IMEX time stepping; GPU offload via PETSc.

### Out of scope for v1

- **Full HOC interpreter.** A small-language-runtime project (dynamic typing, templates, file I/O, GUI bindings). Not doing this. Workaround: HOC ingest via NEURON subprocess (M6.5) walks `h.allsec()` + `psection()` after the user's HOC has been loaded into real NEURON and rebuilds the cell as our `_Section` objects.
- **Full network simulation.** ParallelContext / 100s+ of cells coupled via NetCon. Out of scope on compute alone — see perf discussion. Small networks (2-10 cells) at M7+; large networks stay in NEURON.
- **GUI / `h.PlotShape`.** Out of scope, probably forever.
- **CVODE / variable timestep.** FEM linear solve dominates; defer.
- **Bit-for-bit RNG matching** with NEURON's random streams. Won't happen for stochastic models.

## Future work / known gaps

Tracked here so we don't lose them:

- **API completeness.** Initial `h` shim is intentionally minimal. Tracked unimplemented: `SEClamp`, `APCount`, `Vector` arithmetic, `cvode` (likely never), `ParallelContext` (M9 perf).
- **Morphology formats.** SWC + HOC at M4/M6.5. Add later: `.asc` (Neurolucida) — straightforward Python parser; NeuroMorpho.org loaders — wrap a downloader.
- **Mesh quality at branch points** — see M4.5 body-fitted rewrite item under "in progress" milestones.
- **Extracellular boundary conditions.** Initially: large bounding box with grounded outer faces. Later: more realistic options (open boundary, recording electrode geometries).
- **Performance parity with NEURON for cable-equation use cases.** Won't happen; FEM is fundamentally more expensive. NEURON solves a tridiagonal cable system (~100 unknowns per timestep); we solve a sparse 3D KNP-EMI system (~2M DOFs per timestep on the M1 cylinder at `n_lateral=20`). Naive implementation runs ~600× slower than NEURON at `n_lateral=10` and ~3000× slower at `n_lateral=20`. The point of this project is the extracellular field, not speed.

  **Realistic scope, given that ceiling:**
  - Single-cell EMI with detailed morphology: minutes to hours per run on a workstation. Tractable.
  - Multi-cell EMI (10s of cells): hours to days on an HPC cluster. Bleeding edge.
  - Network simulation (1000s of cells): not realistic with full 3D EMI today; NEURON-plus-LSA territory.

  **Optimizations available, stackable:**
  - **Iterative solver instead of MUMPS direct.** ~3-10× at our scale, much more at larger scale. cgx supports this; we hardcode `direct: True` for the M1 demo.
  - **MPI parallelism.** dolfinx is MPI-native end-to-end. ~8-12× on a 16-core workstation, near-linear to ~100 cores for our size.
  - **Drop concentration tracking (pure EMI vs KNP-EMI).** 3× fewer DOFs, no Nernst-Planck nonlinearity, much smaller matrix. Biggest single win — fixing or rewriting cgx's broken EMI module is the path. Worth doing for benchmark scenarios where concentrations are static.
  - **Mesh grading.** Far-from-cell ECS doesn't need fine cells. ~5-10× cell-count reduction.
  - **Better time-stepping.** IMEX schemes, larger dt with operator splitting. ~2-3×.

  Stacked: roughly 100-1000× over today's naive implementation — single-cell goes from "overnight" to "minutes on a workstation"; small networks fit on a cluster.

- **Realistic workflow we're designing for:**
  1. Use FEM for ground-truth simulations of small benchmark scenarios where V_e accuracy matters (near-field MEA, ephaptic coupling, dense morphologies).
  2. Compare against LSA at every milestone — the headline diagnostic.
  3. Use FEM to *calibrate* faster approximations (LSA, hybrid schemes) for production-scale simulations.
  4. Don't try to run FEM on 10,000-cell networks; accept that as outside scope.

## Progress log

- **2026-04-25** — Project kickoff. KNP-EMI chosen over EMI (cgx's EMI module has multiple upstream bugs). cgx vendored under `_vendor/cgx/`; `multiphenicsx`×`dolfinx 0.10` blocker resolved by pinning Python 3.11 + dolfinx 0.9 + multiphenicsx 0.3.9. Repo at https://github.com/VBaratham/fem_neuron (private). Monthly literature-watch routine wired up.
- **2026-04-25** — 🎉 **M1 passive-relaxation passes** end-to-end on a 200-µm × 4-µm cylinder; FEM stack, mesh tags, KNP-EMI solver, our `PassiveLeak` ionic model all validated. IClamp wired up via bulk source after diagnosing a `dirichlet_bcs=False` nullspace projection that was eating the constant component (fix: `dirichlet_bcs=True` pinning phi_e=0 on the outer ECS wall).
- **2026-04-26** — 🎉 **M2 h-shim end-to-end equivalence** (V_m matches direct API to 0.0000 mV via `tests/test_h_shim_equivalence.py`).
- **2026-04-26** — 🎉 **M3 HH single compartment passes.** AP peak/AHP match NEURON to 2-3 mV; closes the M1/M2/M3 cable-equation stack.
- **2026-04-26** — Line-source approximation (LSA) infrastructure landed (`_validation/line_source.py`); FEM-direct V_e + LSA(NEURON i_mem) + LSA(FEM i_mem) all overlaid for V_e validation. Postprocessing only — does NOT re-run through LFPy or any other tool (see `feedback_no_duplicate_sims`).
- **2026-04-26 (evening)** — 🎉 **M3.5 closed.** Graded gmsh-OCC ECS mesh (`cylinder_graded`, Distance+Threshold size field, mm-scale boxes) + cgx Dirichlet-BC bug fix (concentration pins at the outer wall corrupted phi_e). FEM-direct V_e tracks LSA within 10-20% across r=6 µm to r=900 µm. After fixing an `i_membrane` units bug (per-segment current is in nA when `cvode.use_fast_imem(1)`, NOT mA/cm²), LSA(NEU) and LSA(FEM) agree to 5-7% — i.e. NEURON and FEM produce essentially the same membrane currents. Earlier "real KNP-EMI vs cable physics gap" claims overturned: most of the M1 V_m gap was numerical, not physics.
- **2026-04-27** — 🎉 **M4 done** (stages 1-5: SWC parser, `Section.connect` topology, branched gmsh OCC mesher, end-to-end `continuerun` routing for branched cells, `Import3d_*` HOC-compat wrappers).
- **2026-04-27 (later)** — M4 Y-junction V_m vs NEURON: ~13 mV residual after M3.5-grade settings, traced to gmsh OCC `fragment(box, fused_cylinders)` producing measurably worse tet quality at branch points than the simpler `cylinder_graded` path. V_e validation passes (FEM/LSA = 0.96-0.99). Body-fitted mesher at M4.5 is the realistic fix; tracked as M4-followup.
- **2026-04-27** — Slice-movie infrastructure (`_validation/slice_movie.py`): per-timestep MP4s of V_m (membrane DOFs) + V_e (heatmap on a 2D slice). Plumbed through cylinder_compare and branched_compare. Three example drivers shipped.
- **2026-04-27** — **M5/M6 codegen pipeline shipped.** BBP `nmodl` AST → `SympySolverVisitor` + `SympyConductanceVisitor` + `KineticBlockVisitor` → IonicModel-subclass emitter. `fem_nrnivmodl` console script wraps codegen + nrnivmodl. 5 of 6 Mainen-Sejnowski channels compile cleanly; the 6th (cad — Ca buffering) compiles after fixing prime-notation `ca' = …` → forward Euler in the translator. Cross-mechanism ion plumbing routes shared variables (`p._ica`, `p._cai`, `p._eca`, …) so KCa can read [Ca]_i set by Ca channels.
- **2026-04-27** — **M6.5 architectural pieces shipped.** HOC ingest via NEURON subprocess (`_validation/hoc_subprocess.py`; avoids the MPI-init-vs-mpi4py conflict from `feedback_neuron_mpiexec_hang`). `h.run()` wrapper. Multi-mechanism per section in FEM dispatch. Variable-diameter (tapered) sections via gmsh `addCone`. Per-section parameter overrides + per-section mechanism heterogeneity. Auto-discovery of compiled mechanisms tolerates broken codegen output. Per-section `cm` via a cgx KNPEMIx_problem variational-form refactor (`set_C_M_per_tag`, `_C_M_for(gamma_tag)`) — proper plumbing through the existing `dS(gamma_tag)` integration, not a paper-over.
- **2026-04-27** — **M&S j7 reaches the gmsh mesher.** End-to-end ingest of `cells/j7.hoc` populates pt3d (via `h.define_shape()` for L+diam-only sections), classifies per-section gamma_tags, dispatches mechanisms, gets the geometry to gmsh. Blocker: gmsh OCC raises **"Impossible to mesh periodic surface"** at angled axon-dendrite junctions; investigated `Mesh.RandomFactor`, `OCCSewFaces` / `OCCFix*` repair flags, `Mesh.Algorithm3D = HXT` — none unblock j7. Tracked as M4.6 with polygonal-prism replacement of round primitives as the resolution path.
- **2026-04-27** — Adjacent M6.5 robustness work: `b403cfc` multi-component ICS support (gmsh `fuse` returns multiple solids on real cells; we accept all post-fragment 3D outputs as ICS sub-volumes except the largest, which is ECS), `db4df65` merge-into-parent for sub-mesh-resolution sections (terminal pt3d appended to kept ancestor's polyline), `afb01c6` `Mesh.RandomFactor=1e-5` for "Identical points in triangulation" cases.
- **2026-04-27** — **Configuration design doc shipped** (`docs/configuration.md`, commit `783449a`). Catalogs every configurable modeling decision (mesh primitive count, h_membrane, sub-mesh threshold, ICS bridging threshold, ODE substeps, KSP rtol, codegen knobs, NEURON-comparison knobs). Proposes a `fem_neuron.config` nested dataclass + per-section `sec.fem.<option>` override + validation layer. Promoted to milestone M4.7 for implementation.
- **2026-04-28** — 🎉 **M4.7 framework + M4.6 mesh robustness shipped; first M&S j7 end-to-end FEM step.** `fem_neuron.config` skeleton with 5 sub-namespaces, typo guard, valid-value enforcement, JSON snapshot for reproducibility, `show_options()` discoverability, `tools/gen_config_doc.py` auto-doc. Existing knobs wired through (mesh sizing, ksp_rtol, sub-mesh threshold). New M4.6 switches: `primitive_shape={cylinder_cone, polygonal_prism, swept_polygonal_prism}`, `cross_section_n`, `disconnected_ics_max_bridge_um`, `simplify_pt3d_polyline`. Two-stage fuse (intra-section, then global) + extrude-based polygonal prisms make the polygonal_prism path tractable on real cells. **End-to-end on M&S j7** with `polygonal_prism + N=8 + h_membrane=3.0 + simplify_pt3d`: 87 sections → 173K tets in ~5 min, 1 FEM step in ~10 min total wall clock. Two adjacent fixes landed during M5 work: `_validation/branched_compare` accepts `mechanism="custom"` (for heterogeneous-section cells, zeroing cgx's per-ion leak so codegen-emitted IonicModels aren't double-counted), and `_codegen/emit._emit_method_init` plumbs every NMODL PARAMETER as a local before translating the INITIAL block (was missing q10 / temp / vshift in the inlined initial body, causing NameError on first run). 21 config tests + 4 mesh-primitive tests pass.
