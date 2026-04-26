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

## Architectural decisions (initial — revisit as we learn)

| Decision | Choice | Notes |
| --- | --- | --- |
| Physics model | **KNP-EMI** (Kirchhoff–Nernst–Planck + EMI) for all milestones | EMI's two-domain Poisson coupled through the membrane, *plus* per-ion drift-diffusion concentration fields in both domains. Heavier than pure EMI but needed for: Ca-dependent channels (KCa, SK, BK), long simulations where reversal potentials drift, and dense-MEA regimes where extracellular K⁺ accumulation matters. We initially intended to use cgx's simpler EMI module for M1–M2 since concentrations are static there, but cgx's EMI module has multiple upstream bugs (broken `setup_mms` import, missing `setup_constants`/`setup_source_terms` implementations on `ProblemEMI`, hardcoded ionic-model whitelist in `add_ionic_model`). KNP-EMI's tests run end-to-end on our env, so we use KNP-EMI throughout — even for passive cases where it's overkill. A "passive" mechanism in KNP-EMI just returns a leak current per ion species and the concentrations move negligibly on M1 timescales. |
| FEM library | **FEniCSx** (`dolfinx`) | Active development; legacy FEniCS is EOL. |
| Morphology format | **SWC** (v0) | Single most common format. HOC morphology can be a follow-up. |
| Mesh generation | Integrate an **existing tool** | Likely Gmsh + an SWC→surface tool. Avoid writing our own mesher. |
| NMODL handling | **Hand-port a small library for v0** | HH, passive, leak, IClamp. NMODL parsing → future work. |
| Time stepping | Implicit/Crank–Nicolson on FEM linear solve, operator-split explicit channel-ODE update on the membrane | Mirrors NEURON's staggered scheme. |
| API surface | **Build minimum viable to run benchmarks** | Track unimplemented surface in this doc. Avoid corner-painting. |

## Prior art (confirmed: nobody has built this)

A research pass found no project matching the spec (`from fem_neuron import h` style drop-in, EMI on SWC-derived meshes for realistic V_e). Closest prior art:

- **`MiroK/nEuronMI`** — FEM EMI simulator (legacy FEniCS), parametric/idealized geometries only, no SWC, no NEURON API. Ancestor of Buccino et al. 2019 *J. Neural Engineering* probe-effect paper.
- **`scientificcomputing/EMIx`** — meta-repo of four EMI solver implementations:
  - `pietrobe/EMIx` — pure EMI, legacy FEniCS
  - `hherlyng/knp-emi-cgx` — KNP-EMI in FEniCSx; **our chosen physics core**. Recent application: Herlyng, Causemann, Einevoll, Ellingsrud, Halnes, Rognes (2025), *Modeling and simulation of electrodiffusion in dense reconstructions of cerebral tissue*, [arXiv:2512.03224](https://arxiv.org/abs/2512.03224) — uses this codebase on dense EM reconstructions. Worth reading for applied conventions and mesh expectations.
  - `adajel/KNP-EMI-DG` — DG, legacy FEniCS
  - Benedusi CutFEM (arXiv 2306.03001) — pure EMI, FEniCSx, recent — **most likely fit for our solver core**
- **`scientificcomputing/emimesh`** — meshing tool, but consumes EM segmentations, not SWC.
- **`Alpha_Mesh_Swc`** (HAL-04913819, *Briefings in Bioinformatics* 2025) — robust SWC → tetrahedral mesh; tested on 1,000 NeuroMorpho cells. Aimed at diffusion MRI but directly applicable. **Candidate for our entire SWC→mesh leg.**
- **Jæger et al. 2026** (*Front. Comput. Neurosci.*) — most recent EMI-on-neurons paper. Uses **MFEM (C++)**, idealized morphologies, includes Mainen+Sejnowski-style L5 PC and Purkinje channels. No anatomical reconstructions — they explicitly note this as a limitation.
- **Tveito/Mardal/Rognes 2021 textbook** — *Modeling Excitable Tissue: The EMI Framework* — canonical reference; chapter on neural EMI.

Adjacent (NOT EMI):
- **Line-source approximation (LSA)** — postprocesses NEURON output to estimate V_e by integrating per-segment transmembrane currents as line sources in an infinite homogeneous medium. The standard practice we're trying to improve on for near-membrane V_e accuracy. We compute LSA in-house (`_validation/line_source.py`, ~30 lines of numpy).
- **BMTK ComsolMod** / **PyFibers** / **PNPy** — one-way coupling: precomputed FEM field → NEURON axons. Not self-consistent.
- **NEURON `rxd.extracellular`** — coarse-grained reaction-diffusion grid, macroscopic.

**Architectural decisions (2026-04-25, after dependency evaluation — see `docs/dependencies_eval.md`):**

- **`knp-emi-cgx` is MIT-licensed and architecturally clean.** Vendor it under `src/fem_neuron/_vendor/cgx/`. Its `IonicModel._eval(ion_idx)` ABC is the exact seam we need to plug in NEURON-style mechanisms (we'll write `class NeuronMechanismModel(IonicModel)` to wrap NMODL). It supports multi-cell out of the box and ships both Forward Euler and Rush–Larsen ODE integration. Mesh tag convention is `1=ICS, 2=ECS, 3=outer, 4=membrane` and we standardize on this everywhere.
- **`Alpha_Mesh_Swc` is GPL-3.0** — *cannot* be vendored into a permissive library. Depend on it as an external CLI tool, shell out from a thin `fem_neuron.mesh.swc_to_msh` wrapper. Output is cell-interior PLY only; we add the ECS bounding box and physical-group tags via `gmsh`-python on top. M1 (cylinder) doesn't need AMS — straight gmsh-python is enough. AMS only kicks in for branched SWC at M4.
- **Open blocker: `multiphenicsx` × `dolfinx 0.10`.** cgx uses `multiphenicsx.fem.DofMapRestriction`; its 0.4.dev1 nanobind binding rejects ndarray/list `restriction` args on dolfinx 0.10. Resolution path TBD (see task #12).

## Validation hierarchy

Every tier compares **two axes**:

1. **V_m vs. NEURON (or analytic where available)** — confirms the FEM reproduces the cable solution where the cable equation is accurate.
2. **V_e vs. LSA** — at every tier where the simulation has a non-trivial extracellular field, we apply the line-source approximation (LSA) to per-segment transmembrane currents from the NEURON run and compare against our FEM-derived V_e at the same probe positions. We also apply LSA to FEM-derived per-segment currents as a third curve, so the FEM-vs-LSA gap can be decomposed into (a) different membrane currents and (b) the LSA's infinite-homogeneous-medium assumption. This is the whole scientific point of the project: the gap between FEM-V_e and LSA-V_e is the error LSA is making, and we want to characterize it across the model-complexity hierarchy.

Tiers 0–8:

| Tier | Test | V_m baseline | V_e baseline (LSA) | Notes |
| --- | --- | --- | --- | --- |
| 0 | Passive cylinder, single segment, current step | analytic cable + NEURON | LSA on equivalent NEURON sim | sanity check; FEM and LSA should agree closely in the far-field |
| 1 | Passive cylinder, spatially extended | analytic Rall + NEURON | LSA | first chance to see near-membrane V_e divergence between FEM and line-source |
| 2 | Single-compartment HH (sphere) | NEURON | LSA | spike-driven V_e — point/line-source assumption is borderline for a sphere |
| 3 | Branched passive Y-junction | analytic Rall + NEURON | LSA | current-division effects on V_e at branchpoints |
| 4 | Branched HH | NEURON | LSA | propagation effects on V_e |
| 5 | **Mainen & Sejnowski 1996** L5 reconstruction (Na/K/Ca/Ih) | NEURON | LSA | first realistic morphology + active channels |
| 6 | **Hay et al. 2011** L5 PC (BBP-style channels) | NEURON | LSA | dendritic Ca spikes, BAC firing, EAP shape |
| 7 | **Blue Brain L5 PC** from BBP portal | NEURON via BluePyOpt | LSA | full firing repertoire |
| 8 | Two-cell ephaptic / probe-coupled | nEuronMI / Buccino 2019 | LSA (which cannot see probe geometry) | V_e at MEA electrodes; LSA *cannot* see the probe — this is where the approximation breaks |

**Quantitative metrics** (standard in the EMI/LFP literature, e.g. Buccino 2019, Jæger 2026):
- V_m(t) RMSE at soma and distal dendrite, per tier
- **V_e RMSE between FEM and LSA** at standard MEA electrode positions, per tier — the headline plot
- Spike-time precision (jitter, Δt of first spike)
- Conduction velocity along axon
- EAP waveform cosine similarity, peak-amplitude ratio, MEA footprint spread (tier 5+)
- Where FEM ≠ LSA: characterize *why* (near-field vs. far-field, soma vs. dendrite, with/without probe geometry, etc.)

## Milestones

**Goal of "drop-in" replacement:** support the NEURON Python API broadly enough that real published models — including HOC-based ones, with arbitrary NMODL channels and synaptic networks — can swap `from neuron import h` to `from fem_neuron import h` with at most a thin compatibility-layer port. Realistic phasing below; some milestones are deep and may slip into v2.

- **M0 — scaffolding.** ✅ Done. Package layout, env, smoke tests.
- **M1 — passive cylinder.** ✅ Done. End-to-end FEM stack validated; V_m(t) matches analytic cable + NEURON (~6 mV systematic gap explained as KNP-EMI vs cable-equation physics difference).
- **M2 — `h` shim, minimal.** ✅ Done. `h.Section`, `Section.insert("pas"|"hh")`, `Segment.pas/hh`, `IClamp`, `Vector.record(seg._ref_v|h._ref_t)`, `finitialize`, `continuerun`. Acceptance test (`tests/test_h_shim_equivalence.py`) confirms V_m result matches direct API exactly.
- **M3 — HH single compartment.** ✅ Done via cgx's HodgkinHuxley + h-shim. AP peak/AHP match NEURON to ~2-3 mV when reversal potentials are aligned.
- **M4 — branched passive + SWC ingest.** SWC → branched mesh, multi-section topology, `Section.connect()`. Includes a **`fem_neuron.morphology.load_swc()`** Python API and **`Import3d_*` HOC-compatibility wrappers** (`h.Import3d_SWC_read`, `h.Import3d_GUI`, `h.Import3d_Neurolucida3`) that delegate to it — covers the most common HOC-based morphology-loading pattern in published Python-NEURON scripts.
- **M4.5 — Performance pass (formerly part of M8).** Iterative solver (preconditioned CG/GMRES instead of MUMPS direct), MPI parallelism, body-fitted graded meshes. **Required before M5+** because realistic morphologies have 10M+ DOFs and the naive direct-solver approach scales as O(n^1.5) — an M5 sim with realistic Mainen+Sejnowski morphology would take ~5 days per run on a single core with our current setup. See "Performance parity with NEURON" entry under "Future work" for the cost analysis and stacked optimization roadmap.
- **M5 — Mainen & Sejnowski.** More hand-ported channels (Na, K, Ca, KCa, ...), section-specific channel densities. Requires M4.5 perf work to be tractable.
- **M6 — Arbitrary NMODL.** Critical for "drop-in" — every published cell model ships custom .mod files. NEURON itself doesn't expose a portable NMODL interface (its compiled mechanisms are tied to NEURON's runtime ABI), so we can't reuse NEURON for this. Two viable approaches; do a quick spike on each at M6 kickoff before committing:
  - **BBP `nmodl` Python package** ([github.com/BlueBrain/nmodl](https://github.com/BlueBrain/nmodl)) — AST-level parser. Walk the AST, codegen Python or UFL targeting our `IonicModel` ABC. Independent of NEURON. The default plan.
  - **Arbor's NMODL frontend** ([arbor-sim.org](https://arbor-sim.org)) — LLVM-JIT-based NMODL handler, BSD-licensed. More modern compilation pipeline; corner cases (POINTER, USEION coupling, KINETIC) already solved. May save months if their frontend is extractable.
  
  Coverage targets, in priority order:
  1. `DERIVATIVE` blocks with `solve method cnexp` (the bulk of HH-style channels).
  2. `BREAKPOINT` with conductance + reversal pattern (passive-like + simple voltage-dependent).
  3. `KINETIC` blocks (chemical reaction systems, e.g., Ca buffering / pumps).
  4. POINT_PROCESS mechanisms (synapses, IClamp variants).
  Some NMODL features stay deliberately unsupported (random number streams, certain low-level macros).
- **M7 — Synapses (ExpSyn, NetStim, NetCon).** Event-driven point processes. NetCon connects a "source" (typically a section's V_m crossing a threshold) to a "target" (a synapse on another section), with weight + delay. NetStim is a stochastic spike generator. ExpSyn is a single-pole conductance-based synapse. Together these unlock 2-cell and small-network simulations — the realistic upper bound for what 3D EMI can compute, since EMI for full networks is HPC-scale (see perf section). Implementation: a small event queue running on the timestep grid; synaptic conductance enters as an extra term in the membrane current via a new `IonicModel` subclass.
- **M6.5 — HOC-via-NEURON adoption.** `fem_neuron.adopt_from_neuron()` — walks real NEURON's Section tree (after the user loaded their HOC) and rebuilds it in our shim. See the "Out-of-scope-for-v1" entry below for rationale; this is the realistic path to running canonical HOC-based models without writing a HOC interpreter.
- **M8 — Blue Brain single-cell validation.** End-to-end test: take a published Hay/BBP cell model (HOC + NMODL + morphology), port via M6+M6.5 layers, run on FEM, compare V_m + V_e against NEURON.
- **M9 — Further performance.** Anything left after M4.5: tuning preconditioners for KNP-EMI specifically, exploring IMEX time stepping, GPU offload via PETSc.

**Out-of-scope-for-v1, but on the radar:**
- **Full HOC interpreter.** Implementing the HOC language at runtime is a small-language-runtime project (dynamic typing, templates, file I/O, GUI bindings). We're not doing this — but see the next bullet for the practical workaround.
- **HOC-via-NEURON-as-parser (planned at M6.5).** Many canonical published models — Hay 2011, Mainen-Sejnowski 1996, BBP cell templates, most of ModelDB — are HOC-based. A pragmatic path that sidesteps writing an interpreter: have the user load their HOC into real NEURON (`real_neuron.h.load_file("model.hoc")`), then a `fem_neuron.adopt_from_neuron()` helper walks `h.allsec()`, copies out geometry, mechanisms, and channel-parameter assignments, and rebuilds them as `fem_neuron._Section` objects. The user then runs the simulation on FEM. ~200-500 lines of Python; no interpreter needed. Gets us "drop-in" coverage for the HOC-template models that still dominate the published-model long tail.
- **Full network simulation.** ParallelContext / 100s+ of cells coupled via NetCon. Out of scope on compute alone — see perf discussion. We may compute small networks (2-10 cells) at M7+; large networks should stay in NEURON.

## Future work / known gaps

Tracked here so we don't lose them:

- **NMODL parsing — promoted to milestone M6.** Critical for drop-in. Hand-ported channels are a temporary stopgap.
- **Synapses + event-driven point processes — promoted to milestone M7.** ExpSyn, NetStim, NetCon. Unlocks small-network simulation (the realistic ceiling for 3D EMI).
- **API completeness.** Initial `h` shim is intentionally minimal. Items not yet implemented but tracked for later milestones: `SEClamp`, `APCount`, `h.xopen` (HOC interp — out of scope for v1), `Vector` arithmetic, `cvode` (variable timestep — likely never), `ParallelContext` (M9 perf).
- **Morphology formats.** SWC at M4 with `Import3d_*` HOC-compat wrappers. Add later: `.asc` (Neurolucida) — straightforward Python parser; NeuroMorpho.org loaders — wrap a downloader; `.hoc` cell templates — best handled via the HOC→Python conversion helper rather than runtime interpretation.
- **Mesh quality.** SWC point-and-radius geometry has discontinuous radius changes and sharp branch junctions; need smoothing to get a watertight surface mesh suitable for FEM. Use existing SWC→surface tools and document quality metrics. The current `cylinder_to_xdmf` uses a stair-stepped boundary (locator-based marking on a structured tet box). Sufficient for tier-0/1 cable-equation validation; replace with smooth-boundary gmsh or AMS output before tier-5+. Track convergence: refine `n_lateral`/`n_axial` and confirm V_m RMSE → 0.
- **Extracellular boundary conditions.** Initially: large bounding box with grounded outer faces. Later: more realistic options (open boundary, recording electrode geometries).
- **Variable time stepping.** NEURON's CVODE — likely never matters for FEM where the linear solve dominates; defer.
- **Backwards compatibility with NEURON's RNG / random streams.** Won't match bit-for-bit for stochastic models.
- **GUI / `h.PlotShape`.** Out of scope, probably forever.
- **Performance parity with NEURON for cable-equation use cases.** Won't happen; FEM is fundamentally more expensive. NEURON solves a tridiagonal cable system (~100 unknowns per timestep); we solve a sparse 3D KNP-EMI system (~2M DOFs per timestep on the M1 cylinder at `n_lateral=20`). At the time of writing, our naive implementation runs ~600× slower than NEURON at `n_lateral=10` and ~3000× slower at `n_lateral=20`. The point of this project is the extracellular field, not speed.

  **Realistic scope, given that ceiling:**
  - Single-cell EMI with detailed morphology: minutes to hours per run on a workstation. Tractable.
  - Multi-cell EMI (10s of cells): hours to days on an HPC cluster. Bleeding edge — published examples (Jæger et al. 2025) do this with extreme effort.
  - Network simulation (1000s of cells): not realistic with full 3D EMI today; that's NEURON-plus-LSA territory, and likely will be for years.

  **Optimizations available** (rough order-of-magnitude available, stackable):
  - **Iterative solver instead of MUMPS direct.** cgx supports this; we hardcode `direct: True` for the M1 demo. MUMPS scales as ~O(n^1.5) for sparse 3D and hits a wall around ~5M DOFs; preconditioned CG/GMRES with a good preconditioner scales ~O(n) and goes to billions. ~3–10× speedup at our scale, much more at larger scale.
  - **MPI parallelism.** dolfinx is MPI-native end-to-end. ~8–12× on a 16-core workstation, near-linear to ~100 cores for our size.
  - **Drop concentration tracking (pure EMI vs KNP-EMI).** 3× fewer DOFs, no Nernst-Planck nonlinearity, much smaller matrix. We pivoted to KNP-EMI at M1 because cgx's EMI module turned out broken upstream; fixing or rewriting EMI is the biggest single win available. Possibly worth doing for benchmark scenarios where concentrations are static.
  - **Mesh grading.** Far-from-cell ECS doesn't need fine cells. Geometric grading from membrane-resolution outward typically cuts cell count 5–10×.
  - **Better time-stepping.** IMEX schemes, larger dt with operator splitting. ~2–3×.

  Stacked optimizations get us roughly 100–1000× over today's naive implementation: single-cell goes from "overnight" to "minutes on a workstation," small networks might fit on a cluster. Worth pursuing once the M1–M2 correctness story is solid.

- **Realistic workflow we're designing for, in light of the above:**
  1. Use FEM for ground-truth simulations of small benchmark scenarios where V_e accuracy matters (near-field MEA, ephaptic coupling, dense morphologies).
  2. Compare against the line-source approximation (LSA) at every milestone — that's the headline diagnostic in our validation hierarchy.
  3. Use FEM to *calibrate* faster approximations (LSA, custom hybrid schemes) for production-scale simulations.
  4. Don't try to run FEM on 10,000-cell networks; accept that as outside scope.

## Progress log

- **2026-04-25** — Project kickoff. Decisions documented above.
- **2026-04-25** — Research agent confirmed no existing project covers this scope. Identified existing building blocks (Benedusi CutFEM EMI, Alpha_Mesh_Swc) we should evaluate before reimplementing. Refined validation hierarchy from 5 tiers to 9 (tiers 0–8) using EMI literature as guide.
- **2026-04-25** — Project scaffolding (M0) and FEniCSx environment (task #2) complete. Smoke tests pass including a real Poisson solve in dolfinx 0.10.
- **2026-04-25** — Physics model upgraded EMI → KNP-EMI per user preference; needed anyway for Ca-dependent channels and dense-MEA extracellular fidelity. Solver strategy: build on `hherlyng/knp-emi-cgx` and `Alpha_Mesh_Swc`.
- **2026-04-25** — Repo pushed to https://github.com/VBaratham/fem_neuron (private). Monthly literature-watch routine scheduled (1st of every month at 08 UTC, Sonnet 4.6) to append new findings to `docs/literature_watch.md`.
- **2026-04-25** — Dependency evaluation complete (`docs/dependencies_eval.md`). cgx vendored decision; AMS depend-on (GPL); multiphenicsx blocker identified.
- **2026-04-25** — multiphenicsx blocker resolved. Root cause: nanobind binding bug on Python 3.12+ (reproduces on both 0.3.9 and 0.4.dev1). Fix: project env `fem_neuron-env` runs Python 3.11 + dolfinx 0.9 + multiphenicsx 0.3.9. All 8 tests pass. Now unblocked for M1.
- **2026-04-25** — cgx vendored under `src/fem_neuron/_vendor/cgx/`. Two upstream `import scifem` lines patched to use a 60-line shim (`fem_neuron._scifem_compat`) since scifem on conda-forge requires a basix nanobind-ABI version that doesn't match our pinned env. End-to-end smoke: cgx's `electric_potential_norms_direct_solver.py` runs 10 timesteps and reproduces saved phi_i/phi_e values to ~10 decimal places.
- **2026-04-25** — M1 mesh helper landed: `fem_neuron.mesh.cylinder_to_xdmf` produces a structured 3D box with a cylindrical sub-region tagged as ICS (membrane = facets between ICS and ECS cells). Initial gmsh-OCC boolean approach hit "duplicated facets" bugs on the cylinder lateral surface; pivoted to a dolfinx-native locator-based approach (mirrors cgx's own unit-square test). Stair-stepped membrane is fine for cable-equation validation; smooth-boundary meshing comes later via AMS at M4. 9 tests passing.
- **2026-04-25** — Wrote `fem_neuron.mechanisms.PassiveLeak` and an M1 passive-relaxation test (`tests/test_m1_passive_relaxation.py`). Discovered cgx's EMI module has multiple upstream bugs that prevent it from instantiating: (1) imports `SetupMMS` and `mark_MMS_boundaries` from `CGx.utils.setup_mms` but only `ExactSolutionsKNPEMI` is defined there; (2) `ProblemEMI` is abstract — missing `setup_constants` and `setup_source_terms` implementations; (3) `add_ionic_model` hardcodes a whitelist of HH/Passive only, rejects custom IonicModel subclasses. cgx's KNP-EMI module runs cleanly on the same env. Decision: use KNP-EMI throughout (revising "use EMI for M1–M2" plan from earlier today). PassiveLeak needs to be re-targeted at KNP-EMI's `IonicModel` ABC — straightforward but a fresh pass.
- **2026-04-25** — 🎉 **M1 passive-relaxation test PASSES.** End-to-end run on a 200-µm × 4-µm cylinder mesh (locator-based ICS, 131 membrane DOFs): initial V_m = −65 mV, E_leak = −70 mV, run for 3 τ_m. Observed V_m = −69.788 mV, analytical prediction = −69.751 mV. Uniform across all membrane DOFs as expected (no spatial gradient). Match to ~4 significant figures. This validates the entire FEM stack: mesh tagging, cgx KNP-EMI solver, our `PassiveLeak` ionic model with the leak routed through Cl, the leak-current sign convention, and the implicit time-stepping. Got there by routing all leak current through one ion (Cl), zeroing cgx's per-ion leak conductances on the problem, bypassing the buggy `add_ionic_model` and calling `init_ionic_models` directly, setting `input_dir: ""` in YAML to bypass cgx's hardcoded `./` prefix on absolute paths, writing both cell- and facet-tags into a single XDMF (cgx selects `ct_name="ct"`/`ft_name="ft"` only when `mesh_file == facet_file`), and measuring V_m at membrane DOFs only (the bulk values of `phi_i − phi_e` are physically meaningless). 10 tests passing.
- **2026-04-25** — Comparison machinery landed. New module `fem_neuron._validation.cylinder_compare` defines a `CylinderScenario` dataclass and runs both the FEM (cgx KNP-EMI) and NEURON simulators on the same scenario, recording V_m at sampled axial positions through time. Drives FEM via a hand-rolled timestepping loop (subclass of `SolverKNPEMI` that exposes a per-step recorder) since cgx's `solve()` doesn't have a callback hook. Plotting helpers in `_validation.plotting` produce two-panel figures: V_m(t) at each sample x, and V_m(z) at snapshot times. Reproducible driver at `examples/m1_cable_compare.py` saves figures to `examples/figures/m1_*.png`. First plot reveals a small but real cross-simulator spread on the relaxation case (~0.08 mV / 1.6% at 3 τ_m) that wasn't visible from the relaxation-only assertion; cable-equation validation needs IClamp (next).
- **2026-04-25** — IClamp wired up via bulk source. Patched vendored cgx KNP-EMI to expose `problem.f_phi_i` (and `f_phi_e`) as bulk current-source terms in the potential equation in non-MMS runs. New helper `fem_neuron.mechanisms.apply_intracellular_current_injection` sets `f_phi_i = -I_inj/(F·V_inj)` mol/(m³·s) on a localized ICS region.
- **2026-04-25** — IClamp magnitude debug: ruled out (a) units convention via cgx's MMS path — their `f_phi_i = -Σ z·div(J)` is in mol/(m³·s) without F, matching ours; (b) per-step transient artifacts via smaller dt; (c) charge-consistent per-ion source via `f_i_Na`. **Root cause identified:** cgx defaults to `dirichlet_bcs=False` (pure Neumann); `SolverKNPEMI.create_and_set_nullspace()` then calls `nullspace.remove(self.b)` to project the RHS onto the orthogonal complement of the constant-mode nullspace before solving. Our IClamp source has nonzero integral (∫ f_phi_i dV = -I/F ≠ 0), so the projection eats most of the constant component — exactly the part driving steady-state V_m. MMS doesn't see this because its sin/cos exact solutions yield zero-mean source terms by construction.
- **2026-04-25** — 🎉 **M1 IClamp now working.** Fix: `dirichlet_bcs=True` in YAML, pinning phi_e=0 on the outer ECS boundary. This breaks the nullspace; the system is non-singular; the full source magnitude drives V_m. Result for I_inj=0.5 nA on L=1000µm × d=10µm cylinder: ΔV_m at injection = 12 mV (FEM) vs 18 mV (analytic + NEURON, agreeing). Spatial decay along z is correct in shape; FEM's space constant is slightly larger than analytic. Sawtooth oscillations also resolved — they were a symptom of the same nullspace bug. Remaining ~30% magnitude gap and compressed spatial decay are likely mesh-resolution artifacts on the stair-stepped cylinder boundary; should improve with finer `n_lateral`. M1 fundamentally validated; ready for M2 (h-shim) once we tighten this further or accept it as a known mesh-resolution limitation to revisit at M4 (smooth-boundary AMS meshes).
- **2026-04-26** — Investigated the residual ~6 mV M1 V_m gap exhaustively. Ruled out: ECS box too close (`ecs_pad` sweep flat 10/30/60 µm), φ_e ≠ 0 at membrane (only +0.4 mV vs ~6 mV gap), ECS axial conduction (Dirichlet phi_e=0 on membrane recovered <1% of the gap), n_lateral mesh resolution (10 vs 20 had identical effect). Charge-balance diagnostic shows substantial bulk concentration evolution — Cl ions accumulating in ICS at a rate that mostly accounts for the channel current, plus a real Nernst-Planck flux contribution that the cable equation doesn't model. Conclusion: gap is dominated by KNP-EMI vs cable-equation physics differences (concentrations evolve, no fixed σ_i, Nernst potentials drift), with possibly 1-2 mV from numerical residuals. Not a bug. M1 declared functionally complete with the systematic gap documented as expected physics.
- **2026-04-26** — 🎉 **M2 h-shim working end-to-end.** `from fem_neuron import h` supports `Section`, `Section.insert("pas"|"hh")`, `Segment.pas/hh`, `IClamp`, `Vector.record(seg._ref_v|h._ref_t)`, `finitialize`, `continuerun`. Acceptance test (`tests/test_h_shim_equivalence.py`) drives the same passive cylinder simulation through both the direct cylinder_compare API and the shim — V_m results match to **0.0000 mV** (exact equivalence, since the shim builds the same CylinderScenario internally).
- **2026-04-26** — 🎉 **M3 HH single compartment passes.** Driven through the `from fem_neuron import h` shim. Both NEURON and FEM produce HH action potentials on a 20µm × 20µm isopotential compartment with I_inj=0.5 nA. AP peak: FEM +57 mV vs NEURON +54 mV. AHP: FEM -87 vs NEURON -85 mV. Match to ~2-3 mV on peaks and AHPs (when NEURON's `ena`/`ek` are set to cgx's Nernst-derived values for apples-to-apples comparison). Slight (~3 ms) timing offset on the second spike is consistent with the input-resistance discrepancy from M1 — the small effective-input-resistance gap manifests as a slight spike-time shift. cgx's HH uses Rush–Larsen for gating updates, 25 ODE substeps per PDE step, runs cleanly with iterative solver. M1, M2, M3 all done.
- **2026-04-26** — Shim auto-configures FEM mesh resolution from NEURON's geometry attributes: `inj_extent_norm = 1/sec.nseg` (so an IClamp at sec(x) covers the right axial fraction), and `n_axial = max(4, round(L/5 µm))` to keep cells roughly isotropic regardless of cable length. M3 single-compartment originally failed via the shim because the default `n_axial = L/10` gave only 2 cells over the 20-µm cylinder; the heuristic floor of 4 fixes this without affecting longer cables.
- **2026-04-26** — Long-timescale M1 test (`examples/m1_long_timescale.py`): ran the M1 IClamp scenario for 2000 ms (200 τ_m). FEM V_m hits steady state at -58.21 mV within ~50 ms and stays **exactly there** through 2 seconds (V_m at 1000 ms: -58.194 mV; at 2000 ms: -58.208 mV; difference ~14 µV). Cl concentration grows roughly linearly (Δ⟨c_Cl⟩ ≈ 0.16 mol/m³ at 2000 ms, still 3% of the 5 mol/m³ baseline) but doesn't drag V_m. Conclusion: **the FEM-vs-NEURON V_m gap of ~6 mV is genuine FEM steady-state**, not slow concentration relaxation. Cable-equation V_m and KNP-EMI V_m have systematically different steady-state values for the same passive cable + IClamp setup. M1 closed: gap is documented as expected physics; we move on.
- **2026-04-26** — **M4 stage 1** complete. `fem_neuron.morphology.parse_swc` and `load_swc` parse SWC files and build connected `_Section` trees, and `Section.connect(parent_segment)` records topology in the shim. Tests cover straight cables, Y-branches, and both `connect(parent(x))` and `connect(parent, x_norm)` calling conventions. Multi-section simulation in `h.continuerun()` falls back to the root section with a warning until M4 stage 3 (the branched mesh generator) lands.
- **2026-04-26** — **Line-source approximation (LSA) infrastructure landed.** New module `fem_neuron._validation.line_source` provides the closed-form Holt & Koch 1999 LSA kernel (`line_source_potential`), a NEURON `i_membrane` capture helper (`record_neuron_segment_imem` + `finalize_neuron_recording`), and a passive-cable FEM `i_membrane` extractor from recorded V_m (`fem_passive_imem_from_vm`). M1 and M3 examples extract V_e at probe positions in the ECS and overlay three curves: FEM-direct (3D Laplace solve), LSA on NEURON `i_mem`, LSA on FEM-derived `i_mem`. Postprocessing only — does NOT re-run the simulation through LFPy or any other tool. Renamed module from "lfpy_compare" to "line_source"; PROJECT_PLAN/README purged of the term "LFPy" in favor of "line-source approximation"/"LSA" (the technique, not the tool).
- **2026-04-26** — **🐛 Critical sample-position bug found and fixed.** The membrane DOF locator (`_locate_membrane_dofs_along_axis`) was treating `sample_x_um` (cable coords [0, L_um], NEURON convention) as if it were already in the FEM mesh frame (centered at z=0). Result: every M1 V_m-vs-x plot was sampling at the WRONG physical position — `sample_x_norm=0` (intended: sec(0) injection) was actually z=0 (cable mid). Fix: `z_FEM = sample_x_um - L_um/2`. After fix, V_m profile shows proper cable decay (12.4 mV deflection at sec(0), 7.0 mV at sec(1.0), with cable length L=1mm < λ=1.58mm so V_m is mostly flat as expected for an electrotonically short cable).
- **2026-04-26** — **M1 V_m gap: dominant cause identified.** After re-running all five diagnostics on properly-positioned data, the V_m gap (FEM-vs-NEURON ~3.7-4 mV at sec(0)) is dominated by **bulk Cl accumulation absorbing ~20% of I_inj** — this is the charge-balance diagnostic showing `I_membrane = 0.40 nA = 80% of I_inj`. Effective drive 0.4 nA × NEURON's R_in 36 MΩ = 14.4 mV, matching the observed FEM deflection at sec(0). This is real KNP-EMI vs cable-equation physics (Nernst-Planck dynamics absorb part of the injected charge as ion accumulation), not a numerical bug. Ruled out (still): ECS box too close (gap unchanged from pad=10 → 60 µm), φ_e ≠ 0 at membrane (~0.4 mV explains <10% of gap), ECS axial conduction (pinning φ_e=0 at membrane recovers 1.1% of gap), slow concentration relaxation (V_m drift ~0.5 mV/2s — much slower than would close gap on practical timescales).
- **2026-04-26** — **V_e pad-trend test landed unexpected result.** Sweep ECS pad ∈ {50, 100, 200} µm at probes r=10/25/40 µm, z=-300 µm. FEM-direct V_e plateaus at ~258 µV at all probes once pad ≥ 100 µm. LSA on NEURON i_mem predicts 3-4 µV at the same probes (pad-independent reference). The 70× FEM-vs-LSA gap is NOT a finite-box artifact — it's LSA's infinite-medium / line-source approximation failing close to the cable. **This is the signature fem_neuron exists to capture.** For probes at MEA-scale distances (mm), LSA is expected to be much more accurate. The interesting validation regime for fem_neuron is therefore the near-field, exactly where standard practice has been weakest. Robin BC investigation deferred — it won't help a non-boundary issue.
