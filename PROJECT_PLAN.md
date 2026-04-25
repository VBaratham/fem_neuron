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

The primary scientific motivation is **realistic simulation of extracellular potentials**. NEURON's cable equation gives intracellular V(x,t) along a 1D tree, and tools like [LFPy](https://github.com/LFPy/LFPy) reconstruct extracellular potential post-hoc using line-source / point-source approximations. That approach is fine for far-field LFP but breaks down close to the membrane (e.g. for nearby microelectrode arrays or detailed local field models). A 3D FEM treatment of the full EMI (Extracellular/Membrane/Intracellular) system gives us a self-consistent intra- and extracellular potential everywhere in the volume.

## Architectural decisions (initial — revisit as we learn)

| Decision | Choice | Notes |
| --- | --- | --- |
| Physics model | **KNP-EMI** (Kirchhoff–Nernst–Planck + EMI) | EMI's two-domain Poisson coupled through the membrane, *plus* per-ion drift-diffusion concentration fields in both domains. Heavier than pure EMI but needed for: Ca-dependent channels (KCa, SK, BK), long simulations where reversal potentials drift, and dense-MEA regimes where extracellular K⁺ accumulation matters. |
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
  - `hherlyng/knp-emi-cgx` — KNP-EMI in FEniCSx; **our chosen physics core**. Recent application: Herlyng, Causemann, Einevoll, Ellingsrud, Halnes, Rognes (2025), *Modeling and simulation of electrodiffusion in dense reconstructions of cerebral tissue*, [arXiv:2512.03224](https://arxiv.org/abs/2512.03224) — uses this codebase on dense EM reconstructions; coauthors include Einevoll (LFPy) and Halnes (extracellular electrodiffusion). Worth reading for applied conventions and mesh expectations.
  - `adajel/KNP-EMI-DG` — DG, legacy FEniCS
  - Benedusi CutFEM (arXiv 2306.03001) — pure EMI, FEniCSx, recent — **most likely fit for our solver core**
- **`scientificcomputing/emimesh`** — meshing tool, but consumes EM segmentations, not SWC.
- **`Alpha_Mesh_Swc`** (HAL-04913819, *Briefings in Bioinformatics* 2025) — robust SWC → tetrahedral mesh; tested on 1,000 NeuroMorpho cells. Aimed at diffusion MRI but directly applicable. **Candidate for our entire SWC→mesh leg.**
- **Jæger et al. 2026** (*Front. Comput. Neurosci.*) — most recent EMI-on-neurons paper. Uses **MFEM (C++)**, idealized morphologies, includes Mainen+Sejnowski-style L5 PC and Purkinje channels. No anatomical reconstructions — they explicitly note this as a limitation.
- **Tveito/Mardal/Rognes 2021 textbook** — *Modeling Excitable Tissue: The EMI Framework* — canonical reference; chapter on neural EMI.

Adjacent (NOT EMI):
- **LFPy** — wraps NEURON, computes V_e via line-source approximation. The standard tool we're trying to improve on for near-membrane V_e accuracy.
- **BMTK ComsolMod** / **PyFibers** / **PNPy** — one-way coupling: precomputed FEM field → NEURON axons. Not self-consistent.
- **NEURON `rxd.extracellular`** — coarse-grained reaction-diffusion grid, macroscopic.

**Architectural decision (2026-04-25):** Build on existing solvers + meshers rather than reimplement. Primary candidate: **`hherlyng/knp-emi-cgx`** (FEniCSx, KNP-EMI, CG). Secondary: **`Alpha_Mesh_Swc`** for SWC → tet mesh. Strategy: vendor (copy into `third_party/`) or fork rather than depend on as upstream packages, since both are research code and we'll likely need to modify. Reassess after M3.

## Validation hierarchy

We will verify against analytic solutions and NEURON itself, in order. Tiers 0–8 (refined from initial draft after surveying the EMI literature):

| Tier | Test | Compare against | Metric |
| --- | --- | --- | --- |
| 0 | Passive cylinder, single segment, current step | analytic cable + NEURON | V_m(t) RMSE |
| 1 | Passive cylinder, spatially extended | analytic Rall + NEURON | V_m(x,t) attenuation profile RMSE |
| 2 | Single-compartment HH (sphere) | NEURON | spike shape, threshold, F–I curve |
| 3 | Branched passive Y-junction | analytic Rall + NEURON | V_m at branchpoints, current division |
| 4 | Branched HH | NEURON | spike propagation, conduction velocity |
| 5 | **Mainen & Sejnowski 1996** L5 reconstruction (Na/K/Ca/Ih) | NEURON | spike shape, bAP, burst pattern |
| 6 | **Hay et al. 2011** L5 PC (BBP-style channels) | NEURON | dendritic Ca spikes, BAC firing |
| 7 | **Blue Brain L5 PC** from BBP portal | NEURON via BluePyOpt | full firing repertoire |
| 8 | Two-cell ephaptic / probe-coupled | nEuronMI / Buccino 2019; LFPy as cable-approx baseline | V_e at MEA electrodes, EAP cosine similarity, footprint |

Tiers 0–4 validate that our FEM faithfully reproduces NEURON's cable solution where the cable equation is accurate (i.e. `σ_e → 0` limit, sealed end). Tier 8 is where the project earns its keep — V_e with line-source approximation is the LFPy baseline we want to *beat*.

**Quantitative metrics** (standard in the EMI/LFP literature, e.g. Buccino 2019, Jæger 2026):
- V_m(t) RMSE at soma and distal dendrite, per tier
- V_e RMSE at standard MEA electrode positions vs. LFPy line-source approximation
- Spike-time precision (jitter, Δt of first spike)
- Conduction velocity along axon
- EAP waveform cosine similarity, peak-amplitude ratio, MEA footprint spread (tier 8)

## Milestones

- **M0 — scaffolding.** Package layout, settings, conftest, CI hooks. (in progress)
- **M1 — passive cylinder.** SWC loader for a straight cylinder → mesh → FEM solver for the EMI system with passive membrane → record V_m → compare with analytic and NEURON.
- **M2 — `h` shim, minimal.** `h.Section`, `h.IClamp`, `h.finitialize`, `h.continuerun`, `seg.v`, `h.Vector().record(seg._ref_v)`. Enough to run the M1 test from a NEURON-style script.
- **M3 — HH single compartment.** Hand-ported HH channel as a per-facet ODE bound to membrane BC. Validate AP shape.
- **M4 — branched passive.** SWC → branched mesh, multi-section topology.
- **M5 — Mainen & Sejnowski.** More hand-ported channels (Na, K, Ca, KCa, ...), section-specific channel densities.
- **M6 — NMODL parser.** BlueBrain `nmodl` package → Python/UFL codegen for KINETIC + DERIVATIVE blocks.
- **M7 — Blue Brain validation.**
- **M8 — Performance.** Solver tuning, parallelism (FEniCSx is MPI-native).

## Future work / known gaps

Tracked here so we don't lose them:

- **NMODL parsing.** Currently hand-ported channels; eventually parse arbitrary `.mod` files using BlueBrain's [`nmodl`](https://github.com/BlueBrain/nmodl) Python package and codegen Python/UFL from the AST. Required for any real "drop-in" use.
- **API completeness.** Initial `h` shim is intentionally minimal. Items not yet implemented: `NetCon`, `NetStim`, `ExpSyn` and other point-process synapses, `SEClamp`, `APCount`, `h.load_file`, `h.xopen` (HOC interp), `Vector` arithmetic, `cvode` (variable timestep), `ParallelContext`.
- **Morphology formats.** Only SWC for v0. Add: `.asc` (Neurolucida), `.hoc` morphology, NeuroMorpho.org loaders.
- **Mesh quality.** SWC point-and-radius geometry has discontinuous radius changes and sharp branch junctions; need smoothing to get a watertight surface mesh suitable for FEM. Use existing SWC→surface tools and document quality metrics.
- **Extracellular boundary conditions.** Initially: large bounding box with grounded outer faces. Later: more realistic options (open boundary, recording electrode geometries).
- **Variable time stepping.** NEURON's CVODE — likely never matters for FEM where the linear solve dominates; defer.
- **Backwards compatibility with NEURON's RNG / random streams.** Won't match bit-for-bit for stochastic models.
- **GUI / `h.PlotShape`.** Out of scope, probably forever.
- **Performance parity with NEURON for cable-equation use cases.** Won't happen; FEM is fundamentally more expensive. The point is the extracellular field, not speed.

## Progress log

- **2026-04-25** — Project kickoff. Decisions documented above.
- **2026-04-25** — Research agent confirmed no existing project covers this scope. Identified existing building blocks (Benedusi CutFEM EMI, Alpha_Mesh_Swc) we should evaluate before reimplementing. Refined validation hierarchy from 5 tiers to 9 (tiers 0–8) using EMI literature as guide.
- **2026-04-25** — Project scaffolding (M0) and FEniCSx environment (task #2) complete. Smoke tests pass including a real Poisson solve in dolfinx 0.10.
- **2026-04-25** — Physics model upgraded EMI → KNP-EMI per user preference; needed anyway for Ca-dependent channels and dense-MEA extracellular fidelity. Solver strategy: build on `hherlyng/knp-emi-cgx` and `Alpha_Mesh_Swc`.
