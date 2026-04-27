# fem_neuron

**A drop-in NEURON replacement that solves a 3D finite-element EMI model for self-consistent intra- and extracellular potentials — without resorting to the line-source approximation.**

```python
from fem_neuron import h   # only line that changes
```

## Why

NEURON's cable equation gives V_m along a 1D tree of cylinders. The standard practice is to reconstruct extracellular potential post-hoc with the **line-source approximation** (LSA): each compartment's transmembrane current is treated as a uniform line source in an infinite homogeneous medium. That's fine in the far field but breaks down close to the membrane — exactly where dense MEAs, near-field LFPs, and ephaptic coupling live.

`fem_neuron` solves the **full 3D Extracellular/Membrane/Intracellular (KNP-EMI) PDE system** on a mesh derived from cell morphology, giving physically self-consistent V_i and V_e everywhere in the volume. You write a normal NEURON Python script; the simulation runs on FEM under the hood.

This is a research-quality replacement for V_e accuracy, not a production-speed replacement for V_m. See [PROJECT_PLAN.md](./PROJECT_PLAN.md) for the realistic scope, performance ceiling, and milestone schedule.

## Status

**Early development — M3 done.**

| Milestone | Status | Headline result |
|---|---|---|
| M1: passive cylinder | ✅ done | V_m at sec(0) matches NEURON to within 0.3 mV (with M3.5 graded mesh + 2 mm box). The previously-reported "4 mV gap explained by KNP-EMI Cl accumulation" was largely numerical (coarse staircase mesh + small box). |
| M2: minimal `h` shim | ✅ done | `from fem_neuron import h` produces *exact* equivalence to the direct API (acceptance test: 0.0000 mV diff) |
| M3: HH single compartment | ✅ done | Action potential peaks/AHP match NEURON to ~2-3 mV when reversal potentials are aligned |
| M3.5: graded ECS mesh + V_e validation | ✅ done | gmsh-based graded mesh shipped (`fem_neuron.mesh.cylinder_graded`). With ecs_pad=1000 µm, LSA on NEURON i_mem and LSA on FEM i_mem agree within 5-7% across r=6 µm to 900 µm; FEM-direct V_e tracks LSA within ~20%. (Fixed three real bugs along the way: sample-position locator, cgx Dirichlet ECS-concentration pins, NEURON i_membrane unit confusion.) |
| M4 stage 2: two-section straight cable | ✅ done | Linear chain of same-diameter sections through `Section.connect` composes into a single equivalent CylinderScenario; FEM result matches single-cable equivalent to <0.5 mV. |
| M4 stage 3: branched 3D mesh generator | ✅ done | gmsh-based branched mesher (`fem_neuron.mesh.branched.cylinder_branched_to_xdmf`) builds a graded mesh of multiple connected cylinders. Y-junction IClamp test passes symmetry to <0.1 mV. |
| M4 stage 4: branched morphology end-to-end | ✅ done | `load_swc()` populates `sec._pt3d` from the SWC chain coords; the shim's `continuerun` routes branched topologies to `run_fem_branched`. Y-junction SWC end-to-end through `from fem_neuron import h` produces correct symmetric V_m. |
| M4 stage 5: Import3d_* HOC wrappers | ✅ done | `h.Import3d_SWC_read()`, `h.Import3d_GUI(imp, 0)`, and `gui.instantiate(None)` follow the canonical NEURON pattern, building `_Section`s in the shim. Neurolucida3 raises NotImplementedError pointing users to convert to SWC first. |

Currently supported NEURON-style API: single `h.Section()`, `pas` and `hh` mechanisms, one `IClamp`, `Vector.record(seg._ref_v)` and `h._ref_t`, `h.finitialize`/`h.continuerun`. The shim auto-configures FEM mesh resolution from NEURON's `sec.L` and `sec.nseg`. Anything else raises `NotImplementedError` with a pointer to the relevant milestone.

The roadmap: branched morphology + SWC ingest + `Import3d_*` HOC wrappers at M4, arbitrary `.mod` files at M6, full HOC-based models drop-in at M6.5, synapses at M7, BBP cell validation at M8. See [PROJECT_PLAN.md](./PROJECT_PLAN.md) for full milestone descriptions, the progress log, and what's explicitly *not* planned.

## Install

```bash
conda activate fem_neuron-env
pip install -e .[dev]
pytest
```

To recreate the env from scratch (Python 3.11 + dolfinx 0.9 + multiphenicsx 0.3.9 — see PROJECT_PLAN for why these specific versions):

```bash
conda create -n fem_neuron-env -c conda-forge python=3.11 fenics-dolfinx=0.9 \
    mpich gmsh python-gmsh pyvista nanobind scikit-build-core ninja cmake
conda run -n fem_neuron-env pip install --no-build-isolation "multiphenicsx==0.3.9"
conda run -n fem_neuron-env pip install neuron pyyaml
conda run -n fem_neuron-env pip install -e ".[dev]"
```

### Optional: NMODL parser for M6+ (parsing custom `.mod` files)

To run published NEURON models that ship custom `.mod` files (Mainen–Sejnowski, BBP cell library, etc.), we need an NMODL parser. **As of 2026-04, this is unresolved on macOS arm64 + Python 3.11.** Two upstream options were tried; both have install issues on this combination:

- **BBP `nmodl`** (Apache 2.0, has Python AST API) — no PyPI/conda-forge wheel; source build of HEAD fails (bundled `fmt` library doesn't compile under Apple Clang); the latest stable tag (0.6) uses an older `scikit-build` that can't generate metadata under Python 3.11.
- **Arbor's `modcc`** (BSD-3) — pip-installs cleanly, but is a CLI code-generator, not a Python AST library; we'd shell out and parse its output.

**Path forward** (M6 implementation choice, not yet decided):
1. Patch BBP nmodl's bundled `fmt` to a working version, ship the patch upstream or as a vendor copy. Probably 1–2 hours to debug.
2. Hand-roll a Lark/PLY grammar for the NMODL subset we actually need (DERIVATIVE-with-cnexp + BREAKPOINT-with-conductance covers HH-style channels; KINETIC blocks needed for Ca buffering). ~3–5 days for v0.
3. Use Arbor's `modcc` as a subprocess CLI; parse its emitted C++/JSON. Less elegant but unblocks M6 without fighting the BBP build.

**Until M6 lands**: `from fem_neuron import h` works for the built-in mechanisms (`hh`, `pas`) and any model that doesn't need custom channels. M5 (Mainen–Sejnowski), M6.5 (HOC adoption), and M8 (BBP cell library) all need M6 first.

A pre-built nmodl wheel can't easily be shipped: the build is platform/arch/Python-version-specific (arm64 Mac, Apple Clang, Python 3.11) — wouldn't be portable to anyone else's machine. If BBP publishes wheels for our env on PyPI, we'll switch to that.

## Hello world

NEURON-style HH action potential, run on FEM:

```python
from fem_neuron import h

sec = h.Section(name="soma")
sec.L = 20.0; sec.diam = 20.0
sec.Ra = 100.0; sec.cm = 1.0
sec.insert("hh")

clamp = h.IClamp(sec(0.5))
clamp.delay = 0.0; clamp.dur = 20.0; clamp.amp = 0.5

v_vec = h.Vector().record(sec(0.5)._ref_v)
t_vec = h.Vector().record(h._ref_t)

h.dt = 0.025
h.finitialize(-65.0)
h.continuerun(20.0)
```

For full FEM-vs-NEURON comparison drivers, see `examples/m1_cable_compare.py` (passive) and `examples/m3_hh_single_compartment.py` (HH).

## How fast is it?

Slow by NEURON standards. The M1 cylinder (60 ms of sim, 1000µm × 10µm cable) takes minutes-to-tens-of-minutes versus sub-second in NEURON — that's the cost of 3D EMI vs 1D cable. The project's value is V_e accuracy, not speed. Realistic scope: tractable for single-cell with detailed morphology, HPC-required for multi-cell, out-of-scope for 1000+-cell networks. Stacked optimizations (iterative solver + MPI + body-fitted meshes + EMI-instead-of-KNPEMI) get us ~100-1000× over the naive baseline; full discussion in [PROJECT_PLAN.md](./PROJECT_PLAN.md#future-work--known-gaps).

## What's not in scope

Briefly (full list in PROJECT_PLAN.md):

- GUI tools, `cvode`, bit-for-bit RNG reproduction
- Full HOC interpreter at runtime (we use real NEURON as the parser internally — invisible to users)
- Large network simulations (1000+ cells) — physically out-of-reach with full 3D EMI

For everything else (standard channels, synapses, real-cell morphologies, HOC-based models): planned, sequenced through the milestone chart.

## Repo layout

- `src/fem_neuron/` — the package itself; `_h.py` is the NEURON-style facade
- `src/fem_neuron/_validation/` — analytic cable + NEURON reference + comparison harness
- `src/fem_neuron/_vendor/cgx/` — vendored [hherlyng/knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx) (MIT), the FEM math core
- `examples/` — runnable scripts; `figures/` are committed for review
- `tests/` — pytest suite
- `docs/` — design notes (EMI math, dependency evaluation)
- `PROJECT_PLAN.md` — the canonical roadmap, scope, and progress log
