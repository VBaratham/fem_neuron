# fem_neuron

**A drop-in NEURON replacement that solves a 3D finite-element EMI model for self-consistent intra- and extracellular potentials — without resorting to the line-source approximation.**

```bash
# Instead of:
# nrnivmodl mod/

# You run:
fem_nrnivmodl mod/
```

```python
# Instead of:
# from neuron import h

# Your script does:
from fem_neuron import h

# … rest of your script unchanged …
```

## Why

NEURON's cable equation gives V_m along a 1D tree of cylinders. The standard practice is to reconstruct extracellular potential post-hoc with the **line-source approximation** (LSA): each compartment's transmembrane current is treated as a uniform line source in an infinite homogeneous medium. That's fine in the far field but breaks down close to the membrane — exactly where dense MEAs, near-field LFPs, and ephaptic coupling live.

`fem_neuron` solves the **full 3D Extracellular/Membrane/Intracellular (KNP-EMI) PDE system** on a mesh derived from cell morphology, giving physically self-consistent V_i and V_e everywhere in the volume. You write a normal NEURON Python script; the simulation runs on FEM under the hood.

This is a research-quality replacement for V_e accuracy, not a production-speed replacement for V_m. See [PROJECT_PLAN.md](./PROJECT_PLAN.md) for the realistic scope, performance ceiling, and milestone schedule.

## Status

**Early development — M6 done.**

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
| M4.5: performance pass — MPI, warm-start KSP, rtol sweep | ✅ done | MPI-correct refactor (gmsh on rank 0, shared work_dir, MPI-aware DOF locators). Y-junction wall time 1.47× speedup at -n 3 (Apple M2 sweet spot). KSP warm start + rtol=1e-8 verified tight; relaxing to 1e-7 gives V_m drift 70+ mV. |
| M6: NMODL parser → codegen | ✅ done | `fem_nrnivmodl <dir>` parses each `.mod`, runs Sympy visitors, emits `IonicModel` subclass. NEURON 9.0.1 ships `neuron.nmodl` Python AST so no separate build needed. Validated end-to-end on `hh.mod`: generated `HhGenerated` produces V_m AP peaks within 5 mV of NEURON, V_e at probes matches cgx hand-written HH to 0.01–0.18 µV across r=15–150 µm. VERBATIM blocks raise NotImplementedError up front. |

Currently supported NEURON-style API: single `h.Section()`, `pas` / `hh` (built-in) and any `.mod`-defined mechanism via `fem_nrnivmodl`, one `IClamp`, `Vector.record(seg._ref_v)` and `h._ref_t`, `h.finitialize`/`h.continuerun`. The shim auto-configures FEM mesh resolution from NEURON's `sec.L` and `sec.nseg`. Anything else raises `NotImplementedError` with a pointer to the relevant milestone.

Roadmap from here: M5 = validate codegen on Mainen–Sejnowski 1996 channels (now mostly trivial — just `compile_mods` on their `.mod` files); M6.5 = HOC-based models drop-in via real NEURON as the parser; M7 = synapses (ExpSyn, NetStim, NetCon — adds NET_RECEIVE block handling to codegen); M8 = Blue Brain single-cell library validation. See [PROJECT_PLAN.md](./PROJECT_PLAN.md) for full milestone descriptions, the progress log, and what's explicitly *not* planned.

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

### NMODL parser for M6 (parsing custom `.mod` files)

To run published NEURON models that ship custom `.mod` files (Mainen–Sejnowski, BBP cell library, etc.), we need an NMODL parser with a Python AST. **As of 2026-04 this is solved**: NEURON 9.0.1 ships the BBP nmodl Python bindings as `neuron.nmodl`, including the sympy-based DERIVATIVE / KINETIC solvers (`SympySolverVisitor`, `KineticBlockVisitor`, `SympyConductanceVisitor`). No separate build needed — installing `neuron` from pip pulls in `_nmodl.cpython-*.so` and `libpywrapper.dylib`.

The standalone BBP nmodl repo (`BlueBrain/nmodl`) is now [unmaintained](https://github.com/BlueBrain/nmodl); development moved to [`neuronsimulator/nrn`](https://github.com/neuronsimulator/nrn). We track the version that ships with NEURON.

**One install gotcha:** `neuron.nmodl/__init__.py` defaults `NMODLHOME` to `<NRN_PREFIX>/share/nrn`, but the sympy visitors need `<NMODLHOME>/lib/libpywrapper.dylib`, which actually lives at `<NRN_PREFIX>/lib/libpywrapper.dylib`. `fem_neuron._codegen.nmodl_loader` sets `NMODLHOME=<NRN_PREFIX>` automatically before the first `import neuron.nmodl`, so this is invisible to users.

**Status (post-M6):** `from fem_neuron import h` works for the built-in mechanisms (`hh`, `pas`) plus any `.mod`-defined mechanism after running `fem_nrnivmodl`. Validated on `hh.mod` — peak V_m and probe V_e match the hand-written cgx baseline.

**Known M6 limitation: `VERBATIM` blocks won't be supported.** NMODL allows raw C code via `VERBATIM { ... } ENDVERBATIM`, used for cache initializations, calls to external C libraries (e.g. `random123` for stochastic gating), or unit conversions NMODL itself can't express. We can't translate these to Python automatically — they bypass the AST and assume NEURON's runtime ABI. The codegen will detect VERBATIM nodes and raise `NotImplementedError` pointing at the offending file/line; for affected channels you'd hand-port that one mechanism to a Python `IonicModel` subclass. Common cases: standard L5 PC channels (HH, M&S 1996, Hay 2011 in their canonical form) are clean. BBP cell library channels with random123-based stochastic gating are not.

### Compiling `.mod` files (replaces `nrnivmodl`)

In NEURON, `nrnivmodl` runs a C transpiler/compiler over a directory of `.mod` files and produces a shared library that gets loaded at runtime. fem_neuron's equivalent is a Python codegen: parse each `.mod`, walk the post-Sympy AST, and emit a Python file defining a `CGx ... IonicModel` subclass.

```bash
# In a directory containing one or more `.mod` files:
fem_nrnivmodl ./mods/
# → writes ./mods/_fem_neuron_generated/<suffix>.py for the FEM solver
# → also runs `nrnivmodl` to produce ./mods/<arch>/libnrnmech.{dylib,so}
#   for the HOC-side parser (so `insert <suffix>` works in HOC scripts)
```

(Equivalent to `python -m fem_neuron.compile_mods ./mods/` — the
`fem_nrnivmodl` console script is just a friendlier wrapper.)

**Compiled mechs are auto-discovered** — when the shim initializes, it walks the current working directory for `_fem_neuron_generated/` (matching `./_fem_neuron_generated/` and `./*/_fem_neuron_generated/`) and registers every `<suffix>.py` it finds, keyed by NMODL `SUFFIX`. The pattern mirrors NEURON's auto-detection of `./<arch>/.libs/libnrnmech.so` after `nrnivmodl`: compile once in your project dir, then your Python script just works.

```python
# Run from a directory that has _fem_neuron_generated/ either at top
# level or one subdirectory down — no h.load_mechanisms() needed.
from fem_neuron import h
sec = h.Section(name="soma")
sec.insert("CaT")           # whatever suffix the .mod file declared
sec.insert("hh")            # built-ins still work alongside generated ones
```

If the auto-discovery doesn't find the right directory (mechs in a non-CWD path, multiple parallel libraries, etc.), `h.load_mechanisms()` registers them explicitly:

```python
h.load_mechanisms("/path/to/library/_fem_neuron_generated")
```

The generated `.py` files are committed-friendly artifacts — easy to inspect, type-check, diff, and edit by hand if a mechanism needs a one-off fix. Re-running the codegen overwrites them; CI can verify regeneration is idempotent.

**What the codegen does, step by step:**
1. **Parse**: `neuron.nmodl.dsl.NmodlDriver` builds an AST.
2. **Symbolic rewrites**: `SympyConductanceVisitor` injects `CONDUCTANCE g_<chan> USEION <ion>` hints into BREAKPOINT; `SympySolverVisitor` solves DERIVATIVE-cnexp blocks into closed-form Rush–Larsen statements (`m = minf - (-m + minf) * exp(-dt/mtau)`); `KineticBlockVisitor` rewrites KINETIC blocks into ODE systems.
3. **Reject unsupported**: VERBATIM blocks raise `NotImplementedError` early with file/line info.
4. **Emit**: walk the post-rewrite AST, translate NMODL expressions to Python (`^` → `**`, `exp/fabs/...` → `np.*`, IF/ELSE on the same target → `np.where(...)`), and assemble:
   - `__init__` with the NMODL `PARAMETER` defaults exposed as keyword args (in NEURON units; the class also stores SI versions for use inside the FEM solve)
   - `_init` allocates a `dolfinx.fem.Function` per `STATE` variable on the membrane DG-0 space and runs the translated `INITIAL` block to set initial values
   - `_eval(ion_idx)` returns the per-ion current contribution as a UFL expression, routing the `NONSPECIFIC_CURRENT` (e.g. hh.mod's `il`) through a configurable carrier ion (default `Cl`)
   - `update_gating_variables` runs the translated post-Sympy `DERIVATIVE` block as a vectorized numpy substep, with V_m converted V → mV and dt converted s → ms at the boundary so the body stays unit-faithful to the source `.mod`
   - Module-level `vtrap`, `_rates`, etc. for any `FUNCTION` / `PROCEDURE` in the source

**Status (2026-04):** end-to-end pipeline lives at `fem_neuron._codegen` (parser, semantic layer, NMODL→Python translator, emitter). The `compile_mods` CLI ships and is validated against NEURON's bundled `hh.mod` and `passive.mod`. Generated `HhGenerated` produces V_m peaks/AHPs within ~5 mV of NEURON, V_e at 15–150 µm probes within 0.01–0.18 µV of cgx's hand-written `HodgkinHuxley`. See `experiments/m6_hh_generated_compare.py` and `m6_hh_generated_v_e_compare.py`.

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

For full FEM-vs-NEURON comparison drivers, see `experiments/m1_cable_compare.py` (passive) and `experiments/m3_hh_single_compartment.py` (HH).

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
- `experiments/` — runnable scripts; `figures/` are committed for review
- `tests/` — pytest suite
- `docs/` — design notes (EMI math, dependency evaluation)
- `PROJECT_PLAN.md` — the canonical roadmap, scope, and progress log

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2026 Vyassa Baratham.

The vendored [hherlyng/knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx)
under `src/fem_neuron/_vendor/cgx/` is also MIT (see its own `LICENSE` file).
Other runtime dependencies — NEURON (BSD), PETSc (BSD), gmsh (GPL, used via
its Python API), FEniCSx (LGPL) — are accessed through their public
interfaces only and don't affect this project's MIT licensing.
