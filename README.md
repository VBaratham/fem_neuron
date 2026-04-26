# fem_neuron

A drop-in replacement for the [NEURON](https://neuron.yale.edu/) simulator that solves a 3D finite element model (EMI: Extracellular/Membrane/Intracellular) on a mesh derived from the cell morphology, instead of the 1D cable equation.

The goal is self-consistent intra- and extracellular potential simulation for realistic morphologies — without the line-source approximation that LFPy and similar tools use.

```python
from fem_neuron import h   # instead of `from neuron import h`
# ... a *carefully-scoped subset* of NEURON Python scripts works unchanged ...
```

**Status:** Early development. See [PROJECT_PLAN.md](./PROJECT_PLAN.md) for milestones, scope, and known gaps.

## Converting NEURON scripts to fem_neuron

The `from fem_neuron import h` swap is the *only* line that changes — but the supported API surface is intentionally narrow at this stage of the project. Most modern Python NEURON scripts that hand-build geometry will work; HOC-based scripts will not.

### Currently supported (M2, single-cell passive)

```python
from fem_neuron import h
h.load_file("stdrun.hoc")             # no-op; only this filename is recognized

# Single Section — no branching yet
sec = h.Section(name="cyl")
sec.L = 1000.0                         # µm
sec.diam = 10.0                        # µm
sec.Ra = 100.0                         # Ω·cm
sec.cm = 1.0                           # µF/cm²
sec.nseg = 101                         # accepted but largely advisory in 3D

# Passive leak — only mechanism currently supported
sec.insert("pas")
for seg in sec:
    seg.pas.g = 1e-4                   # S/cm²
    seg.pas.e = -70.0                  # mV

# IClamp — at most one per simulation
clamp = h.IClamp(sec(0.0))
clamp.delay = 0.0                      # ms
clamp.dur = 60.0                       # ms
clamp.amp = 0.5                        # nA

# Recording — at sec(x)._ref_v and h._ref_t
v_vec = h.Vector().record(sec(0.5)._ref_v)
t_vec = h.Vector().record(h._ref_t)

# Simulation
h.dt = 0.5                             # ms
h.finitialize(-70.0)                   # mV
h.continuerun(60.0)                    # ms

# Read results
print(v_vec.to_python())               # list of V_m values, mV
print(t_vec.to_python())               # list of times, ms
```

### Not yet supported in M2, but planned for later milestones

| Feature | Milestone | Notes |
|---|---|---|
| HH and other voltage-gated channels | M3, M5 | M3 hand-ports HH; M5 covers Mainen-Sejnowski (Na, K, Ca, KCa) |
| **Arbitrary `.mod` files** | M6 | BlueBrain `nmodl` parser → codegen. Required for true drop-in. |
| Multi-section / branched topology | M4 | `Section.connect()` |
| **SWC morphology + `Import3d_*` HOC wrappers** | M4 | Two layers: a clean Python API (`fem_neuron.morphology.load_swc`) and HOC-compatible wrappers (`h.Import3d_SWC_read`, `h.Import3d_GUI`, `h.Import3d_Neurolucida3`) that delegate to it. Both produce the same `_Section` topology — Python API for new code, HOC wrappers for drop-in compat with existing scripts. |
| **Synapses (ExpSyn, NetStim, NetCon)** | M7 | Unlocks 2-cell + small-network simulations |
| Multiple IClamps | M2-extension | Trivial; just need to plumb |
| MPI parallelism | M4.5 | Required before M5 (realistic morphologies) is tractable |

### HOC-based models — the "adopt from NEURON" plan (M6.5)

Many canonical published models — Hay 2011 L5 PC, Mainen-Sejnowski 1996, BBP cells, most of ModelDB — are HOC-based. We're not writing a HOC interpreter (way too much engineering). Instead, the planned workflow at M6.5 is:

```python
from neuron import h as real_neuron_h
real_neuron_h.load_file("hay_model.hoc")     # let real NEURON parse the HOC

import fem_neuron
sections = fem_neuron.adopt_from_neuron()    # walk h.allsec(), copy to fem_neuron Sections
# run from here using fem_neuron's FEM stack — no HOC needed afterward
```

We use real NEURON as the HOC parser; afterward, the simulation runs on our FEM. This covers HOC-template models (the majority of the published long tail) with ~200-500 lines of glue rather than an interpreter. M4's `Import3d_*` wrappers cover the simpler case of "HOC-loaded SWC morphology"; M6.5 covers full HOC cell-construction code.

### Not planned, period

- **Full HOC interpreter at runtime.** See M6.5 above for the workaround.
- **GUI tools** (`PlotShape`, NEURON main window). Out of scope, probably forever.
- **`cvode` (variable timestep).** Doesn't fit naturally with FEM time-stepping; FEM linear solve dominates anyway.
- **Bit-for-bit reproduction of NEURON's RNG / random streams.** Stochastic models won't match NEURON exactly.
- **ParallelContext / 100+-cell networks.** Out of scope on compute grounds — full 3D EMI for large networks is HPC-scale and impractical regardless of API support. Small networks (2-10 cells) at M7 are realistic.

The full list of unimplemented surface lives in the docstring of `src/fem_neuron/_h.py`. Anything you call that we don't support raises `NotImplementedError` with a pointer to the project plan, so you'll get a clear signal rather than mysterious behavior.

### What "drop-in" really means — long term

The project's **long-term goal** is genuine drop-in for the bulk of published Python-NEURON model code, including:
- Modern Python scripts that build geometry programmatically (Pattern 3) — works at M2.
- HOC-based scripts that load morphology via `Import3d_*` — works at M4.
- Arbitrary `.mod`-defined channels — works at M6.
- Small synaptic networks (NetCon, NetStim, ExpSyn) — works at M7.
- Published cell models from BBP / ModelDB — works at M8 (validation milestone).

The **short-term scope** (what works *today*, M2) is intentionally narrow — single passive cylinder, no channels, no synapses, no HOC. As milestones land, the supported surface grows.

If your script depends on features in the "Not yet supported" table, you have two paths: wait for the relevant milestone, or port the affected code by hand to a supported equivalent. We'll provide migration recipes in this README as each milestone lands.

### How fast is it?

Slow, by NEURON standards — that's a fundamental cost of switching from 1D cable to 3D EMI. The M1 cylinder simulation (60 ms of model time on a 1000µm × 10µm cable) takes minutes-to-tens-of-minutes vs sub-second in NEURON. The project's value is **physically accurate extracellular potential**, not speed; see the "Performance parity" entry in [PROJECT_PLAN.md](./PROJECT_PLAN.md) for the full performance discussion and optimization roadmap.

## Environment

Core dependencies:

- **FEniCSx** (`dolfinx`) — the FEM library
- **Gmsh** — mesh generation
- **NumPy / SciPy**
- **NEURON** (optional, for validation comparisons)

`dolfinx` is best installed from conda-forge (the pip wheels are fragile, especially on macOS). The project env is `fem_neuron-env`:

```bash
conda activate fem_neuron-env
pip install -e .[dev]
```

Verify:

```bash
python -c "import dolfinx, multiphenicsx, neuron, gmsh; print(dolfinx.__version__)"
pytest
```

Recreate from scratch:

```bash
conda create -n fem_neuron-env -c conda-forge python=3.11 fenics-dolfinx=0.9 \
    mpich gmsh python-gmsh pyvista nanobind scikit-build-core ninja cmake
conda run -n fem_neuron-env pip install --no-build-isolation "multiphenicsx==0.3.9"
conda run -n fem_neuron-env pip install neuron pyyaml
conda run -n fem_neuron-env pip install -e ".[dev]"
```

**Why these versions?** Python 3.12+ triggers a nanobind binding bug in multiphenicsx (both 0.3.9 and 0.4.dev1) that rejects every Python sequence type for `Sequence[int]`. Python 3.11 is the working baseline. dolfinx is pinned to 0.9 because multiphenicsx 0.3.9 (the released version) requires `<0.10`, and 0.4.dev1 (which targets 0.10) has the same Python-3.12 bug plus additional dev-binding issues. Track upstream for a fix; revisit when multiphenicsx ships a 0.4 release that supports both dolfinx 0.10 and Python 3.12+. See `docs/dependencies_eval.md` and task #12 history.

`--no-build-isolation` is required because multiphenicsx's PyPI source needs `fenics-dolfinx` headers at build time, and `fenics-dolfinx` only exists on conda-forge — pip would otherwise try (and fail) to fetch it from PyPI.
