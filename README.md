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

### Not yet supported (raises `NotImplementedError`)

- **Multi-section / branched topology.** `Section.connect(...)` is on the M4 roadmap; today the shim accepts exactly one `Section` per simulation.
- **Multiple IClamps.** One injection per run (M2 limitation).
- **Mechanisms beyond `pas`.** No HH (M3), no Mainen-Sejnowski channels (M5), no NMODL parsing (M6).
- **Synapses, NetCon, NetStim, ExpSyn.** All point processes other than IClamp are out of scope for v0.
- **HOC interpretation.** `h.load_file()` recognizes only `stdrun.hoc` as a no-op. Anything that loads a real HOC file (cell builder scripts, `Import3d_*` HOC objects) will not work — `h.load_file("import3d.hoc")` raises `NotImplementedError`. Real HOC interpretation would be massive engineering for marginal value; if you have HOC-based morphology, port the cell-construction code to Python first (modern BluePyOpt-style scripts already do this).
- **SWC / morphology loading.** Coming at M4 as a sibling Python module (`fem_neuron.morphology.load_swc`), not as part of `h.Import3d_*`.
- **`h.Vector()` arithmetic / time-stepping under your own control.** Vectors here are pure recording sinks; no hooks for `cvode`, `h.frecord_init`, `Vector.play`, etc.
- **Distributed (`ParallelContext`) simulation.** Single-process only at M2; MPI parallelism lands at M4.5.

The full list of unimplemented surface lives in the docstring of `src/fem_neuron/_h.py`. Anything you call that we don't support raises `NotImplementedError` with a pointer to the project plan, so you'll get a clear signal rather than mysterious behavior.

### What "drop-in" really means

This project is **not** trying to be a literal drop-in replacement for *every* NEURON script. NEURON has 30+ years of accumulated API. We're targeting the subset of Python NEURON usage that:

1. Builds geometry programmatically (Pattern 3 in NEURON terminology — single `Section()` calls + `connect`),
2. Inserts mechanisms via `insert("name")`,
3. Uses `IClamp` and `Vector.record` for stimulation and recording,
4. Drives the simulation with `h.finitialize`/`h.continuerun`.

That subset covers most modern compartmental-modeling workflows that aren't tied to HOC or to the GUI. If your script does that, the swap is a one-line change. If your script depends on HOC files, GUI tools, NetCon-based synapse networks, or arbitrary NMODL channels, you'll need to either port to the supported subset (workable for many cases) or wait for milestones M3+.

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
