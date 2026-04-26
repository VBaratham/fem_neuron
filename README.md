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

### HOC-based models — drop-in via M6.5

Many canonical published models — Hay 2011 L5 PC, Mainen-Sejnowski 1996, BBP cells, most of ModelDB — are HOC-based. **Once M6.5 lands, these run drop-in too** — your script stays unchanged:

```python
# original NEURON script
from neuron import h
h.load_file("hay_model.hoc")
# ... use the loaded cell, run simulation, ...

# with fem_neuron — only this line changes
from fem_neuron import h
h.load_file("hay_model.hoc")
# ... rest of the script works as before, but runs on our FEM stack
```

What happens behind the scenes when you call `h.load_file("hay_model.hoc")` on our shim:

1. Our `h` recognizes it's a real HOC file (not just `stdrun.hoc`).
2. Internally, it imports real NEURON, calls real NEURON's `h.load_file()`, and lets NEURON's HOC interpreter parse and execute the file — creating Sections inside NEURON's runtime.
3. We then walk NEURON's `h.allsec()` tree and *adopt* the resulting topology + mechanism state into our own shim. NEURON's role ends there.
4. From the user's perspective, after `h.load_file()` returns, our `h` has all the sections and mechanisms the HOC code created. Subsequent calls (`h.IClamp(sec(0))`, `h.Vector().record(...)`, `h.continuerun(...)`) work exactly like the M2 single-cylinder example, just on a more complex cell.

So there's no "use real NEURON to parse, then switch back to fem_neuron" gymnastics in the user's script — that machinery is hidden inside our `h.load_file()`. We use NEURON as a parser internally because writing a HOC interpreter from scratch is massive engineering; that choice doesn't leak through the API.

This works for the bulk of HOC-based published models. Truly pathological HOC scripts (heavy use of HOC's GUI, file I/O for runtime configuration, custom HOC procedures called from Python) might still need manual translation, but the common case — HOC files that build a cell template — is fully covered.

### Not planned, period

- **Full HOC interpreter at runtime.** We use real NEURON as our HOC parser instead — see M6.5 above. The user never sees this.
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
