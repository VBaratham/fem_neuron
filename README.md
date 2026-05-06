# fem_neuron

A drop-in NEURON replacement that solves a 3D finite-element KNP-EMI model
for self-consistent intra- and extracellular potentials — without resorting
to the line-source approximation.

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

NEURON's cable equation gives V_m along a 1D tree of cylinders. The standard
practice is to reconstruct extracellular potential post-hoc with the
**line-source approximation** (LSA): each compartment's transmembrane current
is treated as a uniform line source in an infinite homogeneous medium.
That's fine in the far field but breaks down close to the membrane —
exactly where dense MEAs, near-field LFPs, and ephaptic coupling live.

`fem_neuron` solves the **full 3D Extracellular/Membrane/Intracellular
(KNP-EMI) PDE system** on a mesh derived from cell morphology, giving
physically self-consistent V_i and V_e everywhere in the volume. You write
a normal NEURON Python script; the simulation runs on FEM under the hood.

## Status — what works, what doesn't

**fem_neuron is research-quality and works well on simplified geometries
(single cylinders, two-section cables, simple Y-junctions). It does NOT
yet work on realistic morphologies reconstructed from pt3d-traced cells.**

### Works

| Scenario | Result |
|---|---|
| Passive cylinder | V_m at sec(0) matches NEURON within 0.3 mV (graded mesh + 2 mm box) |
| Single-section HH | Action potential peaks/AHP match NEURON to ~2-3 mV with reversal potentials aligned |
| FEM-direct V_e validation | LSA on FEM i_mem and LSA on NEURON i_mem agree within 5–7% across r=6 µm to 900 µm |
| Two-section straight cable | Composes into single-equivalent cable; FEM matches to <0.5 mV |
| Y-junction branched mesh | Symmetric IClamp passes symmetry to <0.1 mV; V_e tracks LSA within 1–4% near-field |
| NMODL → Python codegen | `fem_nrnivmodl` parses standard `.mod` files (HH, passive, etc.); validated end-to-end on hh.mod |

### Does NOT work yet

| Scenario | Symptom | Diagnosis |
|---|---|---|
| Realistic cells from pt3d morphology (Mainen–Sejnowski 1996, BBP cells) | AP fails to fire; V_iseg-V_soma transient gradient up to 25 mV that takes ms to equilibrate | The boolean-fuse mesher (chain of polygonal-prism primitives + gmsh OCC fuse) leaves internal interfaces between sections that don't transmit charge fast enough for the cable equation to behave NEURON-like. Refining h_membrane doesn't fix it (verified empirically). |

The honest takeaway: **realistic, pt3d-reconstructed neurons are
currently too difficult to mesh at adequate quality** for the FEM
solve to match NEURON's compartmental cable physics. This is the
core open problem; the rest of the stack (HH integration, codegen,
LSA-vs-FEM validation, V_e accuracy on simple geometries) works.

A skeleton-based generalized-cylinder mesher — defining one
continuous tube along the cell's pt3d skeleton with smooth diameter
interpolation, no boolean-fuse junction artifacts — would likely
solve this, but is substantial future work.

## Install

```bash
conda activate fem_neuron-env
pip install -e .[dev]
pytest
```

To recreate the env from scratch (Python 3.11 + dolfinx 0.9 +
multiphenicsx 0.3.9 — these specific versions are pinned because of a
nanobind binding bug at 0.4.dev1 / Python 3.12+):

```bash
conda create -n fem_neuron-env -c conda-forge python=3.11 fenics-dolfinx=0.9 \
    mpich gmsh python-gmsh pyvista nanobind scikit-build-core ninja cmake
conda run -n fem_neuron-env pip install --no-build-isolation "multiphenicsx==0.3.9"
conda run -n fem_neuron-env pip install neuron pyyaml
conda run -n fem_neuron-env pip install -e ".[dev]"
```

### Compiling `.mod` files (replaces `nrnivmodl`)

NEURON's `nrnivmodl` runs a C transpiler over a directory of `.mod` files.
fem_neuron's equivalent is a Python codegen: parse each `.mod`, walk the
post-Sympy AST, and emit a Python file defining a `cgx`-style `IonicModel`
subclass.

```bash
fem_nrnivmodl ./mods/
# → writes ./mods/_fem_neuron_generated/<suffix>.py for the FEM solver
# → also runs `nrnivmodl` to produce ./mods/<arch>/libnrnmech.{dylib,so}
#   for the HOC-side parser (so `insert <suffix>` works in HOC scripts)
```

(Equivalent to `python -m fem_neuron.compile_mods ./mods/`.)

**Compiled mechs are auto-discovered** — when the shim initializes, it
walks the current working directory for `_fem_neuron_generated/`
(matching `./_fem_neuron_generated/` and `./*/_fem_neuron_generated/`)
and registers every `<suffix>.py` it finds, keyed by NMODL `SUFFIX`.

```python
from fem_neuron import h
sec = h.Section(name="soma")
sec.insert("CaT")           # whatever suffix the .mod file declared
sec.insert("hh")            # built-ins still work alongside generated ones
```

If auto-discovery doesn't find the right directory, use:

```python
h.load_mechanisms("/path/to/library/_fem_neuron_generated")
```

The generated `.py` files are commit-friendly artifacts — easy to
inspect, type-check, diff, and edit by hand if a mechanism needs a
one-off fix.

**Known limitation: `VERBATIM` blocks aren't supported.** NMODL allows
raw C code via `VERBATIM { ... } ENDVERBATIM`. The codegen detects
VERBATIM nodes and raises `NotImplementedError` pointing at the
offending file/line. Standard channels (HH, M&S 1996, Hay 2011 in
their canonical form) are clean; BBP cell library channels with
random123-based stochastic gating are not.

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

For full FEM-vs-NEURON comparison drivers, see `comparisons/hh_single/`
(HH single compartment), `comparisons/hh_cylinder/` (HH cable),
`comparisons/passive_cylinder/` (passive), and
`comparisons/two_section/` (two-section cable). Run any with:

```bash
python comparisons/runner.py <scenario_name>
```

## How fast is it?

Slow by NEURON standards. A 60 ms passive-cylinder simulation
(1000 µm × 10 µm cable) takes minutes-to-tens-of-minutes versus
sub-second in NEURON — that's the cost of 3D EMI vs 1D cable. The
project's value is V_e accuracy on simplified geometries, not speed.

## Configuration

All knobs are in `fem_neuron.config.config`. See
[`docs/configuration.md`](docs/configuration.md) for the full reference.
The most-relevant ones:

- `solver.direct_solver` — use MUMPS direct factorization (default
  False; True is needed for cells with >10 sections to avoid
  iterative-solver convergence failures).
- `solver.cn_implicit_g` — linearized-implicit channel-conductance LHS
  term, matching NEURON's CN scheme. Default True; required for
  HH-style channels at vanilla densities.
- `bio.axial_conductivity_scale` — multiplier on ion diffusion
  coefficients (D_Na, D_K, D_Cl). cgx's textbook D values give
  σ_i ≈ 1 S/m; ~0.65 matches NEURON's Ra=150 Ω·cm.
- `mesh.ecs_pad_um` — outer ECS box padding around the cell. Smaller
  is faster but biases V_e via Dirichlet boundary; ≥ 5× outer probe
  radius is the rule of thumb.

## Repo layout

- `src/fem_neuron/` — the package; `_h.py` is the NEURON-style facade
- `src/fem_neuron/_codegen/` — NMODL → Python emitter
- `src/fem_neuron/mesh/` — gmsh-based mesh builders
- `src/fem_neuron/_validation/` — analytic cable + NEURON reference + comparison harness
- `src/fem_neuron/_vendor/cgx/` — vendored [hherlyng/knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx) (MIT). See [`src/fem_neuron/_vendor/cgx/PATCHES.md`](src/fem_neuron/_vendor/cgx/PATCHES.md) for our local modifications.
- `comparisons/` — FEM-vs-NEURON runnable validation scenarios
- `tests/` — pytest suite
- `docs/` — design notes (EMI math, configuration, dependency evaluation)

## What's not in scope

- GUI tools, `cvode`, bit-for-bit RNG reproduction
- Full HOC interpreter at runtime (we use real NEURON as the parser internally — invisible to users)
- Large network simulations — physically out-of-reach with full 3D EMI
- Realistic-cell V_m matching to NEURON — see "Status" above

## License

MIT — see [`LICENSE`](LICENSE). The vendored
[hherlyng/knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx) under
`src/fem_neuron/_vendor/cgx/` is also MIT and ships with its own `LICENSE`.
