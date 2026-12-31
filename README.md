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

**fem_neuron is research-quality.** It matches NEURON on simplified
geometries, and as of December 2026 a realistic pt3d-reconstructed cell
(Mainen & Sejnowski 1996 L4 stellate, 87 sections, paper channel
densities) fires an action potential that tracks NEURON's. Larger
BBP-style cells (Hay et al. 2011 L5 pyramidal) are the current frontier.
Side-by-side plots for every scenario are in
[`docs/comparisons.md`](docs/comparisons.md), and what the FEM shows that
the cable equation can't is tracked in
[`docs/fem_vs_cable.md`](docs/fem_vs_cable.md). Everything tried, failures
included, is in the [journal](docs/journal.md):

**Membrane potential**

![NEURON vs fem_neuron summary](docs/figs/comparison_summary.png)

**Extracellular potential**, at each scenario's nearest probe, and its size
against distance:

![Extracellular potentials, NEURON vs fem_neuron](docs/figs/ecp_summary.png)

V_e mostly follows NEURON's line-source estimate, usually 3–20% smaller, part
of which is our mesh. The clearest differences are physical: the cell body
shadowing the axon's signal (j7), and a slow shift left by ion diffusion after
each spike (HH single compartment).

### Works

| Scenario | Result |
|---|---|
| Passive cylinder | V_m within 0.03 mV of NEURON; V_e 0.89–0.93× the line-source estimate from 6 to 180 µm |
| Single-compartment HH | AP peaks at +38.6 mV at the same time step as NEURON |
| HH cable | Propagating AP within 0.23 mV of NEURON throughout; V_e 0.87–0.97× the line-source estimate from 4 to 300 µm |
| FEM-direct V_e validation | LSA on FEM i_mem and LSA on NEURON i_mem agree within 5–7% across r=6 µm to 900 µm |
| Two-section straight cable | Composes into single-equivalent cable; FEM matches to <0.5 mV. Fat soma + thin axon: within 0.1 mV at the soma and axon, 0.3 mV just past the joint |
| Y-junction branched mesh | Symmetric IClamp passes symmetry to <0.1 mV; V_e tracks LSA within 1–4% near-field |
| M&S channels on a cylinder | Paper iseg densities (gNa = 3 S/cm²): AP peak and AHP match NEURON to 0.1 mV |
| **M&S 1996 j7** (87 sections, 6 NMODL channels, HOC-loaded) | 1 nA somatic step: initial-segment AP peaks at +57.3 mV (NEURON +57.2) at the same time step, AHP −74.9 vs −75.0 mV; soma peaks at +35.5 mV (NEURON +38.4). The paper's fig1b protocol (0.07 nA) gives one matching AP, 3.3 ms early after a 30 ms ramp to threshold. V_e matches the line-source estimate within 9% before the spike; during it, the soma shadows the axon's V_e by up to 60% on its far side, which line sources miss (Hay's soma casts almost no shadow). See `docs/comparisons.md` for what remains |
| NMODL → Python codegen | `fem_nrnivmodl` translates HH, M&S 1996 and all 13 Hay 2011 / BBP-style `.mod` files (Q10 `tadj` factors, Ca currents, NONSPECIFIC currents such as Ih, ion-concentration STATEs such as CaDynamics_E2) |

### Open problems

| Scenario | Status |
|---|---|
| Hay 2011 L5 pyramidal (196 sections) | HOC + Import3d ingest, codegen and meshing work (one connected ICS volume, ~400K tets). FEM fires one AP like NEURON: soma +38.0 vs +39.5 mV, 0.10 ms late; 98% of basal and 94% of apical sections peak within 5 mV. The apical dendrite peaks at −20.7 vs −25.0 mV, but NEURON gives −20.7 with a 5× smaller time step. V_e is 0.74–0.89× the line-source estimate, on a mesh that recovers 80–88% of a known current |
| BBP L5 TTPC1 pyramidal (239 sections, Neocortical Microcircuit portal) | One AP like NEURON: soma +38.0 vs +38.4 mV, one 0.025 ms time step late (none against NEURON with 9× the segments); 99% of basal and 100% of apical sections peak within 5 mV. One basal dendrite is still 11 mV off |
| Spike timing | On the reconstructed cells spikes come up to 0.1 ms off NEURON's for strong stimuli, and 3.3 ms early on j7 after a 30 ms ramp to threshold. The 25 µs time step causes about half of j7's 3.7 mV soma peak error |
| Per-segment channel gradients | Membrane tags are per section, so distance-dependent densities (Hay's Ih, Ca hot zone) are averaged over each section |
| Cost | j7 takes ~35 s per 25 µs step with the MUMPS direct solver (see "How fast is it?") |

**Note on older results.** Before December 2026, every multi-section
cell with per-section mechanisms advanced all channel gates once per
*section* per step, and the generated currents omitted Q10 `tadj`
factors and Ca currents. That — not the mesher or the time-stepping
scheme, as earlier versions of this README claimed — is why realistic
cells failed to fire.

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

For full FEM-vs-NEURON comparison drivers, see `comparisons/`:
`passive_cylinder`, `two_section`, `hh_single`, `hh_cylinder`,
`ms_iseg_cylinder` (M&S channels on a cylinder), `ms_j7` / `ms_j7_diag`
(M&S 1996 reconstructed cell), `hay2011` (Hay 2011 L5 pyramidal) and
`bbp_l5_ttpc1` (Blue Brain L5 thick-tufted pyramidal; CC BY-NC-SA).
The realistic-cell scenarios fetch their models with a one-off `python comparisons/<name>/setup.py`. Run any with:

```bash
python comparisons/runner.py <scenario_name>
```

## How fast is it?

Slow by NEURON standards — that's the cost of 3D EMI vs a 1D cable.
Single-process wall times on an 8-core laptop (dt = 25 µs):

| Scenario | Simulated | NEURON | fem_neuron |
|---|---|---|---|
| Passive cylinder | 50 ms | 14 ms | 19 min |
| HH single compartment | 30 ms | 14 ms | 35 min |
| M&S j7 (87 sections, ~30K vertices) | 5 ms | 44 ms | 2.0 h |

For active cells the LHS matrix must be reassembled (and MUMPS
refactored) whenever the gating conductances move. Reusing it on a
fixed stride diverges at AP onset; `solver.reassemble_lhs_dv_mV`
reuses it only while the membrane is quiet (see
[`docs/configuration.md`](docs/configuration.md)).

## Configuration

All knobs are in `fem_neuron.config.config`. See
[`docs/configuration.md`](docs/configuration.md) for the full reference.
The most-relevant ones:

- `solver.direct_solver` — use MUMPS direct factorization (default
  False; True is needed for cells with >10 sections to avoid
  iterative-solver convergence failures).
- `solver.cn_implicit_g` — linearized-implicit channel-conductance LHS
  term (NEURON likewise puts each channel's di/dv in its matrix). Default True; required for
  HH-style channels at vanilla densities.
- `bio.axial_conductivity_scale` — multiplier on ion diffusion
  coefficients (D_Na, D_K, D_Cl). cgx's textbook D values give
  σ_i ≈ 1 S/m (≈ NEURON's Ra=100 Ω·cm); 0.53 matches Ra=150 Ω·cm on the
  two-section calibration.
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

## License

MIT — see [`LICENSE`](LICENSE). The vendored
[hherlyng/knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx) under
`src/fem_neuron/_vendor/cgx/` is also MIT and ships with its own `LICENSE`.
