# Configurable modeling decisions

## Why this exists

`fem_neuron` is a 3D FEM replacement for NEURON's 1D cable equation. NEURON
made a small number of modeling and numerical choices and stuck with them
for 30 years; everyone in computational neuroscience has internalized
those defaults. Our 3D FEM solve forces additional choices that NEURON
never had to make — geometry primitives at branch points, ECS box
handling, per-ion vs nonspecific leaks under KNP-EMI, etc. — and
reasonable modelers will disagree on the right answers.

Right now most of these decisions are baked into `fem_neuron`'s code
with one of the choices hardcoded. That gives a clean default but it
locks out research workflows where the default is wrong for the
question being asked. The goal of this document is to:

1. **Catalog** the modeling decisions baked into the codebase today.
2. **Propose a config mechanism** that surfaces them as user-tunable
   options, with sensible defaults preserved.
3. **Note interactions** — where one option only makes sense paired
   with another, or where an option silently changes biophysics.

Implementation order: the catalog below is sorted roughly by how often
a modeler will hit it. We don't need to expose everything at once;
each decision can graduate from "hardcoded" to "documented option"
as the use case arises.

## Proposed config mechanism

Two layers, mirroring NEURON's split between `h.<global>` parameters
and per-Section attributes:

### 1. Process-global options: `fem_neuron.config`

A nested namespace of options that affect the FEM solve, mesher, or
codegen pipeline. Set before the model is built. Example:

```python
from fem_neuron import h, config

config.mesh.primitive_shape = "swept_polygonal_prism"  # default: "cylinder_cone"
config.mesh.cross_section_n = 16                       # default: 12
config.mesh.short_section_threshold_um = 1.5           # default: tied to h_membrane
config.mesh.short_section_handling = "merge_into_parent"  # or "drop", "refine_local"
config.mesh.disconnected_ics_max_bridge_um = 1.0       # default: 0.0 (no bridging)

config.codegen.verbatim_handling = "raise"             # or "warn_skip"
config.codegen.derivative_method_default = "forward_euler"  # or "backward_euler"

config.solver.ksp_rtol = 1e-8                          # KNP-EMI floor; tighter is OK
config.solver.time_steps_ODE = 25                      # gating-variable substeps per FEM step

config.bio.hh_reversal_source = "cgx_nernst"           # or "neuron_fixed"
config.bio.hh_leak_model = "cgx_per_ion"               # or "neuron_nonspecific" or "both"
config.bio.nonspecific_carrier_ion = "Cl"              # default carrier for hh.mod-style il

# … then build the model normally
sec = h.Section("soma")
sec.insert("hh")
h.run()
```

Implementation: `fem_neuron.config` is a singleton `dataclass` with
nested dataclass children. Setting attributes mutates the singleton.
Reading happens lazily inside the solver / mesher / codegen — they
read from `config` at the moment they need the value, not at module
import. That way a user setting `config.mesh.cross_section_n = 24`
after `from fem_neuron import h` still takes effect.

The validation layer rejects unknown attribute names (typo guard) and
checks values against an enum of valid options where applicable.

### 2. Per-section / per-cell options

Some decisions vary across sections of one cell — a soma might want
`cross_section_n=24` (smooth-looking, low area error) while distal
dendrites want `n=8` (cheaper to mesh). These hang off the
`_Section` object, optional, and override the global default when set:

```python
sec = h.Section("soma")
sec.fem.cross_section_n = 24       # override global for this section only
```

The shim already exposes `sec.L`, `sec.diam`, `sec.Ra`, `sec.cm` —
adding `sec.fem.<option>` follows the same pattern.

### 3. Validation and option interaction

Some options only make sense together. The config layer rejects
combinations with a clear error:

- `mesh.primitive_shape == "swept_polygonal_prism"` requires
  `mesh.cross_section_n >= 6` (smaller polygons not implemented).
- `mesh.short_section_handling == "refine_local"` requires
  `mesh.locally_finer_h_membrane_um` to be set.
- `bio.hh_leak_model == "neuron_nonspecific"` plus a small mesh may
  cause AP failure-to-fire (documented).

Each option has metadata: `default`, `valid_values`, `requires`,
`affects` (downstream pieces that will pick up the change). The
validation layer can also emit a warning when a non-default option
combination might silently change correctness — e.g., changing
`hh_reversal_source` mid-session.

---

## Decisions catalog

Sorted into categories. Each item lists:

- **What:** what the decision is
- **Today:** what `fem_neuron` does
- **Alternatives:** other reasonable choices
- **Trade-offs:** what changes when you change the option
- **Effort:** rough size of exposing this as a user option

### A. Geometry / mesher (highest-impact decisions)

#### A.1. Mesh primitive shape

- **What:** Each NEURON section's geometry is built from one or more
  3D primitives. Today: `gmsh.occ.addCylinder` (uniform diameter) or
  `gmsh.occ.addCone` (tapered). Both have curved lateral surfaces
  with periodic parameterization, which gmsh fails to mesh on dense
  reconstructed morphologies (M&S j7).
- **Today:** `cylinder_cone`. Periodic-surface failures on real cells.
- **Alternatives:**
  - `polygonal_prism` (regular N-gon extruded along section axis;
    lateral surface = N flat trapezoids; non-periodic; ~1% area error
    at N=12; angled-junction wedges from per-segment polygon planes)
  - `swept_polygonal_prism` (polygon perpendicular to averaged in/out
    tangent at each pt3d point, sharing vertices across adjacent
    polygons; smooth handling of internal pt3d angles; junction
    wedges only at branch points)
  - `swept_polygonal_prism_with_sphere_joints` (the above + small
    sphere at each branch point to absorb angle changes)
- **Trade-offs:** flat-surface primitives unblock M&S-class
  reconstructions but introduce sub-percent surface-area error and
  need a polygon-orientation policy.
- **Effort:** 1–3 days depending on which prism flavor.

#### A.2. Small-diameter section handling

- **What:** Sections whose diameter is below the mesh resolution
  (`h_membrane`) produce sliver tets or mesh failure. Many real
  morphologies have axon segments down to 0.36 µm.
- **Today:** No special handling — gmsh fails.
- **Alternatives:**
  - `refine_local` — set `h_local = diam/3` near these sections via a
    second distance field. Mesh-count grows linearly with thin-section
    length; KSP convergence may degrade due to high-aspect tets in
    the transition zone.
  - `inflate` — set `diam = max(d, threshold)` and scale per-area
    channel densities by `original_d / threshold`. Preserves total
    membrane conductance and AP shape; breaks ICS volume (scales as
    d²) so concentration dynamics are diluted ~16× for a 4× inflation.
    Bad for Ca-dependent K coupling (e.g., M&S `kca` reads `cad`'s
    sub-membrane shell).
  - `skip` — drop the section entirely. Topology breaks if the
    section has children (children become orphans).
- **Trade-offs:** see above. No free lunch — pick based on what
  matters for the simulation.
- **Effort:** ~1 day per option; user-config to switch between.

#### A.3. Sub-mesh-length section handling (L < h_membrane)

- **What:** Sections shorter than one mesh element (e.g., M&S's
  `leakyseal` with L=0.1 µm) are too small for the mesher to resolve.
- **Today:** `merge_into_parent` — drop the section, append its
  terminal pt3d to the kept ancestor's polyline. Topology preserved;
  the dropped section's mechanisms are absorbed into the parent's
  domain (electrically negligible at sub-µm scale).
- **Alternatives:**
  - `drop_and_warn` — eliminate without merge. Risks geometric gaps;
    children connect to a now-disconnected parent.
  - `refine_local` — finer h locally so the section IS mesh-able.
    Justified only if the section has electrically meaningful behavior
    at sub-µm scale (rare).
- **Trade-offs:** `merge_into_parent` is right for placeholder
  sections (NEURON modelers add them for parameter-target access,
  not signal). Modelers explicitly representing nodes-of-Ranvier
  with L=1 µm and signal-relevant gating need `refine_local`.
- **Effort:** today's default is in place; adding `refine_local` is
  ~half a day.

#### A.4. Disconnected ICS components

- **What:** NEURON's `connect` is purely topological — sections may
  occupy any 3D position, so `connect` order doesn't guarantee
  geometric continuity. After gmsh `fuse`, M&S j7 produced 3
  disconnected ICS components.
- **Today:** Multi-component ICS support — accept whatever `fuse`
  produces, treat all volumes except the largest as ICS sub-domains.
  No inter-component axial coupling; biophysics under-counts axial
  current across the gaps.
- **Alternatives:**
  - `bridge_close_components` — when topologically-adjacent sections
    are within `disconnected_ics_max_bridge_um` of each other, insert
    a thin connector cone. Beyond that distance, fall back to
    multi-component-with-warning.
  - `error` — refuse to mesh a cell with disconnected components. Good
    for production-quality runs; bad for exploration.
  - `cgx_implicit_coupling` (long-term) — keep components disconnected
    in the mesh but add inter-component axial conductance terms in
    cgx's variational form, parameterized by topological-connect
    distance. Faithful but invasive cgx refactor.
- **Trade-offs:** today's default lets cells run without
  intervention but silently under-counts axial current. Bridging
  fixes the under-counting for "close" disconnections. Most published
  reconstructions have small gaps from limited axial sampling
  resolution; bridging would catch those.
- **Effort:** bridging is ~1 day; cgx implicit coupling is 1+ week.

#### A.5. Mesh resolution defaults

- **What:** `h_membrane` (target tet edge near membrane), `h_outer`
  (target tet edge in bulk ECS), `ecs_pad_um` (ECS box pad beyond cell
  bounding box), `grade_distance_um` (transition zone width).
- **Today:** 1.5 / 80 / 200 / 200 µm. Tuned for our M3.5 V_e
  validation on a single 1-mm cylinder.
- **Alternatives:** modelers with thin axons need smaller `h_membrane`;
  modelers running V_m-only (not V_e) can use much coarser ECS;
  modelers comparing to MEA recordings need `ecs_pad` ≥ MEA depth.
- **Trade-offs:** smaller h_membrane → more cells → higher accuracy
  + more memory + slower solve. The defaults assume full V_e quality
  is worth the cost; many users won't need that.
- **Effort:** these are already mostly exposed as `BranchedScenario`
  fields; just need to surface in the config layer.

### B. Biophysics (modeling-philosophy decisions)

#### B.1. HH reversal-potential source

- **What:** Hodgkin-Huxley's E_Na, E_K, E_Cl values.
- **Today:** `cgx_nernst` — cgx computes Nernst from per-ion
  concentrations (`E = (RT/F) * ln(c_e/c_i) / z`). For default
  concentrations: E_Na ≈ +64 mV, E_K ≈ -90 mV, E_Cl ≈ -88 mV.
  These DRIFT during long simulations as concentrations change.
- **Alternatives:**
  - `neuron_fixed` — use NEURON hh.mod's hardcoded values
    (E_Na=+50, E_K=-77, E_L=-54.3 mV). Don't drift.
  - `nmodl_assigned` — use whatever the source NMODL declares for
    `ena`, `ek` in its ASSIGNED block, propagated from HOC's
    `forall ena = …` settings.
- **Trade-offs:** `cgx_nernst` is more biophysically faithful (real
  neurons' reversal potentials drift with K+ buildup during sustained
  firing) but doesn't match published hh.mod simulations bit-for-bit.
  M3 validation papered over this by overriding `seg.ena=64` in the
  NEURON comparison run.
- **Effort:** today's `cgx_nernst` is the only path; adding
  `nmodl_assigned` requires plumbing per-section ena/ek from HOC
  ingest into the FEM dispatch. ~1 day.

#### B.2. HH-style leak model

- **What:** How the leak current in `hh.mod`-style channels is split
  across ions in our KNP-EMI form.
- **Today:** `both` — keep cgx's per-ion leaks (g_Na_leak=1, g_K_leak=4,
  g_Cl_leak=0.25 S/m²) AND add NEURON hh.mod's nonspecific
  `il = gl*(v - el)` via the Cl carrier. This over-counts leak by
  ~3 S/m² compared to either approach alone.
- **Alternatives:**
  - `cgx_per_ion` — only cgx's per-ion leaks (the cgx-HH baseline). M3
    validation uses this.
  - `neuron_nonspecific` — only NEURON's `il`, with cgx's per-ion leaks
    zeroed. Faithful to hh.mod but on small meshes the cell can fail
    to fire from physiological initial gating values (we hit this).
  - `auto` — pick based on what the source NMODL declares (USEION
    READ ina, ik vs NONSPECIFIC_CURRENT il).
- **Trade-offs:** `both` reliably fires APs but biophysics is wrong;
  `neuron_nonspecific` is faithful but fragile; `cgx_per_ion` is the
  cgx default and matches the cgx-HH reference. `auto` is the
  principled choice if we trust the NMODL source.
- **Effort:** ~half a day for `auto`; today's `both` is the hardcoded
  default.

#### B.3. Nonspecific-current carrier ion

- **What:** Codegen-emitted classes route NMODL `NONSPECIFIC_CURRENT`
  (e.g. hh.mod's `il`) through one of the ions present in cgx's
  KNP-EMI form (Na, K, Cl).
- **Today:** Cl. Chosen because Cl has no voltage-gated current in
  HH; routing nonspecific il through Cl avoids interference with
  Na/K gating dynamics.
- **Alternatives:**
  - Other anions / cations once we add them to cgx (Mg²⁺, Ca²⁺,
    HCO₃⁻).
  - "Distribute proportionally" across ions to minimize per-ion
    concentration drift.
- **Trade-offs:** Cl is a fine default for HH-style channels because
  hh.mod's `il` represents non-Na/non-K leak. For mechanisms where
  the modeler intends a specific ion, the user should override.
- **Effort:** trivial — already a kwarg on codegen-emitted classes,
  just expose globally.

#### B.4. Codegen DERIVATIVE solver method (when Sympy can't reduce)

- **What:** Some NMODL DERIVATIVE blocks have piecewise-non-linear
  bodies (cad.mod's IF clamp inside the ODE) that Sympy can't reduce
  to closed-form Rush-Larsen. Codegen emits a fallback.
- **Today:** `forward_euler` — `state = state + dt * rhs`. Conditionally
  stable; fine for typical PDE timestep dt=0.025 ms.
- **Alternatives:**
  - `backward_euler` — implicit solve per-substep; unconditionally
    stable; ~2× more expensive.
  - `rk4` — 4th-order Runge-Kutta; better accuracy at small dt;
    ~4× more expensive.
- **Trade-offs:** explicit methods can be unstable at large dt; M&S
  uses dt=0.025 ms which is well within forward Euler's stability
  region for typical channel time constants.
- **Effort:** backward Euler in the translator is ~half a day;
  RK4 ~half a day.

### C. Numerics (mostly correctness floors)

#### C.1. KSP relative tolerance

- **What:** Linear-solve tolerance for the FEM step.
- **Today:** `1e-8`. We've documented this as the floor for KNP-EMI
  (relaxing to 1e-7 produces V_m drift > 70 mV; 1e-10 captures
  ~0.08 mV of additional accuracy at 6% solver-time cost).
- **Alternatives:** Tighter for ultra-precision validations
  (1e-10, 1e-12); no looser without rejecting the result.
- **Trade-offs:** 1e-8 is already a careful balance.
- **Effort:** trivially exposed; just promote from documentation
  to config.

#### C.2. Time-steps-ODE for gating updates

- **What:** Number of ODE substeps per FEM step in the gating
  variable update.
- **Today:** `25`. Matches cgx's HodgkinHuxley default.
- **Alternatives:** Higher for better gating accuracy at the cost
  of update speed. Lower if gating variables don't change fast.
- **Trade-offs:** Gating updates are typically <5% of solve time
  even at 25 substeps; no real reason to go lower. Higher is
  rarely needed unless time constants are very short relative to dt.
- **Effort:** trivially exposed.

### D. Codegen / NMODL handling

#### D.1. VERBATIM-block handling

- **What:** NMODL allows `VERBATIM { … C code … } ENDVERBATIM` blocks
  that bypass the AST. Common in BBP cell library for random123-based
  stochastic gating.
- **Today:** `raise` — codegen raises NotImplementedError early with
  the file path and line number.
- **Alternatives:**
  - `warn_skip` — emit the IonicModel as if VERBATIM weren't there
    (the channel runs without whatever the VERBATIM did).
  - `auto_port` (long-term) — recognize a small whitelist of common
    VERBATIM idioms and translate them (e.g., random123 calls →
    `numpy.random.Generator`).
- **Trade-offs:** `warn_skip` lets the rest of a cell library compile
  but produces silently-wrong channels for the VERBATIM ones. `raise`
  forces the modeler to address each VERBATIM block deliberately.
- **Effort:** `warn_skip` is trivial. `auto_port` is its own slice.

#### D.2. Sympy visitor pipeline

- **What:** Codegen runs SympyConductanceVisitor + SympySolverVisitor +
  KineticBlockVisitor on the AST before emit. These rewrite DERIVATIVE
  / KINETIC blocks into closed-form / ODE-system form.
- **Today:** Always run.
- **Alternatives:** Skip individual visitors for testing / debugging.
- **Effort:** trivially exposed.

#### D.3. Channel registration order

- **What:** Order in which IonicModels' `update_gating_variables` is
  called. Matters for cross-mech ion plumbing — `ca` must run before
  `cad` (which reads `ica`), `cad` before `kca` (which reads `cai`).
- **Today:** Alphabetical order from `sec._mechanisms`. Happens to
  satisfy `ca < cad < kca`; would NOT work for a mech named `aaa_kca`
  that needs to run after a `bbb_cad`.
- **Alternatives:** Topological sort based on USEION READ/WRITE
  dependencies. Each mech's MechSpec already has the ions; we know
  what each WRITES and READS. A topological sort produces the
  correct order regardless of name.
- **Trade-offs:** alphabetical is brittle; topological is robust but
  more code.
- **Effort:** topological sort is ~1 day.

### E. NEURON-side comparison settings

#### E.1. NEURON's `seg.ena` / `seg.ek` overrides for HH comparison

- **What:** When running the same scenario through NEURON for
  validation, our M3 driver overrides `seg.ena = 64; seg.ek = -90`
  to match cgx's Nernst values.
- **Today:** Hardcoded for `mechanism in ("hh", "hh_generated")`.
- **Alternatives:** Honor NEURON's defaults (50, -77 for HH) and
  expect a 5–10 mV AP-shape mismatch from the difference.
- **Trade-offs:** matched-Nernst makes the FEM-NEURON comparison
  apples-to-apples on AP shape; default-NEURON values match published
  hh.mod simulations.
- **Effort:** trivially exposed.

---

## What is NOT a configurable decision

For clarity:

- **Bug-fix behaviors** — MPI subprocess pattern for NEURON, NMODLHOME
  override, etc. — are correctness-required. No option.
- **Physics laws** — Nernst-Einstein for axial conductance from
  diffusivities, Faraday's constant, RT/F definitions — no.
- **Mesh tag conventions** — TAG_ICS=1, TAG_ECS=2, etc. — internal
  bookkeeping; not user-meaningful.

---

## Open meta-questions

1. **Do options need to be reproducible?** A modeler running a
   simulation with non-default options may want to capture the full
   config in their output (reproducibility). Should `fem_neuron.config`
   serialize to YAML and embed in result metadata? Probably yes.

2. **Should we version the option set?** As we add options, old
   scripts may break or silently see different defaults. Consider a
   `config.api_version = 2` field that pins option semantics.

3. **Documentation surface** — every option needs a one-paragraph
   description, default, valid values, and "when to change this."
   Auto-generate from dataclass field annotations + `Annotated[…]`
   metadata? Or keep this doc as the canonical reference?

4. **Discoverability** — `config.mesh.<tab>` autocomplete is great
   for users who know they want to configure the mesh. For users
   who don't know what's configurable, an introspection helper
   `fem_neuron.show_options()` that prints the full table would help.

---

## Implementation phases

If we agree this is the right shape:

### Phase 1 — Build the `fem_neuron.config` skeleton
- Nested dataclass; per-attribute defaults from the table above
- Validation layer (typo guard, valid-value enums)
- `show_options()` helper

### Phase 2 — Move existing hardcoded knobs into config
- Swap `_continuerun_branched`'s `h_threshold_um = 1.5` for
  `config.mesh.short_section_threshold_um`
- Swap nonspecific carrier from kwarg-only to config default
- Etc. (each is a small refactor; the option layer is already there)

### Phase 3 — Add new options for currently-stuck decisions
- `mesh.primitive_shape` once polygonal-prism mesher exists
- `mesh.disconnected_ics_max_bridge_um` once bridging is implemented
- `bio.hh_leak_model` plumbing (the per-mech kwarg already exists in
  emitted classes; just route through config when not explicitly set)

### Phase 4 — Per-section overrides (`sec.fem.<option>`)

Phases 1+2 are the foundation; 3+4 unblock workflows we currently
can't support.
