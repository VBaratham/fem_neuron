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

## Resolved meta-questions

The four open questions from the original draft have been answered;
this section records the answers so the framework's design intent is
explicit for future contributors.

### 1. What is "result metadata" — and how do we make options reproducible?

In `fem_neuron`, "result" comes in two shapes:

- **In-process result objects.** `cylinder_compare.SimResult` and
  `branched_compare.BranchedSimResult` (returned from
  `run_fem`/`run_fem_branched`) carry an `extra: dict` field. After M4.7
  Phase 2, the runner inserts `extra["config_snapshot"] = config.snapshot()`
  before returning. A snapshot is a JSON-serializable dict containing:
  - `fem_neuron_version` — package version that produced the run
  - `config_api_version` — schema version of the config layout
  - `captured_at` — ISO-8601 UTC timestamp
  - `config` — the full nested config (`mesh`, `codegen`, `solver`,
    `bio`, `compare`) as plain dicts
- **On-disk artifacts.** XDMF mesh files, MP4 movies, plot PNGs.
  These are written without a built-in metadata channel. The convention
  is to write a `<artifact>.fem_neuron.json` sidecar next to each
  artifact when reproducibility matters; the snapshot dict is exactly
  what goes in. This is opt-in at the call site (`json.dump(result.extra
  ["config_snapshot"], path.with_suffix(".fem_neuron.json").open("w"))`)
  rather than baked into every writer, since many writers run on rank-0
  in MPI contexts and we don't want surprise file I/O.

Net answer: result metadata = the `config_snapshot` dict, attached to
the in-process result object's `extra` field, and optionally serialized
as a sidecar next to artifact files.

### 2. Versioning policy

`config.api_version` (currently `1`) is a single integer pinned at
`fem_neuron.config.CONFIG_API_VERSION`. **Bump it** when:

- An option name changes (rename) or is removed.
- A default value changes in a way that materially changes results.
- An option's semantics shift (e.g. units change, choices restructured).

**Don't bump** for: adding a new option (old snapshots are still valid;
they just lack the new field). The bump is a signal to downstream
consumers that schema reconciliation is needed; `snapshot()` embeds the
version so a future config-loader can dispatch.

### 3. Auto-generated documentation

The per-field `_HELP` table on each option-group dataclass is the
canonical source for descriptions; `_CHOICES` is canonical for the
enum sets. The hand-written prose in this file (rationale,
trade-offs, alternatives we chose not to expose) stays hand-written.
The option *table* below is regenerated from the dataclass via
`tools/gen_config_doc.py`. Run that script after adding or renaming
an option; it rewrites only the section between the
auto-generated markers, preserving the surrounding prose.

### 4. Discoverability

`fem_neuron.config.show_options()` prints every option with its
current value, choices (if any), and one-line help, organized by
sub-namespace. Designed for interactive use at a Python prompt or
notebook for users who don't know what's configurable.

---

## Auto-generated option reference

<!-- BEGIN AUTO-GENERATED OPTION TABLE -->

_Auto-generated from `fem_neuron.config` (api_version=1)._  _Run `python tools/gen_config_doc.py` to regenerate after changes._

### A. Geometry / mesher (`config.mesh`)

| Option | Type | Default | Choices | Description |
|---|---|---|---|---|
| `primitive_shape` | `str` | `'cylinder_cone'` | choices: `'cylinder_cone'`, `'polygonal_prism'`, `'swept_polygonal_prism'` | Geometric primitive used to extrude each section. 'cylinder_cone' uses gmsh.occ.addCylinder/addCone (smooth lateral surface, but periodic-parameterization failures on dense reconstructions). 'polygonal_prism' replaces those with regular N-gon prisms (all-flat surfaces, ~1% area error at N=12, gmsh-robust). 'swept_polygonal_prism' additionally sweeps the polygon along each section's pt3d polyline. |
| `cross_section_n` | `int` | `12` |  | Number of sides on the polygonal cross-section when primitive_shape is a 'polygonal_*' variant. Higher = smoother surface, lower area error, more elements. |
| `short_section_threshold_um` | `float` | `1.5` |  | Sections with L below this length are handled per 'short_section_handling'. Default tied to h_membrane_um (below which the mesher can't resolve the section). |
| `short_section_handling` | `str` | `'merge_into_parent'` | choices: `'merge_into_parent'`, `'drop_and_warn'`, `'refine_local'` | What to do with sections shorter than short_section_threshold_um. 'merge_into_parent' appends the section's terminal pt3d to the kept ancestor's polyline (today's default; right for placeholder sections). 'drop_and_warn' eliminates without merge (can leave orphans). 'refine_local' uses a finer h locally so the section IS mesh-able (justified for signal-relevant sub-µm features like nodes-of-Ranvier). |
| `disconnected_ics_max_bridge_um` | `float` | `0.0` |  | When gmsh fuse leaves multiple ICS components and two topologically-`connect`ed sections have endpoints within this distance, insert a thin bridge cone. 0.0 disables bridging (today's default; multi-component ICS is accepted but axial conduction undercounts across gaps). |
| `optimize_threshold` | `float` | `0.3` |  | gmsh Mesh.OptimizeThreshold: tetrahedra below this quality (0-1) get optimized. Lower it when the 3D optimizer spends hours on a cell for negligible gains (Hay cell1); near-flat elements are repaired separately afterwards. |
| `simplify_pt3d_polyline` | `bool` | `False` |  | When True, each section's pt3d polyline is reduced to just first + last points before meshing — one prism segment per section instead of N — with the end diameters scaled to keep the section's membrane area. Loses curvature detail in curved dendrites but cuts segment count by ~10-20× on real reconstructions, enabling polygonal_prism on real cells (M&S j7) within practical wall clock. Use when shape detail matters less than V_m / V_e fidelity. |
| `joint_overlap` | `str` | `'repair'` | choices: `'repair'`, `'off'`, `'angled'`, `'all'` | How angled section joints are made to overlap in volume (flat-capped primitives meeting at an angle touch only along a line, so OCC's fuse leaves them as separate ICS components). 'repair' (default): fuse without overlap, then add short overlap prisms only at the starts of sections left detached and fuse those in. 'angled' / 'all': pull every bent (>10°) / every segment start back by its radius before the global fuse — a single all-or-nothing fuse that failed outright on M&S j7 and Hay cell1 depending on geometry. 'off': none. Check the 'global fuse: N ICS components' log line. |
| `min_clearance_um` | `float` | `0.0` |  | Where two sections pass within half this distance of each other (surface to surface), bend one until they are this far apart, so the boolean fuse doesn't join them. Section ends stay put. 0 = off. |
| `h_membrane_um` | `float` | `1.5` |  | Target tetrahedron edge length near the membrane (gmsh Distance+Threshold size field, SizeMin). |
| `h_outer_um` | `float` | `80.0` |  | Target tetrahedron edge length in the bulk ECS far from the cell (gmsh size field, SizeMax). |
| `grade_distance_um` | `float | None` | `None` |  | Width of the transition zone between h_membrane_um and h_outer_um. None = use ecs_pad_um. |
| `ecs_pad_um` | `float` | `200.0` |  | ECS bounding-box padding beyond the cell's bounding box. Larger = better far-field V_e accuracy + more elements. |
| `refined_section_diam_threshold_um` | `float` | `0.0` |  | Diameter (µm) below which a section is auto-classified as 'thin' and gets the refined mesh size. 0.0 disables (uniform h_membrane everywhere). |
| `refined_h_membrane_um` | `float` | `0.3` |  | Target tet edge length near the membrane of thin sections selected by ``refined_section_diam_threshold_um``. |
| `refined_grade_distance_um` | `float` | `5.0` |  | Distance (µm) over which the refined h grades back up to ``h_membrane_um``. After this distance the global threshold field takes over. |

### B. Biophysics (`config.bio`)

| Option | Type | Default | Choices | Description |
|---|---|---|---|---|
| `axial_conductivity_scale` | `float` | `1.0` |  | Multiplier on the intracellular ion diffusion coefficients (D_Na, D_K, D_Cl), hence on σ_i; the ECS keeps cgx's values. The unscaled σ_i is 1.05 S/m, so with 12-sided sections (0.955 of the circle's area) 100/Ra matches NEURON's Ra in Ω·cm. Also slows ionic mass transport — for short simulations (M&S 40 ms diagnostics) this is fine; for long ion-homeostasis runs keep at 1.0. |
| `reversal_source` | `str` | `'mechanism'` | choices: `'mechanism'`, `'nernst'`, `'nmodl_assigned'` | Reversal potentials for codegen channels' Na/K/Cl currents, passed to every mechanism the shim instantiates. 'nmodl_assigned' uses the e<ion> the HOC set (e.g. Hay's ek=-85, ena=50), else NEURON's defaults (ena=50, ek=-77) — NEURON semantics. 'nernst' uses cgx's concentration-derived ion['E'], which tracks KNP-EMI concentration changes. 'mechanism' (default) keeps each generated class's default (codegen.reversal_source_default). Ca and NONSPECIFIC currents always use their fixed reversal. |
| `match_membrane_area` | `str` | `'off'` | choices: `'off'`, `'soma'`, `'all'` | 'soma': scale the root section's capacitance and channel currents so its membrane totals NEURON's lateral area (pi*diam*L). The mesh also counts the soma cylinder's end caps, which doubles M&S j7's soma membrane (1543 vs 779 µm²). The shape is unchanged. 'all': every section, which also restores membrane buried at joints; straightened sections (mesh.simplify_pt3d_polyline) then keep their axial resistance instead of their area. Needs per-section mechanisms. 'off' (default): use the meshed area. |
| `match_axial_profile` | `bool` | `False` |  | Straightened sections (mesh.simplify_pt3d_polyline) keep their traced resistance as a function of position, not just its total: the intracellular conductivity varies along each one, so pinches and swellings count without being meshed. |
| `match_membrane_profile` | `bool` | `False` |  | Straightened sections keep their membrane where it was traced instead of spread along the taper. Needs match_membrane_area='all', which sets each section's total. |

### C. Numerics (`config.solver`)

| Option | Type | Default | Choices | Description |
|---|---|---|---|---|
| `ksp_rtol` | `float` | `1e-08` |  | Linear-solve relative tolerance for the FEM step. 1e-8 is the documented floor for KNP-EMI (relaxing to 1e-7 produces V_m drift > 70 mV). |
| `time_steps_ode` | `int` | `25` |  | Number of ODE substeps per FEM step in the gating-variable update. Matches cgx HodgkinHuxley default (25). |
| `direct_solver` | `bool` | `False` |  | Use MUMPS direct solver instead of preconditioned GMRES. Hardcoded True in older M1 demos; use only for tiny problems (scales as O(n^1.5)). |
| `reassemble_lhs_every` | `int` | `1` |  | Reassemble the LHS block matrix every N steps. cgx's bilinear form has time-varying coefficients (Nernst-Planck flux uses c_prev) but concentrations evolve slowly vs dt for typical scenarios — N>1 amortizes assembly cost. Codegen channels linearize around the gates at the last reassembly, so N>1 stays consistent, but conductance that opens between reassemblies is treated explicitly and can destabilize AP onset at high densities. Forced to 1 if a gated model without `sync_lhs_state` (e.g. cgx's built-in HodgkinHuxley) is present under cn_implicit_g. 1 (default) = every step. |
| `reuse_lhs_matrix` | `bool` | `False` |  | Reuse the step-1 LHS forever (== reassemble_lhs_every=∞). Right for passive cables; risky once concentrations drift. Same cn_implicit_g caveat as reassemble_lhs_every. False (default) honors reassemble_lhs_every. |
| `reassemble_lhs_dv_mV` | `float` | `0.0` |  | Adaptive override for reassemble_lhs_every / reuse_lhs_matrix: also reassemble whenever any membrane V_m has moved more than this many mV since the last assembly, so a stale matrix is only reused while the membrane is quiet. Needed for active cells: a fixed stride of 5 blew up at AP onset on M&S j7. 0 (default) means 1 mV whenever a stride is used with gated channels, and off otherwise. |
| `ksp_nonzero_initial_guess` | `bool` | `True` |  | KSP warm-start — feed previous step's solution as initial guess to the next step's KSP solve. Drops iterations dramatically once the solution stabilizes. True (default) matches cgx default. |
| `iclamp_method` | `str` | `'bulk_source'` | choices: `'bulk_source'`, `'neumann'` | How IClamp current is injected into the FEM solve. 'bulk_source' (default) sets ``problem.f_phi_i`` to a volumetric source in a small ICS region near the IClamp's 3D position — gives a localised phi_e gradient, so FEM V_e tracks NEURON's LSA. The historical iterative-solver convergence failure of bulk_source at >30 sections (KSP rtol = 1e-8 stop kicking in before the source signal is resolved) is sidestepped by ``direct_solver=True``, which is the default for cells with >10 sections. 'neumann' applies the current as a Neumann flux on the entire ``gamma_tag`` membrane, which smears phi_e for single-section cells but is well-conditioned at any scale. |
| `iclamp_inj_radius_um` | `float` | `0.0` |  | Injection sphere radius (µm) for the bulk_source IClamp. 0 = use the shim's heuristic ``max(2.0, sec.diam)``. Set explicitly to control how spatially focal the injection is. Ignored for neumann (which integrates over the whole gamma_tag's facets). |
| `cn_implicit_g` | `bool` | `True` |  | Linearized-implicit channel-conductance term on the LHS, the analogue of NEURON putting each channel's di/dv in its matrix. When True (default), V-gated channel conductances ``g(gates)`` from each model's ``_eval_g_for_ion`` method are placed on the bilinear form's diagonal at membrane DOFs as ``dt*g*V_{n+1}``. The resulting linear system 'knows' how channel currents respond to V at the AP threshold, bounding rapid V transients that explicit-on-V_n treatment can't. Disabling reverts to legacy explicit-on-V_n which is unstable for HH-style channels at vanilla densities (single-cylinder runs blow up to V_m > +1000 mV within a few dt steps). |

### D. Codegen / NMODL (`config.codegen`)

| Option | Type | Default | Choices | Description |
|---|---|---|---|---|
| `verbatim_handling` | `str` | `'raise'` | choices: `'raise'`, `'warn_skip'` | What to do when an NMODL source contains a VERBATIM C block. 'raise' fails codegen with a clear error pointing at the file/line (today's default). 'warn_skip' emits the IonicModel as if the VERBATIM weren't there (the channel runs without whatever the C did — silently wrong). |
| `derivative_method_default` | `str` | `'forward_euler'` | choices: `'forward_euler'`, `'backward_euler'` | Fallback ODE integrator when Sympy can't reduce a DERIVATIVE block to closed-form Rush-Larsen. 'forward_euler' is conditionally stable, fine at typical dt=0.025 ms. 'backward_euler' is unconditionally stable, ~2× more expensive (not yet implemented). |
| `nonspecific_carrier_ion` | `str` | `'Cl'` |  | Ion through which NMODL NONSPECIFIC_CURRENT (e.g. hh.mod's `il`) is routed in our KNP-EMI form. Default Cl since Cl has no voltage-gated current in HH. |
| `channel_registration_order` | `str` | `'alphabetical'` | choices: `'alphabetical'`, `'topological'` | Order in which IonicModels' update_gating_variables runs. Matters for cross-mech ion plumbing (ca → cad → kca). 'alphabetical' = today's default (brittle). 'topological' would use USEION READ/WRITE dependencies (not yet implemented). |
| `reversal_source_default` | `str` | `'nernst'` | choices: `'nernst'`, `'nmodl_assigned'` | Default of the generated ``reversal_source`` kwarg for channels that READ e<ion>. 'nernst' uses cgx's concentration-derived ion['E'] in the FEM current (tracks KNP-EMI concentration changes). 'nmodl_assigned' uses fixed e<ion> constructor kwargs (NEURON defaults ena=50, ek=-77, eca=132.5 mV), matching NEURON scripts that never set reversals. Baked in at codegen time; overridable per instance. |

### E. NEURON-side comparison (`config.compare`)

| Option | Type | Default | Choices | Description |
|---|---|---|---|---|
| `override_neuron_hh_reversals` | `bool` | `True` |  | When True, validation drivers override seg.ena/seg.ek on NEURON-side HH sims to match cgx's Nernst values (apples-to-apples AP shape). False uses NEURON defaults. |
| `neuron_hh_ena_mV` | `float` | `64.0` |  | Override value for seg.ena (mV) when override_neuron_hh_reversals. |
| `neuron_hh_ek_mV` | `float` | `-90.0` |  | Override value for seg.ek (mV) when override_neuron_hh_reversals. |

<!-- END AUTO-GENERATED OPTION TABLE -->

---

## Implementation phases

### Phase 1 — Build the `fem_neuron.config` skeleton ✅
- Nested dataclass; per-attribute defaults from the table above
- Validation layer (typo guard, valid-value enums)
- `show_options()` helper
- `snapshot()` helper for embedding in result metadata
- `api_version` field

### Phase 2 — Move existing hardcoded knobs into config ✅
- `_continuerun_branched`'s `h_threshold_um` → `config.mesh.short_section_threshold_um`
- Mesh sizing (`graded_h_membrane_um`, `graded_h_outer_um`,
  `graded_grade_distance_um`, `ecs_pad_um`) defaults to None, runners
  fall back to `config.mesh.*`
- KSP relative tolerance defaults to `config.solver.ksp_rtol`
- Result objects' `extra["config_snapshot"]` populated for reproducibility

### Phase 3 — Add new options for currently-stuck decisions ✅
- `config.mesh.primitive_shape` (`cylinder_cone` | `polygonal_prism` |
  `swept_polygonal_prism`) — unblocks gmsh "Impossible to mesh
  periodic surface" failures on dense reconstructions (M&S j7).
- `config.mesh.disconnected_ics_max_bridge_um` — synthesizes thin
  connector SectionPaths between topologically-`connect`ed sections
  with small geometric gaps.
- `config.codegen.nonspecific_carrier_ion` — exposed but not yet
  wired through emitted-class kwarg defaults.
- `config.bio.hh_*` — exposed; plumbing through the cgx HH path
  TBD as part of M&S validation.

### Phase 4 — Per-section overrides (`sec.fem.<option>`)
Not yet implemented. Will hang off `_Section` when needed (e.g.
soma wants `cross_section_n=24` while distal axon wants `n=8`).
