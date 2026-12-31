# Local patches to vendored cgx

This is a catalog of every change `fem_neuron` makes to the vendored
[hherlyng/knp-emi-cgx](https://github.com/hherlyng/knp-emi-cgx) source
under `src/fem_neuron/_vendor/cgx/`. All changes are marked inline with
a `# fem_neuron patch` comment so they're greppable. This file groups
them by file and category so a maintainer (or upstream contributor) can
review or port them back.

Each patch is intended to be additive (new branches gated on optional
flags) so that running the vendored cgx without `fem_neuron`'s shim
still produces the upstream behavior.

---

## `src/CGx/KNPEMI/KNPEMIx_problem.py`

### Boundary-condition fixes

- **Line ~137** — `dirichlet_concentrations_at_wall` opt-in flag.
  Upstream pins ECS ion concentrations to their initial values at
  the outer wall (`dirichlet_bcs=True`). That created spurious
  Nernst-Planck fluxes on small ECS boxes. The patch makes pinning
  optional — set `dirichlet_concentrations_at_wall=False` to leave
  ion concentrations free at the wall and only pin `phi_e`. (Fix
  also touches `mixed_dim_problem.py` line ~214; see below.)

- **Line ~194** — `pin_ecs_potential` flag. Optionally pins
  `phi_e = 0` on the membrane facets (instead of the outer wall).
  Used by some validation scenarios.

### Variational-form additions for fem_neuron's IClamp + linearized-implicit

- **Lines ~511, 538** — accumulators for per-tag V-gated channel
  conductance (`g_implicit_total`, `ion['g_implicit']`, etc.). Sums
  contributions from each ionic model's new `_eval_g_for_ion(idx)`
  method (added to HH and codegen channels — see "Ionic models"
  below). Used by the linearized-implicit g LHS path.

- **Line ~636** — capacitive-coupling and ionic-channel source
  terms split into per-`gamma_tag` integrals (instead of a single
  `dS(all_tags)`) so per-membrane-tag capacitance (`_C_M_for(tag)`)
  picks up the right value per section. Equivalent to upstream when
  all tags share the global `C_M`; differs only when the user
  overrides specific tags via `set_C_M_per_tag`.

- **Line ~693** — symmetric `phi_i(i_res) - phi_e(e_res)`
  convention applied to all V-difference trace terms. The upstream
  asymmetric form (one term used `phi_i(e_res) - phi_e(i_res)`) was
  cosmetically equivalent under multiphenicsx but the symmetric form
  is more internally coherent and future-proof.

- **Line ~724** — bulk current-density source terms (`f_phi_i`,
  `f_phi_e`) for ICS/ECS volumes. Parallels the existing MMS source
  but available outside MMS runs (used for the `bulk_source`
  IClamp method).

- **Line ~730** — Neumann-style IClamp at membrane facets. Adds
  `I_density / F` over `dS(gamma_tag)` to the phi-equation's RHS,
  parallel to how `I_ch` enters but with opposite sign (NEURON's
  IClamp is inward-positive; cgx's `I_ch` is outward-positive).

- **Line ~1085** — `f_phi_i` / `f_phi_e` Constants initialized to
  zero in `setup_constants`. Consumers replace these with
  `dolfinx.fem.Function`s before `setup_variational_form`.

- **Line ~1092** — `iclamp_neumann_by_tag` dict initialized empty.
  Populated by `set_iclamp_neumann_by_tag` before form construction.

- **Line ~1097** — `use_implicit_g_LHS` flag. When True, V-gated
  channel conductances `g(gates)` from each ionic model's
  `_eval_g_for_ion` are placed on the bilinear form's diagonal at
  membrane DOFs as `dt*g*V_{n+1}`. This mirrors NEURON putting each channel's di/dv in its matrix
  (linearized-implicit channel conductance) and prevents the
  explicit-on-V_n treatment from diverging at AP threshold for
  HH-style channels at vanilla densities. Toggled via
  `fem_neuron.config.solver.cn_implicit_g`.

### Public API additions

- **Line ~1113** — `set_C_M_per_tag(cm_by_tag: dict[int, float])`.
  Override per-membrane-tag capacitance (F/m²). Falls back to the
  global `self.C_M` Constant for unmapped tags.

- **Line ~1127** — `_C_M_for(gamma_tag) -> Constant`. Returns the
  C_M Constant for a given tag (per-tag override or global default).

- `set_membrane_area_scale(by_tag: dict[int, float])` — factor on every
  capacitive/channel integral over a membrane tag (`_membrane_area_scale_for`);
  unscaled tags keep the original form. `membrane_local_scale`, a DG0
  function set on intracellular cells, multiplies it facet by facet.

- **Line ~1133** — `set_iclamp_neumann_by_tag(by_tag: dict[int, Constant])`.
  Register IClamp current density at membrane facets. Must be called
  before `setup_variational_form` so the form picks up the source.

### Other

- **Line ~1175** — when `dirichlet_bcs=True`, the ECS ion-concentration
  pin is now skippable via `dirichlet_concentrations_at_wall=False`.
  Companion to the line-137 patch.

---

## `src/CGx/KNPEMI/KNPEMIx_ionic_model.py`

- **Line ~517** (`HodgkinHuxley._eval_g_for_ion`) — new method
  exposing the V-gated conductance contribution per ion (e.g.
  `gNa_bar*m^3*h` for Na, `gK_bar*n^4` for K, zero for non-active
  ions). Parallel to `_eval(idx)` but returns just the conductance
  (no driving force × V term). Consumed by the variational form's
  linearized-implicit g LHS path.

  Codegen-emitted `IonicModel` subclasses (from `fem_neuron._codegen.emit`)
  also expose this method automatically.

- **`HodgkinHuxley._init` / `update_gating_variables`** — single gate
  owner per problem. Per-section dispatch creates one HH instance per
  membrane tag, all sharing `p.n`/`p.m`/`p.h` and the problem-global
  rate constants; upstream, every instance advanced every DOF, so N
  sections advanced the gates N× per step. Now the first instance
  allocates and advances the gates and the rest are no-ops.

---

## `src/CGx/KNPEMI/KNPEMIx_solver.py`

- **`setup_solver`** — direct solver forces `setInitialGuessNonzero(False)`
  after `setFromOptions()`. cgx writes KSP settings into PETSc's
  process-global options database, so an earlier iterative solve in the
  same process left `ksp_initial_guess_nonzero` set and the next MUMPS
  (`preonly`) solve raised PETSc error 83.

---

## `src/CGx/utils/mixed_dim_problem.py`

- **Line ~214** — opt-in skip of the ECS-concentration Dirichlet pin
  at the wall (companion to the `dirichlet_concentrations_at_wall`
  flag in `KNPEMIx_problem.py`).

---

## `src/CGx/EMI/EMIx_problem.py`

- **Line ~12** — `setup_MMS` and `mark_MMS_boundaries` polyfilled.
  Upstream EMI module is missing these methods (`setup_constants` /
  `setup_source_terms` / `setup_mms` import) which broke instantiation
  of the EMI variant. fem_neuron uses KNPEMI throughout so this is
  rarely hit, but the patch keeps the EMI module importable.

---

## Why these aren't upstream PRs

Some of these (the IClamp surface-flux Neumann path, the
linearized-implicit g LHS, the per-tag C_M overrides) are
fem_neuron-specific abstractions wrapping cgx for NEURON-API
compatibility. They aren't generally useful in pure cgx workflows.

The boundary-condition flags (`dirichlet_concentrations_at_wall`,
`pin_ecs_potential`) and the symmetric-trace convention (line 693)
are candidates for upstreaming. The variational-form symmetry change
in particular is a cosmetic-but-meaningful improvement that should
land upstream eventually.
