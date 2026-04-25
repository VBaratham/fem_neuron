# Dependencies evaluation: knp-emi-cgx and Alpha_Mesh_Swc

Hands-on eval 2026-04-25. Eval clones in `third_party/{knp_emi_cgx_eval,alpha_mesh_swc_eval}`. Target env `fenicsx-env` (dolfinx 0.10.0, ufl 2025.2.1, Python 3.14).

## 1. Recommendation summary

**Vendor `knp-emi-cgx` (MIT)** as the math core under `src/fem_neuron/_vendor/cgx/`. Active (last commit 2026-01-21), correct KNP-EMI formulation on continuous Lagrange elements with explicit `intra=1, extra=2, boundary=3, membrane=4` tags, clean `IonicModel._eval(ion_idx)` ABC for plugging in NEURON-style mechanisms, both forward-Euler and Rush-Larsen ODE integration with substepping, multi-cell-ready (`!range` of intra tags). Needs ~2 dolfinx-0.10 patches plus a workaround for one multiphenicsx binding bug.

**Depend on `Alpha_Mesh_Swc` as an external CLI tool, do not vendor.** GPL-3.0 (incompatible with shipping inside an MIT/BSD library) and it produces only a watertight cell-interior surface PLY — no tags, no ECS, no `.msh`. We will write a thin `fem_neuron.mesh.swc_to_msh` wrapper that invokes AMS, then drives `gmsh`-python to add the bounding-box ECS, embed the cell surface as an internal interface, and emit a tagged `.msh` consumable by `dolfinx.io.gmsh.read_from_msh`.

## 2. `knp-emi-cgx` evaluation

- **License**: MIT. **Maintenance**: active, commit `f77619d` 2026-01-21 (Halvor Herlyng); cited in Benedusi et al. 2024 SIAM JSC and Herlyng et al. 2025 arXiv preprint.
- **Code we build on**: `KNPEMI/KNPEMIx_problem.py` (variational form, ion list, BCs), `KNPEMI/KNPEMIx_solver.py` (assemble + KSP loop, gating updates), `KNPEMI/KNPEMIx_ionic_model.py` (`IonicModel` ABC + `PassiveModel`/`HodgkinHuxley`/`KirNaKPumpModel`/`ATPPump`), `utils/mixed_dim_problem.py` (XDMF mesh load + integration-domain orientation).
- **Tags / weak form**: `intra=1, extra=2, boundary=3, membrane=4`. Mixed weak form (`KNPEMIx_problem.py:454-655`): per-ion eqs on `dxi`/`dxe`, potential eqs with capacitive jump on `dS(gamma_tag)` using `+`/`-` facet restrictions and an ICS<ECS-tag-ordered integration-data swap. Uses `multiphenicsx.fem.DofMapRestriction` to restrict ICS dofs to ICS cells (and ECS to ECS), then `assemble_matrix_block` + custom block preconditioner. **Does not use `dfx.fem.LinearProblem`** so `petsc_options_prefix` is irrelevant here.
- **Channel hook**: `IonicModel._eval(ion_idx) -> ufl.Coefficient` returns per-ion membrane current density `I_ch_k` summed per `gamma_tag` in the variational form. This is exactly the seam fem_neuron plugs NEURON mechanisms into — `class NeuronMechanismModel(IonicModel)` wrapping NMODL state drops in cleanly.
- **ODE integration**: `HodgkinHuxley.update_gating_variables()` runs `time_steps_ODE` substeps with either Rush-Larsen or Forward Euler, vectorized over `n/m/h.x.array`.
- **Multi-cell**: first-class. `intra_tags` accepts `!range` YAML; configs `KNPEMI/configs/{5..30}m/{5..1000}c.yaml`. Branched single cells: same `intra_tag` + same `gamma_tag` on the union surface.
- **dolfinx 0.10 patches needed**:
  1. `compute_integration_domains(IntegralType, topology, entities, dim)` → drop `dim`. Patched at `mixed_dim_problem.py:711`.
  2. **Blocker**: `multiphenicsx` v0.3.9 pins `fenics-dolfinx<0.10`. Main branch (`2d9a419`) builds against 0.10 as `0.4.dev1`, but the dev binding rejects np.int32 ndarrays and python int lists for `restriction`:
     ```
     TypeError: __init__(): incompatible function arguments. ... Sequence[int]
     Invoked with types: ..., dolfinx.cpp.fem.DofMap, ndarray
     ```
     Repro `/tmp/dofmap_test.py`. Triggers at `KNPEMIx_problem.py:88` in `setup_spaces`. Needs upstream fix or a binding workaround before any KNP-EMI assembly runs.
  3. `dolfinx.io.gmshio` → `dolfinx.io.gmsh` (renamed in 0.10). cgx doesn't hit this; our mesh bridge does.
- **Run attempt — `tests/KNPEMI/electric_potential_norms_direct_solver.py`**: `generate_square_mesh.py` clean; demo got through `setup_constants` into `setup_spaces`, then tripped on (2). Extra deps installed: `pyyaml pandas matplotlib openpyxl seaborn ninja cmake adios4dolfinx scifem` (conda-forge), `scikit-build-core nanobind multiphenicsx@main` (pip).
- **API to wrap**: `ProblemKNPEMI(config_file)` + `IonicModel` subclass list + `SolverKNPEMI(problem, solver_config).solve()`. Our neuron-style API translates cell + mech assignments to generated YAML + `IonicModel` instances.

## 3. `Alpha_Mesh_Swc` evaluation

- **License**: GPL-3.0. Cannot vendor into a permissive library; depend or shell out. **Maintenance**: active (last commit 2026-04-03, `SpinDoctorMRI/Alpha_Mesh_Swc`).
- **Output**: watertight cell-interior `.ply` only. TetGen is a separate manual step emitting `.node`/`.ele`/`.face`/`.smesh`. **No `.msh`, no `.xdmf`, no tags, no ECS.**
- **Run on a 3-line cylinder SWC**: produced `cylinder.ply` (40-face simplified surface, watertight=True). Two upstream issues:
  - `pymeshlab` 2025.7.post1 broke the API: `generate_alpha_wrap(alpha_fraction=, offset_fraction=)` is now `generate_alpha_wrap(alpha=PercentageValue, offset=PercentageValue)`. Patched `src/swc.py:253`. AMS pins `pymeshlab==2023.12.post1` which has no cp314 wheels.
  - `src/pytetgen.py` on macOS calls bare `tetgen` (not `./tetgen`) after cd → `command not found`. Bundled `src/tetgen/mac64/tetgen` is x86_64; runs under Rosetta on Apple Silicon. Use system tetgen / gmsh-python in our wrapper.
- **dolfinx 0.10 loadability**: PLY loadable via `gmsh`-python (`gmsh.merge` → `classifySurfaces` → `createGeometry` → `addVolume` → `generate(3)` → `write(msh)`) then `dolfinx.io.gmsh.read_from_msh`. Our wrapper adds the bounding-box ECS, embeds the cell surface as internal interface, and sets physical groups `1=ICS, 2=ECS, 3=outer, 4=membrane`.
- **Why keep it**: robust alpha-wrap on branchy SWC reconstructions where naive cylinder+sphere unions self-intersect. For M1 (single cylinder), we don't need AMS — `gmsh`-python builds a capped cylinder + box directly.

## 4. Concrete next steps for M1 (passive cylinder end-to-end)

1. **Vendor cgx** to `src/fem_neuron/_vendor/cgx/`, preserve MIT notice. Skip the `EMI/` non-KNP variant. Re-apply patch (1) from §2.
2. **Unblock multiphenicsx**: open issue / PR upstream, or locally patch `DofMapRestriction.__init__` to convert ndarray→whatever the binding accepts. Without this, no assembly runs.
3. **`fem_neuron.mesh.cylinder_to_msh(L_um, r_um, ecs_pad_um) -> Path`**: pure `gmsh`-python (no AMS). Emit 3D `.msh` + XDMF (cell tags + facet tags) with `1=ICS, 2=ECS, 3=outer, 4=membrane` so cgx's `MixedDimensionalProblem.setup_domain` consumes it unmodified.
4. **`fem_neuron.mechanisms.PassiveLeak(IonicModel)`**: returns `g_leak * (phi_m_prev - E_leak)` per ion. Unit-test against analytic RC step response.
5. **`tests/test_passive_cylinder_emi.py`**: build mesh, attach `[PassiveLeak]`, run 100 steps `dt=25 us`, assert `phi_m` decays toward `E_leak`. M1 acceptance.

Defer real SWC support to M2 (`fem_neuron.mesh.swc_to_msh` shells out to AMS).

## 5. Risks

- **multiphenicsx dolfinx-0.10 compat is fragile.** Dev binding rejects ndarray/list `restriction` at `DofMapRestriction.__init__`. If not fixed upstream we pin `fenicsx-env` to dolfinx 0.9 (re-evaluate other deps) or rewrite cgx's restriction-based assembly on vanilla dolfinx block assembly — non-trivial.
- **Hard-coded ICS<ECS tag ordering** in cgx (`mixed_dim_problem.py:718-725`). Mesh generator must respect this; standardize on `1=ICS, 2=ECS` + runtime assert.
- **AMS is GPL.** If SWC meshing ever needs to live inside the library, we'd have to rewrite alpha-wrap on CGAL, relicense as GPL, or keep AMS optional. Recommend the last.
- **AMS upstream is brittle.** Pymeshlab API change broke alpha_wrap silently; macOS TetGen launcher is broken. Freeze a known-good fork commit and treat as black-box CLI.
- **Python 3.14 is bleeding-edge** for FEniCS / pymeshlab — wheel coverage for older pinned versions is poor; expect more "newer-version-broke-the-API" episodes.
- **Performance**: cgx sets `quadrature_degree=10` on every `dx`/`dS` (`mixed_dim_problem.py:732-733`). Expose as a tunable knob.
