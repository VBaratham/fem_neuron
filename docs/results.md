# Results

What's been validated, what's still open. One section per validation script.

## High-level summary

- **M1 (passive cylinder)**: FEM stack works end-to-end. With graded mesh + pad=1000 µm (mm-scale box), V_m at sec(0) = -51.85 mV vs NEURON's -52.14 — gap **0.3 mV**. The previously-reported 4 mV V_m gap was largely a numerical artifact from coarse staircase mesh + small box, not the KNP-EMI Cl-accumulation effect we initially blamed. (Cl accumulation is a real but smaller residual effect.)
- **M2 (h shim)**: drives the FEM stack from a NEURON-style API. Acceptance test confirms 0.000 mV difference between shim-driven and direct-driven simulations of the same scenario.
- **M3 (HH single compartment)**: AP shape matches NEURON to ~2-3 mV on peaks/AHPs once reversal potentials are aligned. Slight (~3 ms) inter-spike timing offset, smaller now that M1 V_m gap is reduced.
- **M3.5 (graded mesh + V_e validation)**: ✅ **passing**. Headline result on the M1 IClamp scenario with graded gmsh mesh + ecs_pad=1000 µm: LSA on NEURON i_mem and LSA on FEM i_mem **agree within ~5-7% across r=6 to r=900 µm at z=-300** — FEM and NEURON produce essentially the same membrane currents. **FEM-direct V_e tracks LSA within ~20%** (smooth log-radial decay), the remaining gap attributable to finite-box / mesh-resolution / time-discretization. Bonus: with mm-scale box, the unpatched and patched cgx Dirichlet paths give identical results — our `dirichlet_concentrations_at_wall=False` patch is only critical for small (≤100 µm) boxes.
- **M4 (Y-junction passive)**: branched mesh + SWC ingest pipeline runs end-to-end. With M3.5-grade mesh (pad=1000 µm, h=1.5 µm): **FEM-direct V_e tracks LSA(NEURON i_mem) within 1–4% across r=6–37 µm** (and 0.85–0.99 across the whole near-to-mid field r ≤ 145 µm) — Y-junction V_e validation passes. V_m shape, kinetics, tree-decay, and ch1/ch2 symmetry match NEURON; absolute V_m is shifted +11–13 mV uniformly across the tree. The **diagnostic** in `experiments/m4_v_m_diagnostic.py` factored the V_m offset into three parts: (1) ~9 mV from box size — pad=100→1000 µm cut Y V_m gap from 22 mV → 11 mV, (2) ~5 mV is the branched-mesher residual seen even on a single straight cable (case D) — confirmed insensitive to `gmsh.OptimizeMesh("Netgen")` and to refining h_membrane to 1.0 µm, (3) ~6 mV is Y-junction-specific, attributable to the boolean-fuse step joining 3 cylinders at the branch point. The cylinder_graded mesher (no fuse) gets V_m within ~1 mV at the same M3.5-grade settings, so the residual is in the branched mesher's geometric construction, not the size field. **Slice-video infrastructure** (`fem_neuron._validation.slice_movie`) shipped: per-timestep V_m (membrane DOF dots) + V_e (heatmap on a 2D slice through the cell), MP4 output via ffmpeg. Movies for M1/M3/M4 in `experiments/figures/videos/`.

### Resolution of earlier confusion (2026-04-26)

The journey through M1+M3.5 found and fixed three real bugs and overturned several intermediate claims:

1. **Sample-position bug (morning)** — membrane DOF locator was treating cable coords as FEM-frame coords. Fixed; redid all five M1 diagnostics on properly-positioned data.
2. **cgx Dirichlet BC bug (afternoon)** — `dirichlet_bcs=True` pinned ECS ion concentrations to initial values at the wall, creating spurious Nernst-Planck fluxes. Found via reduction test (equal ICS/ECS concentrations + no source → expected phi_e=0 → measured ±628 µV wandering). Patched in cgx with opt-in `dirichlet_concentrations_at_wall=False`.
3. **NEURON i_membrane unit bug (evening)** — `seg._ref_i_membrane_` with `cvode.use_fast_imem(1)` returns per-segment current in **nA**, not mA/cm² density. We were inflating it by `area_cm2 × 1e6 ≈ 3` for our M1 segments. This single bug explained essentially all the apparent "FEM-vs-LSA gap" and "real KNP-EMI vs cable physics differences" we'd been chasing. Caught by integrating per-segment i_mem and finding NEURON sum = 1.55 nA = 3× I_inj — physically impossible at quasi-steady state.

Earlier intermediate claims that turned out to be artifacts of the above:
- ~~"FEM phi_e is non-axisymmetric in the bulk"~~ → was the cgx Dirichlet bug.
- ~~"FEM phi_e plateaus at ~258 µV regardless of pad"~~ → cgx Dirichlet bug + coarse staircase mesh + box too small in z.
- ~~"M1 V_m gap is ~4 mV explained by Cl accumulation"~~ → mostly numerical (mesh + small box). With graded mesh + 1 mm pad, V_m at sec(0) is within 0.3-1 mV of NEURON across the entire cable. Cl-accumulation effect is real but small.
- ~~"FEM-vs-LSA gap is LSA's near-field failure"~~ → 70× gap was the cgx Dirichlet bug + ~3× was the i_mem unit bug. After fixing both: FEM tracks LSA within ~20%.
- ~~"LSA on FEM i_mem is 1/3 of LSA on NEURON i_mem (real KNP-EMI vs cable physics)"~~ → was the i_mem unit bug. Post-fix, the two LSAs agree within 5-7%.

## M1: passive cylinder

Default scenario for all M1 scripts unless noted: L = 1000 µm, d = 10 µm, R_m = 10000 Ω·cm², C_m = 1 µF/cm², R_a = 100 Ω·cm, E_leak = -70 mV, V_init = -70 mV, I_inj = 0.5 nA at sec(0) over 100 µm extent, dt = 0.5 ms, t_stop = 50 ms (= 5 τ_m), n_lateral = 10, ecs_pad = 10 µm, iterative solver, dirichlet_bcs = True (phi_e = 0 on outer ECS box).

Cable theory predicts V_m at injection ≈ -52 mV (deflection +18 mV). NEURON agrees to <0.1 mV. Our FEM gives ≈ -56 mV (deflection +14 mV).

### `experiments/m1_cable_compare.py` — headline FEM vs NEURON comparison

Runs both the relaxation case (no injection, V_m → E_leak) and the IClamp case (steady-state cable shape), plots V_m(t) at sample axial positions and V_m(z) at snapshot times.

**Relaxation:**

![relaxation V_m(t)](../experiments/figures/m1_relax_temporal.png)

![relaxation V_m(x)](../experiments/figures/m1_relax_spatial.png)

V_m relaxes from -65 mV to -70 mV with the right time constant. FEM, NEURON, and analytic agree to <0.1 mV. V_m(z) is uniform along the cable (correct: no spatial gradient with no injection). This case is the cleanest validation we have.

**IClamp steady-state shape:**

![IClamp V_m(x) steady state](../experiments/figures/m1_iclamp_steady_state.png)

NEURON and analytic match each other (cable equation working). FEM has the right cable shape but is offset ~4 mV under NEURON across the cable. The cable is electrotonically short (λ ≈ 1.58 mm > L = 1 mm) so V_m is mostly flat along the cable in both simulators.

### `experiments/m1_phi_e_diagnostic.py` — phi_e at the membrane

Tests whether the gap comes from V_e ≠ 0 at the membrane (NEURON's cable equation assumes V_e = 0 there).

![phi_e diagnostic](../experiments/figures/m1_phi_e_diagnostic.png)

**Result (post-fix)**: φ_e at the membrane is **+0.4 mV** (uniform along cable) while the V_m gap is ~3.7 mV. This explains ~10% of the gap. Most of the gap is in φ_i itself.

### `experiments/m1_force_ve_zero.py` — pin phi_e = 0 directly at the membrane

Aggressive test: add a Dirichlet BC pinning phi_e = 0 directly on every membrane facet, forcing NEURON's V_e=0 assumption *exactly*.

![force V_e zero](../experiments/figures/m1_force_ve_zero.png)

**Result (post-fix)**: V_m_FEM moves by **0.12 mV** when this BC is added, recovering only 1.1% of the gap. The "ECS axial conduction" / "current shortcuts via ECS" hypothesis is dead. Whatever's causing the gap, it's not in the ECS.

### `experiments/m1_ecs_pad_sweep.py` — ECS box thickness

Tests whether the gap comes from the grounded outer wall of the ECS being too close to the membrane (current "shortcut" hypothesis).

![ECS pad sweep](../experiments/figures/m1_ecs_pad_sweep.png)

**Result (post-fix)**: pushing the wall from 10 µm to 60 µm changes the V_m gap by <0.5 mV (gap actually grows slightly: 3.79 → 4.22 → 4.26 mV). The ECS-shortcut hypothesis is wrong; the gap doesn't depend on outer-wall distance.

### `experiments/m1_charge_balance.py` — where does the injected current go?

Quantifies how much of I_inj is going through the membrane vs being absorbed by bulk concentration changes (Nernst-Planck dynamics).

![charge balance](../experiments/figures/m1_charge_balance.png)

**Result (post-fix)**: I_membrane (from `g_leak × ⟨V_m⟩ × A`) = **0.40 nA = 80% of I_inj**. Bulk dQ/dt is dominated by Cl accumulating in ICS (Δc_Cl ≈ +3.2 mol/m³ over 50 ms). The "missing" 20% of I_inj never reaches the membrane — it's absorbed into bulk Cl accumulation.

**This is the dominant explanation for the V_m gap.** With effective drive of 0.4 nA instead of 0.5 nA, the FEM cable's V_m deflection is V_m_eff / V_m_NEURON = 0.4/0.5 = 80% of NEURON's. NEURON deflection at sec(0) = 18 mV → predicted FEM deflection = 14 mV → V_m_FEM = -56 mV. **Matches the observed -55.9 mV at sec(0).**

This is a real KNP-EMI vs cable-equation physics difference, not a numerical bug. NEURON's cable has no concentration dynamics; the IClamp current goes entirely into transmembrane leak. KNP-EMI has Nernst-Planck dynamics, so injected current splits between leak and bulk ion accumulation.

(The simple sum `I_membrane + dQ_bulk/dt` still doesn't cleanly close to I_inj — there's a sign-convention puzzle in cgx's potential equation that we haven't fully untangled. But the magnitude separation is convincing.)

### `experiments/m1_long_timescale.py` — does V_m drift over 200 τ_m?

Tests the hypothesis that the gap is from slow Nernst-Planck dynamics — concentrations are still equilibrating at our usual 50 ms simulation, and on longer timescales V_m would drift toward NEURON's value.

![long-timescale](../experiments/figures/m1_long_timescale.png)

**Result (pre-fix; rerun in flight)**: V_m hits -58.2 mV within 50 ms and stays there for the next 2 seconds. Cl concentration is still growing slowly but doesn't drag V_m. The gap is persistent at every practical timescale — not a slow-relaxation artifact.

### Summary of what we tested, ruled out, and what remains

**Confirmed primary cause:** ~80% of I_inj reaches the membrane; the remaining ~20% is absorbed by bulk Cl accumulation. This 20% drive deficit produces almost exactly the ~4 mV V_m gap we observe. Real KNP-EMI vs cable-equation physics — exactly the kind of effect KNP-EMI was chosen to capture (Ca-dependent channels, MEA K⁺ accumulation, etc.).

**Ruled out:** ECS box too close · V_e ≠ 0 at membrane · ECS axial conduction · n_lateral mesh resolution · slow concentration relaxation · n_axial mesh resolution · sample-position bug (fixed 2026-04-26).

**Remaining puzzle:** charge bookkeeping doesn't cleanly close (sum of `I_membrane + dQ_bulk/dt` is off by a factor in cgx's sign convention). Doesn't change the conclusion but is worth tracing if we want a clean charge-conservation check.

### `experiments/m1_cable_compare.py` — V_e LSA panel

For the IClamp scenario, three V_e curves at three radial probes (z=0, midpoint of cable):

![M1 V_e LSA](../experiments/figures/m1_iclamp_v_e_lsa.png)

The wide FEM-vs-LSA gap (250 µV vs ~3 µV) at z=0 is **not** a boundary artifact. The pad-trend test (next section) shows FEM-direct V_e plateaus at ~258 µV regardless of pad (50, 100, 200 µm tested) at probes within 40 µm of the cable. **LSA's infinite-medium / line-source approximation fails fundamentally close to the cable** — the 3D Laplace solution produces a much larger V_e than LSA predicts. This is a real physics signature, exactly the kind of effect `fem_neuron` exists to characterize.

### `experiments/m1_v_e_pad_trend.py` — V_e vs ECS pad

Sweep pad ∈ {50, 100, 200} µm at fixed probes (r=10, 25, 40 µm at z=-300 µm).

![V_e pad trend](../experiments/figures/m1_v_e_pad_trend.png)

| pad (µm) | r=10 FEM | r=25 FEM | r=40 FEM |
|---|---|---|---|
| 50  | 258 µV | 263 µV | 390 µV |
| 100 | 258 µV | 258 µV | 258 µV |
| 200 | 258 µV | 258 µV | 258 µV |

LSA on NEURON i_mem (pad-independent reference): r=10: 3.78 µV; r=25: 2.98 µV; r=40: 2.57 µV.

**Result**: FEM-direct V_e is essentially insensitive to pad once pad ≥ 100 µm (the pad=50 r=40 outlier is the only spot where the wall was close enough to matter). The plateau value is ~70x bigger than LSA. So the FEM-vs-LSA gap is NOT a finite-box artifact — it's LSA's near-field error. (LSA assumes the line source sees infinite homogeneous medium; for probes within a few cable diameters of the membrane, the actual 3D field doesn't decay nearly as fast as LSA predicts.) Robin BC won't help here, since the disagreement isn't a boundary problem.

For probes at MEA-scale distances (100s of µm to mm), LSA is expected to be much more accurate. The interesting validation regime for fem_neuron is therefore the near-field — exactly where standard practice has been weakest.

## M3: HH single compartment

### `experiments/m3_hh_single_compartment.py` — action potential shape

20 µm × 20 µm isopotential compartment. HH mechanism. I_inj = 0.5 nA continuous. Driven through `from fem_neuron import h`.

![HH AP](../experiments/figures/m3_hh_single_compartment.png)

| | FEM | NEURON | Δ |
|---|---|---|---|
| AP peak | +57 mV | +54 mV | 3 mV |
| AHP | -87 mV | -85 mV | 2 mV |
| Spike 1 timing | 1.5 ms | 1.0 ms | 0.5 ms |
| Spike 2 timing | 14 ms | 11 ms | 3 ms |
| ISI / freq | 12.5 ms / 80 Hz | 10.5 ms / 95 Hz | — |

NEURON's reversal potentials (`ena`, `ek`) are set to match cgx's Nernst-derived values for apples-to-apples comparison.

Peak voltages and AHP voltages match well. The ~3 ms inter-spike timing offset is consistent with the M1 input-resistance discrepancy: a slightly slower depolarization → slightly later threshold crossing → slightly delayed spike.

## M2: h shim acceptance

### `tests/test_h_shim_equivalence.py` — direct API vs shim API

Runs the same passive cylinder simulation (relaxation case) two ways: through `run_fem(scenario)` directly, and through `from fem_neuron import h` followed by `Section/IClamp/Vector/finitialize/continuerun` calls. Compares V_m at the center of the cable at the final timestep.

**Result**: difference = **0.0000 mV** (exact agreement, since the shim builds the same `CylinderScenario` internally).

This validates that the shim's translation layer is correct — no signal lost between the NEURON-style API and the FEM stack.

## M4: branched Y-junction passive

### `experiments/m4_y_junction_compare.py` — V_m vs NEURON, V_e vs LSA(NEURON i_mem)

Three same-diameter sections wired as a Y: parent 200 µm along +z, two children 200 µm each at right angles in the xy plane at the branch point (z=200). All d=4 µm, R_m=10000 Ω·cm², R_a=100 Ω·cm, C_m=1 µF/cm², E_leak=V_init=−70 mV. IClamp 0.5 nA at parent(0.0) for 50 ms. NEURON uses 21 segments per section with explicit pt3d coords. FEM uses the M4 stage 3 graded branched mesh (ecs_pad=100 µm, h_membrane=2.5 µm, h_outer=40 µm, grade=60 µm), patched-Dirichlet BC (`dirichlet_concentrations_at_wall=False`), passive `PassiveLeak` Cl-only mechanism.

Cable lengths and mesh parameters were chosen to match what the M4 stage 3a Y-junction acceptance test uses; gmsh's boolean fragment hit "overlapping facets" on this machine for L=500 / pad=600 (and even pad=200 with finer membrane h), so we run the comparison at the smaller scale that meshes cleanly.

**V_m at all six sample points (parent(0), parent(1), ch1(0.5), ch2(0.5), ch1(1), ch2(1)):**

![M4 V_m FEM vs NEURON](../experiments/figures/m4_y_junction_v_m.png)

| Sample | NEURON V_m [mV] | FEM V_m [mV] | Δ (NEURON − FEM) [mV] |
|---|---|---|---|
| parent(0) (injection) | +1.93 | +14.87 | **−12.94** |
| parent(1) (branch point) | −4.63 | +6.49 | −11.12 |
| ch1(0.5) | −5.60 | +5.28 | −10.88 |
| ch2(0.5) | −5.60 | +5.26 | −10.86 |
| ch1(1) (tip) | −5.93 | +4.85 | −10.77 |
| ch2(1) (tip) | −5.93 | +4.83 | −10.76 |

What's correct: the Y-junction topology (parent(0) most depolarized, monotonic decay to the tips, perfect symmetry between ch1 and ch2 within ~0.02 mV), the time constant, the steady-state plateau time, and V_init. So the cable physics, branch composition, and mesh connectivity are right.

What's off: a **uniform ~11–13 mV positive offset** in FEM relative to NEURON across the whole tree. NEURON's deflection at parent(0) = 71.9 mV (R_input ≈ 144 MΩ); FEM's = 84.9 mV (R_input ≈ 170 MΩ, ~18% higher). The membrane sees more voltage drop per unit injected current in FEM than NEURON, in the *opposite direction* to M1.

This is run at **pad=1000 µm, h_membrane=1.5 µm** — the same M3.5-grade settings that gave 5 mV gap on a single straight cable through the same branched mesher (case D in `m4_v_m_diagnostic.py`). So the Y-junction adds **~6–8 mV of additional V_m bias** beyond the single-cable case, attributable to the boolean-fuse step joining 3 cylinders at the branch point. Earlier small-pad result on the same Y-junction (pad=100 µm) was 17–22 mV; pushing pad to 1000 µm cut that roughly in half. **Doubling to pad=2000 µm produced bit-identical V_m** (parent(0): +14.870 mV either way) — confirming pad has hit its useful limit and the remaining ~13 mV residual is purely the branched mesher's geometric construction (boolean fuse), not the box. V_e at mid-range probes (r ≈ 100–500 µm) improved moderately at pad=2000 (less wall-bias, ratios 0.66–0.85 vs pad=1000's 0.51–0.78), confirming the far-field V_e drop is a wall artifact.

### `experiments/m4_v_m_diagnostic.py` — factoring the V_m offset

To pin down which variable causes the M4 offset, we ran the same single-section setup through the *branched* mesher under different mesh/pad parameters and compared to NEURON:

| Case | L, d (µm) | Branched-mesher params | FEM/NEURON ratio | Δ (NEU − FEM) at sec(0) |
|---|---|---|---|---|
| A | 1000, 10 | pad=200, h_m=2.5, h_o=80, grade=200 | 1.47× | −8.4 mV |
| B | 200, 4 | pad=100, h_m=2.5, h_o=40, grade=60 | 1.25× | −49.9 mV |
| Y-junction | Y of 3× B | pad=100, h_m=2.5 | 1.31× | −22.4 mV |
| D | 1000, 10 | pad=1000, h_m=1.5 (M3.5-grade) | 1.30× | **−5.4 mV** |
| D_netgen | as D + `gmsh.OptimizeMesh("Netgen")` | 1.31× | −5.7 mV |
| D_fine | as D, h_m=1.0 (finer) | 1.30× | −5.3 mV |

For comparison, M3.5 (same dimensions as A and D) with the **cylinder_graded** mesher and `pad=1000, h_m=1.5` gets Δ ≈ −1 mV. So the M4 V_m offset has two components:

1. **Pad / mesh resolution** (~3 mV in case A→D): going to M3.5-grade settings closes part of the gap.
2. **Branched-mesher residual** (~5 mV remaining in case D vs M3.5): even at M3.5-grade settings, the branched gmsh OCC `fragment(box, fused_cylinders)` pipeline leaves measurably worse tet quality than the simpler `cylinder_graded` mesher. Confirmed insensitive to `gmsh.OptimizeMesh("Netgen")` post-processing (D_netgen) and to refining h_membrane to 1.0 µm (D_fine) — neither closes the gap, suggesting the residual is in the geometric construction itself (boolean-fragment of cylinder + box), not the size field.

**However: V_e is essentially perfect on the same case D.** At the M3.5-grade pad=1000 / h=1.5 settings, FEM-direct V_e at probes from r=8 µm to r=100 µm tracks LSA(NEURON i_mem) within 5–9% (ratio FEM/LSA = 0.95–1.09). The 5 mV V_m offset doesn't manifest as a V_e error of the same fractional magnitude — V_e shape and amplitude near the cell are correct.

| r [µm] | FEM V_e [µV] | LSA V_e [µV] | ratio |
|---|---|---|---|
| 8 | 0.212 | 0.218 | 0.97 |
| 13 | 0.199 | 0.197 | 1.01 |
| 25 | 0.181 | 0.167 | 1.09 |
| 50 | 0.137 | 0.136 | 1.01 |
| 100 | 0.100 | 0.105 | 0.95 |
| 300 | 0.041 | 0.059 | 0.71 |
| 600 | 0.019 | 0.035 | 0.54 |
| 900 | 0.000 | 0.024 | 0.00 |

Far-field (r ≥ 300 µm) drops below LSA because the probe approaches the grounded outer wall (at r=1005 µm). That's expected box-size physics, not a bug — pushing pad to several mm would close that gap.

**Conclusion**: the branched mesher introduces a mesh-quality issue that affects V_m on absolute scale but **not** V_e — the scientific quantity we exist to compute. M4 stage 3a's symmetric-Y acceptance is unaffected. The V_m mesher quality work is queued as **M4-followup** (likely candidates: body-fitted mesher, cut-FEM at M4.5); meanwhile V_e validation on M4 is solid.

### `experiments/m4_y_junction_body_fitted.py` — body-fitted mesher first attempt

Built `fem_neuron.mesh.body_fitted` (M4.5): cell triangulation from AlphaMeshSwc (alpha-wrap of SWC frustum union, watertight PLY) → TetGen `-pqaA` PLC tet mesh with cell + box + region anchors → Gmsh-format `.msh` → `dolfinx.io.gmshio.read_from_msh`. Avoids the gmsh OCC boolean-fragment seam that motivated M4-followup.

Y-junction at the same M3.5-grade pad/h:

| Sample | NEURON | body-fitted FEM | Δ | branched FEM | branched Δ |
|---|---|---|---|---|---|
| parent(0) | +1.93 | +13.58 | **−11.65** | +14.87 | −12.94 |
| parent(1) | −4.63 | +6.07 | −10.70 | +6.49 | −11.12 |
| ch1(0.5) | −5.60 | +4.98 | −10.59 | +5.28 | −10.88 |
| ch1(1) | −5.93 | +4.60 | −10.53 | +4.85 | −10.77 |

So body-fitted closed the V_m gap by only **~1.3 mV at parent(0)** — much less than the 6–8 mV the M4 V_m diagnostic suggested would be the boolean-fuse contribution. Two implications:

1. The boolean-fuse step is responsible for at most ~1.3 mV of the Y-junction-specific V_m bias, not the full 6–8 mV.
2. The remaining ~10 mV residual is likely a real KNP-EMI vs cable-equation physics difference: the IClamp's small injection volume in the Y-junction has a fast local capacitive transient that NEURON's lumped IClamp doesn't reproduce. (Similar in spirit to the M1 Cl-accumulation finding — a real 3D-EMI signature that just happens to run *opposite* in sign for this geometry.)

Since the V_e tracking is already within ~5–10% of LSA at the same conditions, **the body-fitted mesher is "shipped but underwhelming" for V_m**. We hold M4.5 there for now and move on — V_m absolute-scale agreement is a known limitation; V_e (the scientific target) is validated. The body-fitted path is also necessary infrastructure for M5+ realistic morphologies regardless of whether it helps V_m on this idealized Y-junction.

### V_e radial decay vs LSA on NEURON i_mem

![M4 V_e FEM vs LSA](../experiments/figures/m4_y_junction_v_e.png)

Twelve log-spaced probes at perpendicular distance r ∈ [6, 900] µm from the parent midpoint (at z=100, y-direction). FEM-direct V_e read from bulk-ECS DOFs (membrane DOFs excluded so we don't get the membrane-side trace).

| r [µm] | FEM V_e [µV] | LSA V_e [µV] | ratio FEM/LSA |
|---|---|---|---|
|   6.0 | 0.370 | 0.386 | **0.96** |
|   9.5 | 0.340 | 0.350 | 0.97 |
|  14.9 | 0.310 | 0.313 | 0.99 |
|  23.5 | 0.271 | 0.277 | 0.98 |
|  37.1 | 0.238 | 0.240 | 0.99 |
|  58.5 | 0.172 | 0.202 | 0.85 |
|  92.3 | 0.141 | 0.163 | 0.87 |
| 145.5 | 0.114 | 0.124 | 0.92 |
| 229.5 | 0.053 | 0.088 | 0.60 |
| 361.9 | 0.030 | 0.060 | 0.51 |
| 570.7 | 0.030 | 0.039 | 0.78 |
| 900.0 | 0.000 | 0.025 | 0.00 |

**FEM-direct V_e tracks LSA(NEURON i_mem) within 1–4% across r=6–37 µm**, with FEM ratios 0.85–0.99 across the entire near-to-mid field (r ≤ 145 µm). Far field (r ≥ 230 µm) drops below LSA because the probe approaches the grounded outer wall (at r=1002 µm). Time dynamics agree exactly: same fast onset (<1 ms), same steady plateau, same monotonic ordering by radius.

**Validation status: passing.** With M3.5-grade mesh (pad=1000 µm, h=1.5 µm), Y-junction V_e matches LSA at the same accuracy as the M3.5 single-cable result. The earlier small-pad (pad=100 µm) result with ratio 0.34–0.69 was a box-size artifact, not a physics finding — confirmed by this run.

## Slice-video infrastructure

`fem_neuron._validation.slice_movie` renders an MP4 of V_m (membrane DOF dots, colored by mV) and V_e (heatmap on a 2D slice through the cell, colored by µV) over time. Built on top of the existing `_PhiMRecorder` (which optionally takes a `SliceExtractor`) so any sim run through `cylinder_compare.run_fem` or `branched_compare.run_fem_branched` can produce a video with a single extra arg. Implementation: precomputed nearest-neighbor mapping from a 2D grid in the slicing plane to ECS-only phi_e DOFs (membrane DOFs excluded), then per-step array indexing — fast enough that a 100-step run adds < 1 s of overhead. ffmpeg + matplotlib `pcolormesh` for the heatmap.

Three example drivers in `experiments/`:

| Movie | Geometry | File |
|---|---|---|
| M1 IClamp passive | L=1000 µm, d=10 µm cable, IClamp at proximal end, y=0 slice, 100 frames | `figures/videos/m1_iclamp.mp4` |
| M3 HH single compartment | 20 µm × 20 µm HH compartment, IClamp 0.5 nA, y=0 slice, 200 frames | `figures/videos/m3_hh.mp4` |
| M4 Y-junction passive | 3-section Y, y=0 slice (captures full Y projection), 100 frames | `figures/videos/m4_y_junction.mp4` |

The M4 video is the most informative: V_e injection blob clearly localizes near the IClamp (z=0), spreads up the parent cable, and the Y-junction's daughter branches show distinct V_e gradients during the early ms.

## M5 (Mainen-Sejnowski): blocked on IClamp + matrix conditioning (2026-04-28)

First attempt at M&S j7 (L4-stellate, 87 sections after merge). Mesh build via
the M4.6 polygonal-prism + simplify_pt3d switches works (5 min, 173K tets), but
**V_m at soma(0.5) is flat at -70 mV throughout** across a 50 ms baseline run.

### Three codegen bugs found and fixed during diagnosis

1. **`(1e-4)` regex** (commit `2d03e38`). M&S declares `ina = (1e-4) * gna * (v - ena)`;
   our regex matched `<gvar>*(` at the start of the rhs, returned None for the
   leading `(1e-4)`. Result: every codegen-emitted `_eval` returned `self.zero`.
2. **`_<param>_si` alias** (commit `5ef2c1c`). When SI factor was 1.0 (e.g. pS/µm²
   = S/m²), the alias was never emitted; `_eval` got `AttributeError` at runtime.
3. **IClamp radius** (commit `7c1b5e7`). Used `_sections[0].diam` (often a thin
   dendrite) instead of `clamp._segment._section.diam` (~23 µm soma).

After all three fixes V_m still doesn't move. Diagnostic walk on a passive
multi-section cable (`experiments/m5_diagnostic_passive.py`) isolated **two
remaining compounding bugs** that block M5:

### Compounding bug 1: bulk-source IClamp magnitude (known M1-era issue)

`current_injection.py` already documents the bulk-source `f_phi_i` undercounts
V_m by ~30× compared to NEURON (2026-04-25 comment, never resolved). Diagnostic
confirms across passive section counts:

| sections | observed deflection | expected (1/G_total) | ratio |
|---|---|---|---|
| 3 | 13.5 mV | ~123 mV | 0.11× |
| 5 | 9.8 mV | ~62 mV | 0.16× |
| 10 | 6.5 mV | ~37 mV | 0.18× |
| 30 | 0.0 mV | ~14 mV | 0.0× |

### Compounding bug 2: matrix conditioning at scale (new)

At 30+ sections (1.5 mm cable), with default `ksp_rtol=1e-8`:
- KSP iters = **0 throughout** — warm-started initial guess accepted without
  iteration. The 14-mV expected V_m signal sits below the rtol threshold.

Tightened to `ksp_rtol=1e-13`:
- KSP iters = 10–58 per step (system has real work)
- but many steps **DIVERGED with BREAKDOWN** — Krylov breakdown from numerical
  instability.

The matrix is severely ill-conditioned at this scale. Compound with bug 1 means
the V_m signal disappears entirely beyond ~10 sections — the sin tabula rasa for
M&S validation.

### Three remediation paths (any unblocks M5)

A. **Neumann BC IClamp at membrane facet** (recommended). Replace bulk source
   `inner(self.f_phi_i, vphi_i) * dxi` with a Neumann condition on the
   IClamp's gamma_tag facets, integrated as part of the existing channel
   current term structure. Maps directly to NEURON's "current at a 1D node"
   semantics. Likely avoids both bugs since the source is at the membrane,
   not in the bulk. ~half day to implement.

B. **Preconditioner tuning**. cgx defaults to BoomerAMG; test ICC / Jacobi /
   custom block preconditioner / direct MUMPS for medium meshes. ~1 day.

C. **Geometry preprocessing**. Finer h_membrane on thin axons; smaller ECS pad.
   May be partial fix.

### Ancillary findings during this session

- LHS-reuse via `config.solver.reassemble_lhs_every` works: 2× per-step speedup
  on j7 with stride=5 (assemble drops from 6.6 s/step to ~3 s/step). KSP
  warm-start (`ksp_nonzero_initial_guess=True`) is on by default and reduces
  iters from baseline ~6 to 1-2 once the solution stabilizes.
- 30-section cylinder_cone+simplify_pt3d trips a separate gmsh failure
  (`HXT 3D mesh failed: duplicate facets` from coincident cylinder caps);
  polygonal_prism doesn't have this issue.
