# Results

What's been validated, what's still open. One section per validation script.

## High-level summary

- **M1 (passive cylinder)**: FEM stack works end-to-end. With graded mesh + pad=1000 µm (mm-scale box), V_m at sec(0) = -51.85 mV vs NEURON's -52.14 — gap **0.3 mV**. The previously-reported 4 mV V_m gap was largely a numerical artifact from coarse staircase mesh + small box, not the KNP-EMI Cl-accumulation effect we initially blamed. (Cl accumulation is a real but smaller residual effect.)
- **M2 (h shim)**: drives the FEM stack from a NEURON-style API. Acceptance test confirms 0.000 mV difference between shim-driven and direct-driven simulations of the same scenario.
- **M3 (HH single compartment)**: AP shape matches NEURON to ~2-3 mV on peaks/AHPs once reversal potentials are aligned. Slight (~3 ms) inter-spike timing offset, smaller now that M1 V_m gap is reduced.
- **M3.5 (graded mesh + V_e validation)**: ✅ **passing**. Headline result on the M1 IClamp scenario with graded gmsh mesh + ecs_pad=1000 µm: LSA on NEURON i_mem and LSA on FEM i_mem **agree within ~5-7% across r=6 to r=900 µm at z=-300** — FEM and NEURON produce essentially the same membrane currents. **FEM-direct V_e tracks LSA within ~20%** (smooth log-radial decay), the remaining gap attributable to finite-box / mesh-resolution / time-discretization. Bonus: with mm-scale box, the unpatched and patched cgx Dirichlet paths give identical results — our `dirichlet_concentrations_at_wall=False` patch is only critical for small (≤100 µm) boxes.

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

### `examples/m1_cable_compare.py` — headline FEM vs NEURON comparison

Runs both the relaxation case (no injection, V_m → E_leak) and the IClamp case (steady-state cable shape), plots V_m(t) at sample axial positions and V_m(z) at snapshot times.

**Relaxation:**

![relaxation V_m(t)](../examples/figures/m1_relax_temporal.png)

![relaxation V_m(x)](../examples/figures/m1_relax_spatial.png)

V_m relaxes from -65 mV to -70 mV with the right time constant. FEM, NEURON, and analytic agree to <0.1 mV. V_m(z) is uniform along the cable (correct: no spatial gradient with no injection). This case is the cleanest validation we have.

**IClamp steady-state shape:**

![IClamp V_m(x) steady state](../examples/figures/m1_iclamp_steady_state.png)

NEURON and analytic match each other (cable equation working). FEM has the right cable shape but is offset ~4 mV under NEURON across the cable. The cable is electrotonically short (λ ≈ 1.58 mm > L = 1 mm) so V_m is mostly flat along the cable in both simulators.

### `examples/m1_phi_e_diagnostic.py` — phi_e at the membrane

Tests whether the gap comes from V_e ≠ 0 at the membrane (NEURON's cable equation assumes V_e = 0 there).

![phi_e diagnostic](../examples/figures/m1_phi_e_diagnostic.png)

**Result (post-fix)**: φ_e at the membrane is **+0.4 mV** (uniform along cable) while the V_m gap is ~3.7 mV. This explains ~10% of the gap. Most of the gap is in φ_i itself.

### `examples/m1_force_ve_zero.py` — pin phi_e = 0 directly at the membrane

Aggressive test: add a Dirichlet BC pinning phi_e = 0 directly on every membrane facet, forcing NEURON's V_e=0 assumption *exactly*.

![force V_e zero](../examples/figures/m1_force_ve_zero.png)

**Result (post-fix)**: V_m_FEM moves by **0.12 mV** when this BC is added, recovering only 1.1% of the gap. The "ECS axial conduction" / "current shortcuts via ECS" hypothesis is dead. Whatever's causing the gap, it's not in the ECS.

### `examples/m1_ecs_pad_sweep.py` — ECS box thickness

Tests whether the gap comes from the grounded outer wall of the ECS being too close to the membrane (current "shortcut" hypothesis).

![ECS pad sweep](../examples/figures/m1_ecs_pad_sweep.png)

**Result (post-fix)**: pushing the wall from 10 µm to 60 µm changes the V_m gap by <0.5 mV (gap actually grows slightly: 3.79 → 4.22 → 4.26 mV). The ECS-shortcut hypothesis is wrong; the gap doesn't depend on outer-wall distance.

### `examples/m1_charge_balance.py` — where does the injected current go?

Quantifies how much of I_inj is going through the membrane vs being absorbed by bulk concentration changes (Nernst-Planck dynamics).

![charge balance](../examples/figures/m1_charge_balance.png)

**Result (post-fix)**: I_membrane (from `g_leak × ⟨V_m⟩ × A`) = **0.40 nA = 80% of I_inj**. Bulk dQ/dt is dominated by Cl accumulating in ICS (Δc_Cl ≈ +3.2 mol/m³ over 50 ms). The "missing" 20% of I_inj never reaches the membrane — it's absorbed into bulk Cl accumulation.

**This is the dominant explanation for the V_m gap.** With effective drive of 0.4 nA instead of 0.5 nA, the FEM cable's V_m deflection is V_m_eff / V_m_NEURON = 0.4/0.5 = 80% of NEURON's. NEURON deflection at sec(0) = 18 mV → predicted FEM deflection = 14 mV → V_m_FEM = -56 mV. **Matches the observed -55.9 mV at sec(0).**

This is a real KNP-EMI vs cable-equation physics difference, not a numerical bug. NEURON's cable has no concentration dynamics; the IClamp current goes entirely into transmembrane leak. KNP-EMI has Nernst-Planck dynamics, so injected current splits between leak and bulk ion accumulation.

(The simple sum `I_membrane + dQ_bulk/dt` still doesn't cleanly close to I_inj — there's a sign-convention puzzle in cgx's potential equation that we haven't fully untangled. But the magnitude separation is convincing.)

### `examples/m1_long_timescale.py` — does V_m drift over 200 τ_m?

Tests the hypothesis that the gap is from slow Nernst-Planck dynamics — concentrations are still equilibrating at our usual 50 ms simulation, and on longer timescales V_m would drift toward NEURON's value.

![long-timescale](../examples/figures/m1_long_timescale.png)

**Result (pre-fix; rerun in flight)**: V_m hits -58.2 mV within 50 ms and stays there for the next 2 seconds. Cl concentration is still growing slowly but doesn't drag V_m. The gap is persistent at every practical timescale — not a slow-relaxation artifact.

### Summary of what we tested, ruled out, and what remains

**Confirmed primary cause:** ~80% of I_inj reaches the membrane; the remaining ~20% is absorbed by bulk Cl accumulation. This 20% drive deficit produces almost exactly the ~4 mV V_m gap we observe. Real KNP-EMI vs cable-equation physics — exactly the kind of effect KNP-EMI was chosen to capture (Ca-dependent channels, MEA K⁺ accumulation, etc.).

**Ruled out:** ECS box too close · V_e ≠ 0 at membrane · ECS axial conduction · n_lateral mesh resolution · slow concentration relaxation · n_axial mesh resolution · sample-position bug (fixed 2026-04-26).

**Remaining puzzle:** charge bookkeeping doesn't cleanly close (sum of `I_membrane + dQ_bulk/dt` is off by a factor in cgx's sign convention). Doesn't change the conclusion but is worth tracing if we want a clean charge-conservation check.

### `examples/m1_cable_compare.py` — V_e LSA panel

For the IClamp scenario, three V_e curves at three radial probes (z=0, midpoint of cable):

![M1 V_e LSA](../examples/figures/m1_iclamp_v_e_lsa.png)

The wide FEM-vs-LSA gap (250 µV vs ~3 µV) at z=0 is **not** a boundary artifact. The pad-trend test (next section) shows FEM-direct V_e plateaus at ~258 µV regardless of pad (50, 100, 200 µm tested) at probes within 40 µm of the cable. **LSA's infinite-medium / line-source approximation fails fundamentally close to the cable** — the 3D Laplace solution produces a much larger V_e than LSA predicts. This is a real physics signature, exactly the kind of effect `fem_neuron` exists to characterize.

### `examples/m1_v_e_pad_trend.py` — V_e vs ECS pad

Sweep pad ∈ {50, 100, 200} µm at fixed probes (r=10, 25, 40 µm at z=-300 µm).

![V_e pad trend](../examples/figures/m1_v_e_pad_trend.png)

| pad (µm) | r=10 FEM | r=25 FEM | r=40 FEM |
|---|---|---|---|
| 50  | 258 µV | 263 µV | 390 µV |
| 100 | 258 µV | 258 µV | 258 µV |
| 200 | 258 µV | 258 µV | 258 µV |

LSA on NEURON i_mem (pad-independent reference): r=10: 3.78 µV; r=25: 2.98 µV; r=40: 2.57 µV.

**Result**: FEM-direct V_e is essentially insensitive to pad once pad ≥ 100 µm (the pad=50 r=40 outlier is the only spot where the wall was close enough to matter). The plateau value is ~70x bigger than LSA. So the FEM-vs-LSA gap is NOT a finite-box artifact — it's LSA's near-field error. (LSA assumes the line source sees infinite homogeneous medium; for probes within a few cable diameters of the membrane, the actual 3D field doesn't decay nearly as fast as LSA predicts.) Robin BC won't help here, since the disagreement isn't a boundary problem.

For probes at MEA-scale distances (100s of µm to mm), LSA is expected to be much more accurate. The interesting validation regime for fem_neuron is therefore the near-field — exactly where standard practice has been weakest.

## M3: HH single compartment

### `examples/m3_hh_single_compartment.py` — action potential shape

20 µm × 20 µm isopotential compartment. HH mechanism. I_inj = 0.5 nA continuous. Driven through `from fem_neuron import h`.

![HH AP](../examples/figures/m3_hh_single_compartment.png)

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
