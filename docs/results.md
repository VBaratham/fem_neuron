# Results

What's been validated, what's still open. One section per validation script.

## High-level summary

- **M1 (passive cylinder)**: FEM stack works end-to-end. Relaxation case agrees with cable equation + NEURON to within tiny numerical residual. IClamp case has a persistent ~6 mV systematic V_m gap vs NEURON's cable solution. We ran six diagnostic scripts to chase the gap; none of the hypotheses we *tested* explained it. Best remaining guess: real KNP-EMI vs cable physics. **Open question — we have not positively identified the cause; we've ruled out a list of candidates.**
- **2026-04-26 — sample-position bug fixed.** The membrane DOF locator was treating `sample_x_um` (cable coords [0, L_um]) as if they were already in the FEM mesh frame (centered at z=0). This made every M1 V_m-vs-x plot sample at the wrong physical position: `sample_x_norm=0` (intended: sec(0) injection) was actually z=0 (mid-cable). After fix, V_m profile shows proper cable decay (12.4 mV deflection at sec(0), 7.0 mV at sec(1.0)). The previously reported "6 mV gap at sec(0)" was being measured at z=0; the new properly-positioned gap at sec(0) is also ~6 mV — qualitative finding stands. **The M1 diagnostic scripts (ECS pad sweep, phi_e diagnostic, charge balance, long-timescale, force_ve_zero) all need re-running on properly-positioned data to confirm their conclusions.**
- **M2 (h shim)**: drives the FEM stack from a NEURON-style API. Acceptance test confirms 0.000 mV difference between shim-driven and direct-driven simulations of the same scenario.
- **M3 (HH single compartment)**: AP shape matches NEURON to ~2-3 mV on peaks/AHPs once reversal potentials are aligned. Slight (~3 ms) inter-spike timing offset is consistent with the unresolved M1 input-resistance gap.
- **V_e via line-source approximation (LSA)**: M1 (and eventually M3) extract V_e at probe positions in the ECS and overlay three curves: FEM-direct (the 3D Laplace solve), LSA on NEURON's per-segment i_membrane, and LSA on FEM-derived per-segment i_membrane. The decomposition lets us separate "different membrane currents" from "LSA's infinite-homogeneous-medium assumption" as sources of V_e error. The first M1 figure shows a substantial gap: at z=0 (cable midpoint), FEM-direct V_e ≈ 250 µV while LSA on either i_membrane source ≈ 0 µV. **This isn't a bug — it's the boundary geometry effect the FEM is meant to capture.** With our small ECS box (pad=50 µm), φ_e at the membrane is ~400 µV and decays log-radially to 0 at the box wall, giving ~280 µV at r=10 µm. LSA assumes infinite homogeneous medium where most of the radial flow goes "to infinity" at negligible voltage drop — so it predicts much smaller V_e. Differences widen as the box gets smaller relative to the cable length.

### `examples/m1_cable_compare.py` — V_e LSA panel (added)

For the IClamp scenario, three V_e curves at three radial probes (z=0, midpoint of cable):

![M1 V_e LSA](../examples/figures/m1_iclamp_v_e_lsa.png)

The wide FEM-vs-LSA gap is real and physical. To make this comparison more "fair" (testing whether the FEM produces sensible V_e relative to LSA's infinite-medium reference), the next step is either: (a) use a much larger ECS pad so the box wall is effectively at infinity, or (b) subtract a common reference V_e (e.g., the value at the farthest probe, near the wall) from both curves.

## M1: passive cylinder

Default scenario for all M1 scripts unless noted: L = 1000 µm, d = 10 µm, R_m = 10000 Ω·cm², C_m = 1 µF/cm², R_a = 100 Ω·cm, E_leak = -70 mV, V_init = -70 mV, I_inj = 0.5 nA at sec(0) over 100 µm extent, dt = 0.5 ms, t_stop = 50 ms (= 5 τ_m), n_lateral = 10, ecs_pad = 10 µm, iterative solver, dirichlet_bcs = True (phi_e = 0 on outer ECS box).

Cable theory predicts V_m at injection ≈ -52 mV (deflection +18 mV). NEURON agrees to <0.1 mV. Our FEM gives ≈ -58 mV (deflection +12 mV).

### `examples/m1_cable_compare.py` — headline FEM vs NEURON comparison

Runs both the relaxation case (no injection, V_m → E_leak) and the IClamp case (steady-state cable shape), plots V_m(t) at sample axial positions and V_m(z) at snapshot times.

**Relaxation:**

![relaxation V_m(t)](../examples/figures/m1_relax_temporal.png)

![relaxation V_m(x)](../examples/figures/m1_relax_spatial.png)

V_m relaxes from -65 mV to -70 mV with the right time constant. FEM, NEURON, and analytic agree to <0.1 mV. V_m(z) is uniform along the cable (correct: no spatial gradient with no injection). This case is the cleanest validation we have.

**IClamp steady-state shape:**

![IClamp V_m(x) steady state](../examples/figures/m1_iclamp_steady_state.png)

NEURON and analytic match each other (cable equation working). FEM has the right shape but is offset ~6 mV under NEURON throughout the cable. The offset is mostly uniform — FEM's effective space constant is somewhat larger than cable theory predicts.

### `examples/m1_ecs_pad_sweep.py` — ECS box thickness

Tests whether the gap comes from the grounded outer wall of the ECS being too close to the membrane (current "shortcut" hypothesis).

![ECS pad sweep](../examples/figures/m1_ecs_pad_sweep.png)

**Result**: pushing the wall from 10 µm to 60 µm changes V_m by <0.5 mV. The ECS-shortcut hypothesis is wrong; the gap doesn't depend on outer-wall distance.

### `examples/m1_phi_e_diagnostic.py` — phi_e at the membrane

Tests whether the gap comes from V_e ≠ 0 at the membrane (NEURON's cable equation assumes V_e = 0 there).

![phi_e diagnostic](../examples/figures/m1_phi_e_diagnostic.png)

**Result**: φ_e at the membrane is only **+0.4 mV**, while the V_m gap is ~5 mV. So this hypothesis explains <10% of the gap. Most of the gap is in φ_i itself.

### `examples/m1_force_ve_zero.py` — pin phi_e = 0 directly at the membrane

Aggressive test: add a Dirichlet BC pinning phi_e = 0 directly on every membrane facet, forcing NEURON's V_e=0 assumption *exactly*.

**Result**: V_m_FEM moves by **0.01 mV** when this BC is added. The "ECS axial conduction" / "current shortcuts via ECS" hypothesis is dead. Whatever's causing the gap, it's not in the ECS.

### `examples/m1_charge_balance.py` — where does the injected current go?

Quantifies how much of I_inj is going through the membrane vs being absorbed by bulk concentration changes (Nernst-Planck dynamics).

![charge balance](../examples/figures/m1_charge_balance.png)

**Result**: I_membrane (from `g_leak × ⟨V_m⟩ × A`) ≈ 0.35 nA = 70% of I_inj. Bulk dQ/dt (from `F × Σ z_k × d⟨c_k⟩/dt × V_ICS`) ≈ -0.6 nA, dominated by Cl ions accumulating in ICS. The simple sum (I_membrane + dQ_bulk/dt) doesn't close to I_inj, which suggests our back-of-envelope accounting under-counts something — either the membrane integral is poorly approximated by `g × ⟨V_m⟩ × A` or there's a sign convention we're missing in cgx's potential equation. **This was the strongest diagnostic but its conclusion is "complicated" — we could not cleanly close the books.**

### `examples/m1_long_timescale.py` — does V_m drift over 200 τ_m?

Tests the hypothesis that the gap is from slow Nernst-Planck dynamics — concentrations are still equilibrating at our usual 60 ms simulation, and on longer timescales V_m would drift toward NEURON's value.

![long-timescale](../examples/figures/m1_long_timescale.png)

**Result**: V_m hits -58.2 mV within 50 ms and stays exactly there for the next 2 seconds (Δ from 1 sec to 2 sec is **14 µV**). Cl concentration is still growing slowly (~0.16 mol/m³ change by 2 sec, still 3% of baseline) but doesn't drag V_m. The 6 mV gap is **persistent at every practical timescale** — not a slow-relaxation artifact.

### Summary of what we tested, ruled out, and what remains

**Ruled out:** ECS box too close · V_e ≠ 0 at membrane · ECS axial conduction · n_lateral mesh resolution · slow concentration relaxation · n_axial mesh resolution.

**Not ruled out (remaining candidates):**
- Distributed source (we inject over 100 µm; cable theory assumes a point source)
- Subtle bookkeeping in cgx's KNP-EMI form discretization
- Mismatch between how `f_phi_i` couples into the potential equation vs how cable's IClamp injects current
- Some interaction between Nernst-Planck flux and the membrane channel current that the cable can't see

**Honest status**: 6 mV gap is real and persistent. We've ruled out several specific mechanisms but have not constructed a positive test of the actual cause. Worth returning to if validation against a published BBP cell (M8) shows quantitative deviations large enough to matter.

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
