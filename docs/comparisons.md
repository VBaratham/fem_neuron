# NEURON vs fem_neuron — side-by-side comparisons

Each plot below runs the same `run(h)` function once with `from neuron
import h` and once with `from fem_neuron import h`, and overlays both
**V_m** at the recording site (top panel) and **V_e** at ECS probes
(bottom panels). Each scenario lives in `comparisons/<name>/scenario.py`;
the shared driver is `comparisons/runner.py`:

```bash
python comparisons/runner.py passive_cylinder
python comparisons/runner.py ms_j7_diag
python comparisons/runner.py ms_j7_diag --tag adaptive   # variant run kept side by side
python comparisons/runner.py ms_j7_diag --replot         # re-plot from saved traces
```

V_e on the NEURON side is the Holt-Koch line-source approximation (LSA)
applied to per-segment `i_membrane_`; on the fem_neuron side it's the
solver's `phi_e` snapped to the nearest ECS DOF. Both are in µV.

These plots get regenerated as the simulator improves; the gap between
the two traces is the headline regression metric. The plots
were regenerated on 2026-12-28 after the per-section codegen fix (see
the README's "Note on older results"), except `hh_cylinder`, which dates
from April 2026. The j7 plots predate the membrane-tagging fix made
later that day and are being re-run.

All scenarios at a glance (`python comparisons/summary.py`):

![NEURON vs fem_neuron summary](figs/comparison_summary.png)

| Scenario | Geometry | V_m agreement |
|---|---|---|
| `passive_cylinder` | 1000 × 10 µm passive cable | shape and τ match; steady state +5 mV (IClamp focality, below) |
| `two_section` | fat soma + thin axon, passive | axon V_m within ~1.3 mV after 4 ms |
| `hh_single` | single HH compartment | AP peak/AHP match; ~1 ms later |
| `hh_cylinder` | 500 × 2 µm HH axon | propagating AP; biphasic V_e dipole |
| `ms_iseg_cylinder` | M&S na/kv/pas at iseg densities on a cylinder | peak +49.0 / +49.0 mV, AHP −77.0 / −77.0 mV, spike 0.03 ms early |
| `ms_j7_diag` | M&S 1996 j7, 87 sections, 1 nA soma step | axon at the soma surface, soma area matched: iseg AP +60 vs +57 mV, 0.30 ms late; soma peak +33 vs +38 mV |
| `ms_j7` | M&S 1996 j7, paper fig1b protocol (0.07 nA) | one AP each; iseg peak +55.5 / +54.8 mV, soma +28 / +34 mV; FEM fires 3.0 ms early (36.25 vs 39.23 ms) |
| `hay2011` | Hay 2011 L5b PC, 196 sections | first full run: one AP each, soma peak +38 / +40 mV, 0.48 ms late (straightened sections lose axial resistance; fixed, rerun in progress) |

> **IClamp bug, fixed 2026-12-28. Every FEM trace and figure on this page
> predates the fix.** The clamp current filled a sphere around the clamp
> whose radius was the section's *diameter*, so it also entered attached
> sections (about 9% of the injected volume on j7 and Hay lay outside the
> soma). It also switched on one time step early. On a passive soma +
> initial segment + myelin, the voltage drop along the myelin was 4.4 mV
> instead of NEURON's 14.7; it is now 14.7
> (`tests/test_iclamp_confined.py`). The leak turned out not to be what
> delays j7's spike.
>
> **j7's axon was fused to a dendrite in every run on this page.** Along
> +y the axon passes a dendrite 43 µm out, and the mesher joined them,
> loading the initial segment with a dendrite tree. The untraced axon is
> now turned 70° about the soma's axis on both backends, and the mesher
> warns about such contacts (Hay cell1 has none; j7 has one more, between
> two dendrites beside the soma). A soma + axon with j7's channels and no
> dendrites matches NEURON: initial-segment peak +58.4 / +58.3 mV, minimum
> −89.7 / −89.8 mV. Reruns are in progress; the explanations below for the
> remaining mismatches will change.

## passive_cylinder

1000 µm × 10 µm passive cable, 0.5 nA step at the midpoint.

![passive_cylinder overlay](../comparisons/passive_cylinder/overlay.png)

> **Why fem_neuron's V_m steady-state is ~5 mV above NEURON's:** the
> two backends represent the IClamp differently. NEURON binds it to
> the segment containing `x=0.5` (with `nseg=21`, that's a 47.6 µm
> slab of cable getting the current spread uniformly). fem_neuron's
> bulk_source delivers the same total current into a much smaller
> 3D region (~10 µm sphere around the inj point). Same total
> current, more spatially concentrated → higher V_m at the inj
> point.

## two_section

20 µm soma joined end-to-axis to a 500 × 2 µm axon, passive, 0.1 nA at
the soma; V_m at axon(0.5). Isolates the branched mesher's section
junction from any channel physics.

![two_section overlay](../comparisons/two_section/overlay.png)

## hh_single

Single HH compartment, 0.4 nA step.

![hh_single overlay](../comparisons/hh_single/overlay.png)

## hh_cylinder

500 µm × 2 µm axon-like cylinder with HH, 21 segments. Brief 1 ms × 1 nA
pulse at sec(0) triggers an AP that propagates to the middle. As the
AP wavefront passes the recording site, the V_e probe sees the classic
biphasic dipole (Na sink leading, K source trailing).

![hh_cylinder overlay](../comparisons/hh_cylinder/overlay.png)

## ms_iseg_cylinder

100 µm × 2 µm cylinder with the Mainen & Sejnowski `na`, `kv` and `pas`
mechanisms at the paper's initial-segment densities (gNa = 30000,
gKv = 2000 pS/µm²), 37 °C, 1 nA × 1 ms. Exercises the codegen-translated
M&S channels without j7's morphology.

![ms_iseg_cylinder overlay](../comparisons/ms_iseg_cylinder/overlay.png)

With NEURON's default reversals on both sides (`bio.reversal_source =
"nmodl_assigned"`), the AP matches to 0.1 mV. The same scenario with
cgx's Nernst reversals peaks 13 mV higher with an 11 mV deeper AHP — the
reversal choice, not the channels, was the difference.

## ms_j7_diag

Mainen & Sejnowski 1996 layer-4 spiny stellate (cell `j7`, 87 sections
after merging sub-resolution nodes, HOC-loaded via `demofig1.hoc`), all
six M&S channels through codegen. 1 nA step at the soma from t = 1 ms.
Cell files aren't redistributed — run `python comparisons/ms_j7/setup.py`
once to fetch ModelDB 2488 and compile the mechanisms.

![ms_j7_diag overlay](../comparisons/ms_j7_diag/overlay.png)

`diag_compare.py` overlays V_m at three sites plus the Na/Kv gates at the
initial segment and [Ca]_i, NEURON vs FEM:

![ms_j7_diag variable-by-variable](../comparisons/ms_j7_diag/diag_compare.png)

**Both plots above, and the summary figure's j7 panel, predate the
membrane-tagging fix.** The mesher used to give each membrane face to the
section with the nearest centerline, so the soma kept only 413 of its
1543 µm² and 128 µm² of it got the axon's Na density. That inflated the
soma AP. `axon_shift_compare.py` shows what fixing it does:

![j7 tagging and axon placement](../comparisons/ms_j7_diag/axon_shift_compare.png)

| Run | iseg peak | soma peak | soma min after AP |
|---|---|---|---|
| NEURON | +57.2 mV @ 2.40 ms | +38.4 mV @ 2.55 ms | −53.2 mV |
| NEURON, soma membrane ×1.98 | +57.0 mV @ 2.53 ms | +36.3 mV @ 2.68 ms | −57.9 mV |
| FEM, old tagging | +56.2 mV @ 2.73 ms | +52.3 mV @ 2.83 ms | −62.5 mV |
| FEM, fixed tagging | +54.4 mV @ 3.08 ms | +2.4 mV @ 3.48 ms | −27.1 mV |
| FEM, fixed tagging, axon moved | +59.2 mV @ 2.83 ms | +30.9 mV @ 2.98 ms | −54.7 mV |
| FEM, same, soma area matched | +59.6 mV @ 2.70 ms | +33.1 mV @ 2.85 ms | −50.2 mV |

The axon has no traced points, and NEURON's `define_shape()` starts it at
the soma's center, burying the whole hillock (no membrane, no Na
channels). `ms_j7` now slides it 11.3 µm out to the soma surface on both
backends (`FEM_AXON_SHIFT_UM=0` turns this off).

The mesh also counts the soma cylinder's end caps, 1.98× NEURON's soma
membrane. `bio.match_membrane_area="soma"` (on for `ms_j7`) scales the
soma's capacitance and channels back to NEURON's area; it removes 0.13 ms
of delay and 2 mV of soma shortfall, as the NEURON ×1.98 run predicted.

These runs used `axial_conductivity_scale` = 0.53 and equal-area
straightening; see hay2011 below for why that changed (rerun in progress).

Open items: the spike is still 0.30 ms late, the soma peak 5 mV low, and
the initial segment repolarises more slowly (−174 vs −254 mV/ms), all
unexplained; straightening doesn't account for them. `define_shape()` also slides every traced dendrite tree so
its trunk starts at the center of one soma end (the traced starts are
6.5–17 µm apart), which runs four of the six trunks 13–15 µm through the
soma.

**LHS reuse.** Reassembling (and refactoring) the matrix every step is
most of the cost. A fixed stride diverges at AP onset; reassembling
whenever V_m moves > 1 mV (`solver.reassemble_lhs_dv_mV`) matches
per-step reassembly to 0.18 mV with 114 of 200 assemblies
(`stride_compare.py`):

![LHS reuse policies](../comparisons/ms_j7_diag/stride_compare.png)

## ms_j7

The paper's fig1b protocol on the same cell: 0.07 nA at the soma from
t = 5 ms, same geometry and soma-area settings as above.

![j7 fig1b protocol](../comparisons/ms_j7/fig1b_compare.png)

| Run | iseg peak | soma peak | iseg fastest fall |
|---|---|---|---|
| NEURON, 0.070 nA | +54.8 mV @ 39.23 ms | +33.8 mV | −226 mV/ms |
| NEURON, 0.074 nA | +54.9 mV @ 36.25 ms | +34.0 mV | −227 mV/ms |
| FEM, 0.070 nA | +55.5 mV @ 36.25 ms | +28.3 mV | −175 mV/ms |

The slow ramp to threshold makes spike time very sensitive to drive: 6%
more current moves NEURON's spike by the same 3 ms. NEURON's own time-step
error is small here (0.15 ms between dt = 25 and 5 µs).

Open items: the FEM soma peak is 5.5 mV low, the initial segment's AHP
stops near −66 mV instead of −74 mV. V_e around the spike is 1.8× the
line-source value at 20 µm (2.1× at 100 µm) because
`axial_conductivity_scale` = 0.53 was also applied to the extracellular
space (1/0.53 = 1.9); fixed since, rerun pending. `fig1b_compare.py` makes the
figure; the NEURON traces for it run to 45 ms.

## hay2011

Hay et al. 2011 layer-5b pyramidal cell (cell1, biophys3; ModelDB
139653), built by Hay's own template through Import3d — axon replaced by
two 30 µm stubs, 196 sections — with all of its BBP-style channels
through codegen. 1.9 nA × 5 ms pulse at the soma. Fetch with
`python comparisons/hay2011/setup.py`.

The first full run fires one AP like NEURON: soma peak +38.0 mV @ 6.05 ms
vs +39.5 @ 5.58, and an apical depolarisation (504 µm from the soma) to
−12.5 mV vs −25.0. Most of this comes from the mesh. Each section is
straightened to a chord whose diameter was set to keep the membrane area,
and a shorter, fatter section has less axial resistance: 35% less for the
median Hay section (18% for j7). NEURON given those per-section
resistances spikes at 6.18 ms with an apical peak of −17.9 mV, so they
account for the delay and over half of the apical difference. Averaging
channel densities per section moves the apical peak by under 1 mV.

With `bio.match_membrane_area="all"` straightened sections now keep their
axial resistance, and every section's membrane is scaled to NEURON's area.
The conductivity itself is right: a passive cable's length constant gives
1.04 S/m at `axial_conductivity_scale` = 1.0 (1.05 from the ion constants)
and 0.55 at 0.53, so the scale is now 100/Ra (0.667 for j7, 1.0 for Hay).
The earlier 0.53 for j7 partly compensated for the lost resistance. Rerun
in progress.
