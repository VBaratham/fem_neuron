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
| `ms_j7_diag` | M&S 1996 j7, 87 sections, 1 nA soma step | iseg AP +57.2 / +57.2 mV, one time step (0.025 ms) late, AHP −74.8 / −75.0 mV; soma peak +34.5 / +38.4 mV |
| `ms_j7` | M&S 1996 j7, paper fig1b protocol (0.07 nA) | one AP each; iseg peak +55.1 / +54.8 mV, AHP −74.0 / −73.7 mV, soma +30.4 / +33.8 mV; FEM fires 3.3 ms early (35.98 vs 39.23 ms) after a 30 ms ramp |
| `hay2011` | Hay 2011 L5b PC, 196 sections | one AP each: soma peak +37.9 / +39.5 mV, 0.10 ms late; apical (504 µm) −20.6 / −25.0 mV |

> **`ms_j7`'s FEM V_e, and that in j7's dendrite-placement figure, is too
> small.** Past `grade_distance_um` the mesher ignored `h_outer_um`,
> leaving ~1 mm elements in the far field, and the walls held at 0 V were
> too close. With a known current leaving the membrane, the old j7 mesh
> recovers 77% of the exact potential near the soma and 40% at 200 µm.
> `ms_j7_diag` (97–89% now) and `hay2011` (88–80%) have been rerun.
> `tests/test_ecs_far_field.py` guards it. V_m is not affected.

> **Two bugs fixed on 2026-12-28 affect every FEM trace and figure on this
> page except those of `ms_j7_diag` and `hay2011`; reruns are in progress.**
>
> - *IClamp leak.* The clamp current filled a sphere whose radius was the
>   section's *diameter*, so it entered attached sections too (about 9% of
>   the injected volume on j7 and Hay), and it switched on one step early.
>   On a passive soma + initial segment + myelin the voltage drop along the
>   myelin was 4.4 mV instead of NEURON's 14.7
>   (`tests/test_iclamp_confined.py`).
> - *j7's axon was fused to a dendrite* (see `ms_j7_diag`). The mesher now
>   warns about such contacts; Hay cell1 has none.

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

**What it took to match.** The axon has no traced points, and NEURON's
`define_shape()` starts it at the soma's center and runs it along +y. That
buries the whole hillock in the soma, and 43 µm out the axon touches a
dendrite; the mesher fused the two, so the initial segment also had to
charge a dendrite tree. `ms_j7` slides the axon 11.3 µm out to the soma's
surface and turns it 70° about the soma's axis, for both backends
(`FEM_AXON_SHIFT_UM`, `FEM_AXON_ANGLE_DEG`); NEURON's voltages don't
change. `axon_shift_compare.py`:

![j7 with the axon fused and clear](../comparisons/ms_j7_diag/axon_shift_compare.png)

| Run | iseg peak | iseg min after AP | soma peak |
|---|---|---|---|
| NEURON | +57.2 mV @ 2.400 ms | −75.0 mV | +38.4 mV @ 2.550 ms |
| FEM, axon fused to a dendrite | +59.3 mV @ 2.700 ms | −67.2 mV | +35.6 mV @ 2.825 ms |
| FEM, axon clear | +57.2 mV @ 2.425 ms | −74.8 mV | +34.5 mV @ 2.575 ms |

The last run also switched to the HOC's `ena`/`ek`
(`bio.reversal_source = "nmodl_assigned"`), which on a soma + axon cut-down
lowers the peak by 3 mV and the AHP by 2 mV; the fused axon accounts for
the delay. All runs use `axial_conductivity_scale` = 100/Ra and
`match_membrane_area = "all"` (see hay2011).

**Dendrite placement.** `define_shape()` also starts all six dendrites at
one point, which runs four trunks through the soma and leaves two fused
about 16 µm from its center. `ms_j7` now moves each tree back to where it
was traced (`FEM_DENDRITES=shape` turns this off). The mesh then has no false contacts
and one section at the 3× cap on membrane scaling instead of four.
`dendrite_layout_compare.py`:

![j7 dendrite placement](../comparisons/ms_j7_diag/dendrite_layout_compare.png)

| Dendrites | iseg peak | soma peak |
|---|---|---|
| NEURON | +57.2 mV @ 2.400 ms | +38.4 mV @ 2.550 ms |
| FEM, one point | +57.2 mV @ 2.425 ms | +34.5 mV @ 2.575 ms |
| FEM, traced | +57.3 mV @ 2.375 ms | +34.7 mV @ 2.525 ms |

(The figure's V_e panel used the old far-field mesh.)

**The soma peak, 3.7 mV low, is mostly accounted for:**

| Cause | Share | Evidence |
|---|---|---|
| FEM time step (25 µs) | ~1.8 mV | the gap is 2.8 mV at 12.5 µs; extrapolated to 0 assuming first order |
| straightened dendrites | ~0.9 mV | NEURON given the same shapes |
| 12-sided cross-sections, and resistance where processes open into the soma (ρ/4a, absent from cable theory) | ~0.3 mV | added to NEURON |
| unexplained | ~0.7 mV | |

NEURON's own peak moves by at most 0.4 mV with finer segments or time
steps. The fused dendrites and capped sections weren't the cause (above),
the subthreshold charging curve matches NEURON to 0.1 mV, and the soma's two
ends stay within 0.22 mV of each other in the FEM although ~25 nA crosses it
at the peak.

`site_map.py` compares the spike's peak at the midpoint of every section:

![j7 spike peak in every section](../comparisons/ms_j7_diag/site_map.png)

The median dendrite is 0.4 mV lower in the FEM. The outlier, `a3_112`,
tapers from 3.25 to 0.25 µm.

**V_e: what the line-source estimate misses.** Before the spike the FEM's
V_e is within 4% of NEURON's line-source estimate out to 126 µm and 8% to
250 µm. During the spike they differ most near the soma.
`../ve_decomposition.py` puts NEURON's own currents into the FEM's 3D
geometry to separate the causes:

![j7 V_e decomposition](../comparisons/ms_j7_diag/ve_decomposition.png)

| V_e at 20 µm, opposite the axon | negative peak | peak-to-peak |
|---|---|---|
| NEURON currents, line sources | −7.2 µV | 17.3 µV |
| same, spread over the 3D membrane | −6.6 µV | 17.0 µV |
| same, cell interior insulating | −2.9 µV | 13.7 µV |
| FEM | −4.2 µV | 15.5 µV |

Spreading the currents over the real surface hardly matters. The cell body
does: it blocks current, so V_e from the axon is shadowed on the soma's
far side and raised on the near side. On a ring around the soma the
insulating cell changes the negative peak by these factors (NEURON's
currents in both cases):

| Direction from the axon | 0–40° | 100° | 130° | 160–170° |
|---|---|---|---|---|
| 20 µm | 1.0–1.1 | 0.74 | 0.57 | 0.4 |
| 40 µm | 1.1–1.2 | 0.87 | 0.67 | 0.4–0.5 |

The FEM lies between the two estimates at 20 µm; the rest is its slightly
different currents, including a spike one time step early. The shadow holds
on a mesh with 8× the elements (−2.7 instead of −2.9 µV). j7's axon was
not traced, so the direction itself is arbitrary.

**LHS reuse.** Reassembling (and refactoring) the matrix every step is
most of the cost. A fixed stride diverges at AP onset; reassembling
whenever V_m moves > 1 mV (`solver.reassemble_lhs_dv_mV`) matches
per-step reassembly to 0.18 mV with 114 of 200 assemblies
(`stride_compare.py`):

![LHS reuse policies](../comparisons/ms_j7_diag/stride_compare.png)

## ms_j7

The paper's fig1b protocol on the same cell: 0.07 nA at the soma from
t = 5 ms, with the axon clear and the dendrites at their traced positions.

![j7 fig1b protocol](../comparisons/ms_j7/fig1b_compare.png)

| Run | iseg peak | iseg min after AP | soma peak |
|---|---|---|---|
| NEURON, 0.070 nA | +54.8 mV @ 39.23 ms | −73.7 mV | +33.8 mV |
| NEURON, 0.074 nA | +54.9 mV @ 36.25 ms | −73.8 mV | +34.0 mV |
| FEM, 0.070 nA, axon fused to a dendrite | +55.5 mV @ 36.25 ms | −66.0 mV | +28.3 mV |
| FEM, 0.070 nA | +55.1 mV @ 35.98 ms | −74.0 mV | +30.4 mV |

The spike's shape at the initial segment matches; it comes 3.3 ms early.
The cell creeps toward threshold for 30 ms, which amplifies small
differences: in NEURON, 3% less leak brings the spike 1.0 ms forward, 2%
more Na 0.9 ms, 6% more current 3 ms, and the FEM's straightened
dendrites, 12-sided sections and opening resistance 0.8 ms. The FEM soma
is 0.2 mV ahead at 20 ms and 0.6 mV at 30 ms. Which few-percent
mismatch does that is open, so spike time here is a poor measure of
accuracy; `ms_j7_diag` is the better one.

## hay2011

Hay et al. 2011 layer-5b pyramidal cell (cell1, biophys3; ModelDB
139653), built by Hay's own template through Import3d — axon replaced by
two 30 µm stubs, 196 sections — with all of its BBP-style channels
through codegen. 1.9 nA × 5 ms pulse at the soma. Fetch with
`python comparisons/hay2011/setup.py`.

![hay2011 overlay](../comparisons/hay2011/overlay.png)

| Run | soma peak | apical peak (504 µm) |
|---|---|---|
| NEURON | +39.5 mV @ 5.575 ms | −25.0 mV |
| FEM, first run | +38.0 mV @ 6.050 ms | −12.5 mV |
| FEM, now | +37.9 mV @ 5.675 ms | −20.6 mV |

The first run's errors came mostly from the mesh. Each section is
straightened to a chord whose diameter was set to keep the membrane area,
and a shorter, fatter section has less axial resistance: 35% less for the
median Hay section (18% for j7).

At section midpoints the spike's peak is a median 1.7 mV higher in the FEM
in the 84 basal sections (87% within 5 mV) and 0.8 mV higher in the 109
apical ones (95% within 5 mV). One 2.1 µm section, `apic[27]`, has no
membrane in the mesh.

**V_e.** Peak-to-peak V_e is 0.8–1.0× the line-source estimate at most
probes (0.56× at one, 183 µm); a known current shows this mesh reads
9–20% low, which accounts for much of that. The FEM waveform is 0.1 ms late,
like the spike:

![hay2011 V_e decomposition](../comparisons/hay2011/ve_decomposition.png)

Unlike j7, Hay's soma casts almost no shadow: on a ring 25 µm from its
center the insulating cell changes the negative peak by −13% to +4%,
against −60% to +20% on j7 at 20 µm. A likely reason, not tested, is that
j7's strongest currents are in the axon, which the soma hides from one
side, while Hay's soma is a strong source itself. (Probe distances are from
the origin; Hay's soma center is at (46, 18, −50) µm.)

NEURON's V_e reference for Hay was also wrong until 2026-12-29: the
recorder put the axon stubs, which have no 3D points, at the origin.

With `bio.match_membrane_area="all"` straightened sections now keep their
axial resistance, and every section's membrane is scaled to NEURON's area.
The conductivity itself is right: a passive cable's length constant gives
1.04 S/m at `axial_conductivity_scale` = 1.0 (1.05 from the ion constants)
and 0.55 at 0.53, so the scale is now 100/Ra (0.667 for j7, 1.0 for Hay).
The earlier 0.53 for j7 partly compensated for the lost resistance.
