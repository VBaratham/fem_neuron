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
solver's `phi_e` interpolated at the probe. Both are in µV.

Differences that hold up as real physics are collected in
[fem_vs_cable.md](fem_vs_cable.md).

These plots get regenerated as the simulator improves; the gap between
the two traces is the headline regression metric. The simple cases were
all rerun on 2026-12-29.

All scenarios at a glance (`python comparisons/summary.py`):

![NEURON vs fem_neuron summary](figs/comparison_summary.png)

Extracellular potentials from the same runs (`ms_j7` is left out, see the note
below; `hh_train` is added):

![Extracellular potentials, NEURON vs fem_neuron](figs/ecp_summary.png)

| Scenario | Geometry | V_m agreement |
|---|---|---|
| `passive_cylinder` | 1000 × 10 µm passive cable | within 0.03 mV throughout |
| `two_section` | fat soma + thin axon, passive | within 0.1 mV at the soma, axon(0.5) and axon end; 0.3 mV just past the joint |
| `hh_single` | single HH compartment | AP +38.6 mV at 8.225 ms in both; within 1.2 mV throughout |
| `hh_cylinder` | 500 × 2 µm HH axon | propagating AP, within 0.23 mV throughout |
| `ms_iseg_cylinder` | M&S na/kv/pas at iseg densities on a cylinder | peak +49.0 / +49.0 mV, AHP −77.0 / −77.0 mV; within 1.1 mV throughout |
| `ms_j7_diag` | M&S 1996 j7, 87 sections, 1 nA soma step | iseg AP +57.3 / +57.2 mV at the same time step, AHP −74.9 / −75.0 mV; soma peak +35.5 / +38.4 mV |
| `ms_j7` | M&S 1996 j7, paper fig1b protocol (0.07 nA) | one AP each; iseg peak +55.1 / +54.8 mV, AHP −74.0 / −73.7 mV, soma +30.4 / +33.8 mV; FEM fires 3.3 ms early (35.98 vs 39.23 ms) after a 30 ms ramp |
| `hay2011` | Hay 2011 L5b PC, 196 sections | one AP each: soma peak +38.0 / +39.5 mV, 0.10 ms late; apical (504 µm) −20.7 / −25.0 mV (−19 to −25 depending on NEURON's time step) |
| `bbp_l5_ttpc1` | Blue Brain L5 thick-tufted PC, 239 sections | one AP each: soma peak +38.0 / +38.4 mV, one time step late (none against NEURON with 9× the segments); axon +30.4 mV, NEURON +35.7 (+30.6 with 9×); apical (291 µm) −56.4 / −56.6 mV |

> **Only `ms_j7`'s FEM V_e is still out of date.** It is too small, from an
> old far-field mesh bug (`tests/test_ecs_far_field.py`), and was read at the
> mesh point nearest each probe instead of at the probe. The other scenarios
> were rerun with both fixed on 2026-12-29. V_m is not affected.

## passive_cylinder

1000 µm × 10 µm passive cable, 0.5 nA step at the midpoint.

![passive_cylinder overlay](../comparisons/passive_cylinder/overlay.png)

V_e is a steady 0.89–0.93× the line-source estimate from 6 to 180 µm.

Earlier versions sat 5 mV too high. They injected the current into a
~10 µm sphere rather than the segment holding the clamp.

## two_section

20 µm soma joined end-to-axis to a 500 × 2 µm axon, passive, 0.1 nA at
the soma; V_m at axon(0.5). Isolates the branched mesher's section
junction from any channel physics.

![two_section overlay](../comparisons/two_section/overlay.png)

Matching needed `axial_conductivity_scale` = 100/Ra (0.667) and
`match_membrane_area = "all"`: the mesh has soma end caps that NEURON
doesn't count as membrane.

## hh_single

Single HH compartment, 0.4 nA step.

![hh_single overlay](../comparisons/hh_single/overlay.png)

V_e peak-to-peak is 0.91–1.00× the line-source estimate, but the shapes
differ near the cell. In one compartment the total membrane current always
equals the clamp current, so the line-source V_e is flat through the AP.
The FEM's drops by 0.4 µV at 28 µm from the axis (3 µm from the membrane)
after the AP and recovers over 20+ ms; at 100 µm it stays flat. With the
total current fixed, a slow, local change like this points to ion
concentrations: Na⁺ enters, K⁺ leaves, and they diffuse at different speeds,
which sets up a small potential.

A rerun confirms it. With every ion given the same diffusion coefficient
outside the cell (ECS conductivity unchanged), the shift disappears: V_e at
that probe stays flat at 0.57 µV after the spike, 0.96× the line-source value,
instead of dropping to 0.14. V_m is unaffected. The cable equation with line
sources has no ion concentrations outside the cell, so it can't show this.

![V_e near the membrane with and without unequal ion diffusion](../comparisons/hh_single/diffusion_test.png)

The shift adds up over a spike train (`hh_train`, five spikes 20 ms apart):
−0.43 µV after the first spike and −1.09 after the fifth, 3 µm from the
membrane. See [fem_vs_cable.md](fem_vs_cable.md).

## hh_cylinder

500 µm × 2 µm axon-like cylinder with HH, 21 segments. Brief 1 ms × 1 nA
pulse at sec(0) triggers an AP that propagates to the middle. As the
AP wavefront passes the recording site, the V_e probe sees the classic
biphasic dipole (Na sink leading, K source trailing).

![hh_cylinder overlay](../comparisons/hh_cylinder/overlay.png)

V_e is 0.92–0.97× the line-source estimate out to 111 µm and 0.87–0.89×
beyond. At 4 µm the FEM's V_e also stays about 0.3 µV negative after the
AP and recovers over ~10 ms, which the line-source estimate has no
counterpart for. It is ion diffusion, as in `hh_single`: it vanishes when all
ions diffuse equally outside the cell.

## ms_iseg_cylinder

100 µm × 2 µm cylinder with the Mainen & Sejnowski `na`, `kv` and `pas`
mechanisms at the paper's initial-segment densities (gNa = 30000,
gKv = 2000 pS/µm²), 37 °C, 1 nA × 1 ms. Exercises the codegen-translated
M&S channels without j7's morphology.

![ms_iseg_cylinder overlay](../comparisons/ms_iseg_cylinder/overlay.png)

With NEURON's default reversals on both sides (`bio.reversal_source =
"nmodl_assigned"`), the AP's peak and AHP match to 0.1 mV. The same scenario with
cgx's Nernst reversals peaks 13 mV higher with an 11 mV deeper AHP — the
reversal choice, not the channels, was the difference.

After the spike the FEM's V_e falls to −3.7 µV at 3 µm from the membrane and is
still −0.8 µV 14 ms later, while the line-source estimate is zero. This is ion
diffusion again, stronger because the channels are so dense
([fem_vs_cable.md](fem_vs_cable.md)).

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
| FEM, traced, `match_axial_profile` | +57.3 mV @ 2.400 ms | +35.3 mV @ 2.550 ms |
| FEM, also `match_membrane_profile` | +57.3 mV @ 2.400 ms | +35.5 mV @ 2.550 ms |

The last row, the current setup, keeps straightened sections' resistance
and membrane where they were traced (see `bbp_l5_ttpc1`).

**The soma peak was 3.7 mV low before `match_axial_profile` (2.9 now), and
that is mostly accounted for:**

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

The median dendrite differs by less than 0.1 mV; 85% are within 2 mV and 98%
within 5. The outlier, `a3_112`, is NEURON's error: it narrows from 1.4 to
0.35 µm halfway along, and the model gives it two segments. With nine times
as many its midpoint peaks near +19 mV, not −15; the FEM says +19.4.

**V_e: what the line-source estimate misses.** Before the spike the FEM's
V_e is within 2% of NEURON's line-source estimate out to 126 µm and 9% to
250 µm. During the spike they differ most near the soma.
`../ve_decomposition.py` puts NEURON's own currents into the FEM's 3D
geometry to separate the causes:

![j7 V_e decomposition](../comparisons/ms_j7_diag/ve_decomposition.png)

| V_e at 20 µm, opposite the axon | negative peak | peak-to-peak |
|---|---|---|
| NEURON currents, line sources | −7.2 µV | 17.3 µV |
| same, spread over the 3D membrane | −6.6 µV | 17.0 µV |
| same, cell interior insulating | −2.9 µV | 13.7 µV |
| FEM | −3.8 µV | 13.9 µV |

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
(`stride_compare.py`; these runs predate the axon and dendrite moves):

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
| FEM, total resistance only | +37.8 mV @ 5.675 ms | −20.7 mV |
| FEM, `match_axial_profile` | +38.1 mV @ 5.675 ms | −20.9 mV |
| FEM, now (also `match_membrane_profile`) | +38.0 mV @ 5.675 ms | −20.7 mV |
| NEURON, 9× segments | +39.3 mV @ 5.600 ms | −24.0 mV |
| NEURON, 5× smaller time step | +39.6 mV @ 5.550 ms | −20.7 mV |

The first run's errors came mostly from the mesh. Each section is
straightened to a chord whose diameter was set to keep the membrane area,
and a shorter, fatter section has less axial resistance: 35% less for the
median Hay section (18% for j7).

At section midpoints the spike's peak is a median 1.7 mV higher in the FEM
in the 84 basal sections (98% within 5 mV, 87% before `match_axial_profile`)
and 0.5 mV higher in the 109 apical ones (94% within 5 mV). The worst are
apical sections 6–10 mV too high (`apic[37]`, `[50]`–`[52]`, `[60]`).

**That apical gap says nothing about FEM against cable theory: NEURON isn't
converged there either.** Before the spike the soma and apical dendrites
agree within about 0.2 mV. Afterwards the
apical dendrites sit at the edge of a calcium event, where small errors grow:

| Peak | NEURON, 25 µs | 12.5 µs | 5 µs | 1 µs, 3× segments | FEM, 25 µs |
|---|---|---|---|---|---|
| `apic[36]` | −25.0 mV | −22.2 | −20.7 | −19.1 | −20.7 |
| `apic[51]` | −26.7 mV | −17.4 | −12.0 | −6.7 | −17.2 |
| `apic[60]` | −31.1 mV | −22.8 | −18.0 | −13.3 | −22.6 |

The FEM falls inside NEURON's own range, but its 25 µs step isn't converged
either. Tried in NEURON and too small to explain the gap: densities averaged
over each section, membrane spread along the taper, and a fixed calcium
reversal potential.

Not explained: the soma stays 1.5–2 mV too positive after the spike, and
`dend[78]` peaks 6 mV too low. Nor is the 0.1 ms delay, which unlike BBP's
didn't change with `match_membrane_profile`.
One 2.1 µm section, `apic[27]`, has no
membrane in the mesh.

**V_e.** Before the spike V_e is 0.89–0.91× the line-source estimate to
88 µm and 0.80–0.88× beyond, close to what this mesh recovers of a known
current (88–80%). Over the spike, peak-to-peak V_e is 0.80–0.89× to 88 µm and
0.74–0.83× beyond. The FEM waveform is 0.1 ms late, like the spike:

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

## bbp_l5_ttpc1

The Blue Brain Project's `L5_TTPC1_cADpyr232_1` (Neocortical Microcircuit
portal, CC BY-NC-SA 4.0), built by its own template without synapses: 239
sections, 12 mechanisms through codegen, 34 °C, 1.9 nA × 5 ms at the soma.
Fetch with `python comparisons/bbp_l5_ttpc1/setup.py`.

![bbp_l5_ttpc1 overlay](../comparisons/bbp_l5_ttpc1/overlay.png)

**Geometry.** `define_shape()` runs the axon stubs up the apical trunk,
where the mesher fuses the two. The scenario attaches them to the soma's
base along the traced axon instead (NEURON's spike peaks move by at most
0.03 mV). `mesh.min_clearance_um` bends five other sections by 0.8–3.4 µm
where they touched or nearly did.

**What the V_m mismatch was.** Two things, neither of them FEM physics:

1. *Straightened sections.* Each section is meshed as a straight taper with
   NEURON's total resistance. This reconstruction pinches to 0.07 µm on
   dendrites of 0.5–1.5 µm, so where the resistance sits matters: NEURON given
   the meshed shapes was as late as the FEM (5.275 ms).
   `bio.match_axial_profile` now varies the intracellular conductivity along
   each section to put the resistance where it was traced.
2. *NEURON's own segments.* The template gives each 30 µm axon stub one
   segment. With nine times as many everywhere, `axon[0]` peaks 5 mV lower,
   where the FEM has it.

| | NEURON | NEURON, 9× segments | FEM, total resistance only | FEM |
|---|---|---|---|---|
| soma peak | +38.4 mV @ 5.100 ms | +38.7 mV @ 5.125 ms | +37.3 mV @ 5.275 ms | +38.0 mV @ 5.125 ms |
| `axon[0]` peak | +35.7 mV | +30.6 mV | +29.5 mV | +30.4 mV |
| `dend[71]` peak (worst) | −53.4 mV | −53.6 mV | −25.4 mV | −42.5 mV |
| dendrites within 2 / 5 mV of NEURON | | | 59% / 88% | 85% / 99% |
| apical within 2 / 5 mV of NEURON | | | 85% / 99% | 99% / 100% |

The resistance is averaged over each mesh element. An earlier version sampled
it at element midpoints, which let some current leak past short pinches;
averaging took `dend[105]`–`[107]` from 6 mV too high to about 2.

**Membrane placement.** A straightened section also had its membrane spread
along the taper instead of where it was traced. NEURON with its membrane
moved the same way was as late as the FEM, and matched it at `apic[4]`.
`bio.match_membrane_profile` puts it back:

| | NEURON, 9× segments | FEM, membrane along the taper | FEM, now |
|---|---|---|---|
| soma peak | +38.7 mV @ 5.125 ms | +37.9 mV @ 5.175 ms | +38.0 mV @ 5.125 ms |
| `apic[4]` peak | +10.1 mV | +15.5 mV | +9.9 mV |
| `dend[72]` peak | −33.6 mV | −26.1 mV | −30.6 mV |
| `dend[71]` peak | −53.6 mV | −38.2 mV | −42.5 mV |
| mean basal / apical error | | 1.36 / 0.49 mV | 1.09 / 0.25 mV |

What's left: `dend[71]` is 11 mV too high, and a few basal sections that spike
peak about 4 mV low.

**V_e** peak-to-peak is 0.96–1.03× the line-source estimate to 68 µm and
0.78–0.99× beyond, where a known current shows the mesh itself reads
12–23% low. Along these probes the insulating cell body barely matters
(−48.9 µV with it, −48.5 without, at 20 µm); a ring around the soma, as
done for j7, hasn't been checked.

![bbp_l5_ttpc1 V_e decomposition](../comparisons/bbp_l5_ttpc1/ve_decomposition.png)
