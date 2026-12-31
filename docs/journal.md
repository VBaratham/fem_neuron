# Journal

What we tried, what happened, and what it changed: failures and wrong turns
included. Newest first. One entry per question, a few lines each; numbers that
later turned out wrong stay, with a note.

- Current state per cell: [comparisons.md](comparisons.md)
- Real FEM vs cable-equation differences: [fem_vs_cable.md](fem_vs_cable.md)
- Before 2026-12-28: `docs/results.md`, a long-form log kept out of the public repo
- Control scripts mentioned here: `experiments/controls/`

Entries up to 2026-12-31 01:43 were filled in afterwards from commit messages
and saved results.

## 2026-12-31

**Hay with membrane where it was traced.** Almost no change: soma +38.0 mV,
still 0.10 ms late; `dend[78]` 8 → 6 mV low. So Hay's delay isn't BBP's.
Against NEURON at 12.5 µs, all apical sections are within 5 mV.

**A summary figure for V_e** (`docs/figs/ecp_summary.png`) showed something
missed before: on `ms_iseg_cylinder` the FEM's V_e falls to −3.7 µV after the
spike, 3 µm from the membrane, where line sources say zero. Diffusion again?
Yes, on both: with equal diffusion −3.7 becomes −0.01 µV, and `hh_cylinder`'s
−0.28 becomes 0.00. (`comparisons/hh_single/diffusion_test.py --run SCENARIO`)
- *Wrong at first:* the first `ms_iseg_cylinder` control matched the normal run
  to every digit. `axial_conductivity_scale` was resetting the diffusion
  coefficients, so the test had changed nothing. `hh_single` and `hh_cylinder`
  don't use that scale and were fine.

**BBP and j7 with membrane where it was traced.** The test in NEURON predicted
it: BBP's soma now peaks at 5.125 ms, the same as NEURON with 9× segments, and
`apic[4]` went from +15.5 to +9.9 mV (NEURON +10.1). Sections within 5 mV: 99%
basal, 100% apical. `dend[71]` −38.2 → −42.5 (NEURON −53.4), more than the 2 mV
predicted. j7 hardly changed (soma +35.3 → +35.5 mV).
- *Still open on BBP:* `dend[71]`, and spiking basal sections 4 mV low.

**Why do Hay's apical dendrites peak 6–10 mV too high?** NEURON isn't
converged there. The gap opens after the spike, at the edge of a calcium event;
`apic[51]` peaks at −26.7 mV in NEURON at 25 µs and −6.7 at 1 µs with 3×
segments, FEM −17.0. Can't be judged until both sides use finer steps.
(`hay_neuron_converged.py`)
- *Too small to explain it:* channel densities averaged per section (my main
  suspect until then), membrane spread along the taper, fixed calcium
  reversal. (`hay_densities_and_membrane.py`, `hay_fixed_eca.py`)
- *Still open:* the soma 1.5–2 mV too positive after the spike; `dend[78]`
  8 mV low.

**Hay with per-element resistance.** Almost no change (soma +38.2 → +38.1 mV).

**Does the diffusion shift in V_e build up?** Yes: −0.43 µV after one spike,
−1.09 after five at 50 Hz, 3 µm from the membrane, not yet level.
(`comparisons/hh_train`)

## 2026-12-30

**Membrane in the wrong place.** Straightened sections had the right total
membrane, spread along their taper. NEURON with its membrane moved the same way
gets the FEM's BBP spike time (5.175 ms) and `apic[4]` (+15.7 vs +15.5 mV).
Added `bio.match_membrane_profile`; largest error 1.1 → 0.2 mV on a test
dendrite. Real-cell reruns pending. (`bbp_membrane_as_meshed.py`)
- *Not explained by it:* BBP's `dend[71]`, 15 mV too high, moves by only 2 mV.

**BBP and j7 with per-element resistance.** BBP `dend[105]`–`[107]` went from
about 6 to 2 mV too high; `dend[71]` −37.7 → −38.2 (NEURON −53.4). j7 unchanged.

**Current leaking past short pinches.** Beyond a 4 µm pinch to 0.07 µm, V_m was
10–15% too high.
- *Wrong turn:* wider steps in the resistance profile. 6 µm looked right only
  because of how it lined up with the mesh; 4 µm was 35% off. Pushed with its
  own test failing (c605b8d), so main was broken for about 15 minutes.
- *Fix:* average the resistance over the stretch each element covers (114c597).
  Within 5% at three pinch positions, and two mesh sizes tried by hand.

**What is the slow V_e shift after a spike?** An ion-diffusion potential. It
vanishes when every ion diffuses equally outside the cell.
(`comparisons/hh_single/diffusion_test.py`)
- *Correction:* first reported as 8 µm from the membrane; it is 3 µm.

**Two big "FEM errors" were NEURON's segments.** With 9× as many, BBP's
`axon[0]` goes from +35.7 to +30.6 mV (FEM +30) and j7's `a3_112` from −15 to
about +19 (FEM +19). (`bbp_neuron_converged.py`)

**BBP, j7 and Hay with resistance where it was traced.** BBP's delay fell from
0.18 to 0.08 ms and its mean basal error from 3.0 to 1.5 mV. j7's soma peak rose
from +34.5 to +35.3 mV (NEURON +38.4). Hay's basal sections within 5 mV: 87%
to 98%.

## 2026-12-29

**Why is BBP's spike late?** Its sections are straightened. NEURON given the
meshed shapes spikes at 5.275 ms, like the FEM. Led to
`bio.match_axial_profile`. (`section_shapes.py`, `bbp_meshed_shapes.py`)

**First BBP cell** (L5_TTPC1_cADpyr232_1): one spike, 0.18 ms late.
- *Wrong at first:* I took it to have no sections touching by accident. There
  were five, including the axon stubs run up the apical trunk by
  `define_shape()`. Moved the axon and added `mesh.min_clearance_um`.

**Sections silently sharing parameters.** With one mechanism everywhere, every
section got the first one's `pas`, `hh` and `cm` values. Fixed; no published
figure was affected.

**V_e read in the wrong place.** Probes snapped to the nearest mesh point, up to
tens of µm away. Now interpolated. Hay's odd 0.56× at 183 µm became 0.80×.

**Does the cell body matter for V_e?** Yes on j7 (up to 60% off the negative
peak behind the soma), hardly on Hay.
(`comparisons/ve_decomposition.py`)

**V_e far too small.** The extracellular mesh was nearly empty past a set
distance: j7 recovered 40–77% of a known current's V_e, Hay 24–46%. Fixed.
Hay's NEURON reference was wrong too: axon stubs sat at the origin.
(`known_current.py`)

**j7's soma peak, 3.7 mV low.** About 1.8 mV is the FEM's 25 µs time step
(2.8 mV gap at 12.5 µs). *Not the cause:* fused dendrites.

**j7, paper protocol (0.07 nA).** Matching spike, 3.3 ms early after a 30 ms
ramp. *Too small to explain it:* straightening and joint resistance (0.8 ms).
Open.

## 2026-12-28

**j7's axon was fused to a dendrite** 43 µm out, so the initial segment also
drove a dendrite tree. Turning the axon 70° fixed the late spike and shallow
undershoot. The mesher now warns about such contacts. Dendrites also moved back
to their traced positions; the soma peak didn't change.
- *Wrong turn:* the last contact was first blamed on two crossing `a3`
  branches; it was beside the soma.

**IClamp current leaked** into neighbouring sections and started one step early.
Fixed; a passive test cell then matched NEURON to 0.3 mV of 150.

**Straightened sections lost axial resistance** (median 35% on Hay, 18% on j7),
which made spikes late and apical responses too big.
- *Wrong turn:* first explained as conductivity and calibrated to 0.80. The
  solver's conductivity was right; the scale is now simply 100/Ra.
- The scale also wrongly applied outside the cell, inflating V_e 1.9× on j7.

**Membrane tagged to the wrong section.** The soma kept 413 of 1543 µm² on j7.
Fixed. Its end caps also counted as membrane: `bio.match_membrane_area`.

**j7 fires.** Three bugs in per-section channels had stopped it since April; see
the end of `docs/results.md`.
