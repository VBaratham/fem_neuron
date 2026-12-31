# Real differences between FEM and the cable equation

A running list of what the 3D model shows that the standard approach can't:
the cable equation for V_m, plus line sources for V_e. Most FEM–NEURON
mismatches in this project have turned out to be bugs, mesh errors or
numerics on one side or the other, so an entry has to earn its place.
Per-cell results are in [comparisons.md](comparisons.md).

**To count as confirmed**, a difference needs a control that switches the
proposed cause off (or on) and makes the difference go away (or appear).

| # | Effect | Changes | Size | Status |
|---|---|---|---|---|
| 1 | [The cell body blocks extracellular current](#1-the-cell-body-blocks-extracellular-current) | V_e | up to 60% of the negative peak on j7, ≤ 13% on Hay | confirmed |
| 2 | [Ion diffusion shifts V_e after a spike](#2-ion-diffusion-shifts-v_e-after-a-spike) | V_e | −0.3 to −3.7 µV at 3 µm from the membrane after one spike; builds up over a train | confirmed |
| 3 | [Current comes from a surface, not a line](#3-current-comes-from-a-surface-not-a-line) | V_e | ≤ 9% at 20–40 µm on j7, mostly less | confirmed, small |
| 4 | [Resistance where a process opens into the soma](#4-resistance-where-a-process-opens-into-the-soma) | V_m | under 0.3 mV of j7's soma peak | estimated |

So far every confirmed effect is in V_e. For V_m, on the cells tried here,
the cable equation holds up well.

## Confirmed

### 1. The cell body blocks extracellular current

Line sources put each segment's current in an empty, uniform medium. In
reality the membrane insulates, so extracellular current has to flow around
the cell. V_e from a source on one side of the soma is weakened on the far
side and raised on the near side.

Change in the spike's negative peak on a ring around j7's soma when the cell
interior is made insulating, with NEURON's membrane currents in both cases:

| Direction from the axon | 0–40° | 100° | 130° | 160–170° |
|---|---|---|---|---|
| 20 µm | 1.0–1.1× | 0.74× | 0.57× | 0.4× |
| 40 µm | 1.1–1.2× | 0.87× | 0.67× | 0.4–0.5× |

- **Control:** same currents and mesh, interior conducting or insulating
  (`comparisons/ve_decomposition.py`). It holds on a mesh with 8× the
  elements. The full FEM shows it too: −3.8 µV at 20 µm opposite the axon,
  against −7.2 for line sources and −2.9 for the control.
- **Depends on the cell:** on Hay the change is only −13% to +4% on a 25 µm
  ring. BBP shows almost none along its one line of probes; a ring hasn't
  been checked. A likely reason, not tested: j7's strongest currents are in
  the axon, which the soma can hide, while Hay's soma is a strong source
  itself.
- **Caveat:** j7's axon wasn't traced, so its direction is our choice. The
  effect is real, but which side is shadowed is arbitrary on this cell.

![j7 V_e decomposition](../comparisons/ms_j7_diag/ve_decomposition.png)

### 2. Ion diffusion shifts V_e after a spike

In a spike Na⁺ enters and K⁺ leaves. The two diffuse at different speeds
outside the cell, which sets up a small voltage near the membrane that
outlasts the spike. Line sources only see membrane current. In a single
compartment that always equals the clamp current, so they predict a flat V_e.

`hh_single`, one spike, difference between the FEM with its normal and with
equal extracellular diffusion coefficients:

| Distance from the membrane | Largest shift | Left 22 ms after the spike |
|---|---|---|
| 3 µm | −0.43 µV | −0.28 µV |
| 6 µm | −0.20 µV | −0.20 µV |
| 10 µm | −0.12 µV | −0.12 µV, still growing |
| 15 µm | −0.05 µV | −0.05 µV, still growing |
| ≥ 25 µm | under 0.01 µV | |

For scale, V_e at 3 µm is 0.57 µV before the spike. The shift arrives later
farther out, as something carried by diffusion should. V_m doesn't change.

**It builds up.** Over five spikes 20 ms apart (`comparisons/hh_train`) each
spike adds to what the last left behind. No net current crosses the membrane
between pulses, so the line-source V_e there is exactly zero:

| Largest shift after spike | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 3 µm | −0.43 µV | −0.68 | −0.85 | −0.99 | −1.09 |
| 6 µm | −0.20 µV | −0.37 | −0.50 | −0.61 | −0.71 |
| 15 µm | −0.04 µV | −0.11 | −0.19 | −0.26 | −0.32 |
| 25 µm | 0.00 µV | −0.01 | −0.04 | −0.07 | −0.10 |

Each step is smaller than the last near the membrane, but it hasn't leveled
off by the fifth spike. V_m still matches NEURON (spike peaks to 0.1 mV).

![V_e left behind by each spike adds up](../comparisons/hh_train/buildup.png)

- **Control:** giving every ion the same extracellular diffusion coefficient,
  with conductivity unchanged, removes it
  (`comparisons/hh_single/diffusion_test.py`).
- **Largest where channels are dense.** `ms_iseg_cylinder` has the sodium and
  potassium channel densities of an axon's initial segment. After one spike:

  | 3 µm from the membrane | FEM | equal diffusion | line sources |
  |---|---|---|---|
  | `ms_iseg_cylinder` | −3.7 µV | −0.01 µV | 0 |
  | `hh_cylinder` | −0.28 µV | 0.00 µV | 0 |

  On `ms_iseg_cylinder` that is deeper than the spike's own trough (−2.7 µV)
  and still −0.8 µV 14 ms later. By 19 µm from the membrane it is at most
  0.02 µV.
- **Caveat:** our extracellular space is open salt water. Real tissue has
  far less extracellular volume and slower diffusion, so the size there will
  differ, and could be larger.

![V_e near the membrane with and without unequal ion diffusion](../comparisons/hh_single/diffusion_test.png)

### 3. Current comes from a surface, not a line

Spreading NEURON's currents over the 3D membrane instead of the section axes
changes j7's negative peak at 20 µm from −7.2 to −6.6 µV and the peak-to-peak
from 17.3 to 17.0 µV. This is much smaller than the cell body's effect.

## Estimated

### 4. Resistance where a process opens into the soma

Current spreading from a thin process into a wide soma meets an extra
resistance of about ρ/4a (a = the process's radius) that cable theory leaves
out. Adding it to NEURON, together with the mesh's 12-sided cross-sections,
lowers j7's soma peak by about 0.3 mV. The two haven't been separated, and
the cross-sections are a mesh artifact, so the physical part is smaller.

## Where the cable equation holds

- **V_m on simple shapes:** within 0.03 mV (passive cable), 0.23 mV
  (propagating spike) and 1.2 mV (single compartment).
- **An isopotential soma:** j7's two ends stay within 0.22 mV of each other
  with ~25 nA crossing it at the spike's peak.
- **Line sources near a plain cable:** V_e is a steady 0.89–0.93× from 6 to
  180 µm on the passive cable. That offset isn't listed as an effect,
  because our meshes also read known currents low on the cells tested.

## Open: not yet known which side is right

- Hay: some apical sections peak 6–10 mV higher in the FEM, but they sit at
  the edge of a calcium event and NEURON's own peaks move by 6–20 mV with a
  finer time step. Neither side is converged, so it can't be judged yet. The
  soma also stays 1.5–2 mV too positive after the spike.
- BBP: `dend[71]` peaks 11 mV too high. The rest of that branch and the late
  spike were resistance and membrane put in the wrong places, now fixed.
- j7: 0.7 mV of the soma peak, and a spike 3.3 ms early after a 30 ms ramp.

## Looked real, but weren't

| What we saw | What it was |
|---|---|
| Passive cable V_m ~4 mV off, blamed on Cl⁻ building up in the cell | coarse mesh, small box, and the clamp's current injected in the wrong place; now within 0.03 mV |
| V_e 70× the line-source value near a cable, blamed on line sources failing | bugs in the setup and a unit error in NEURON's currents; now 0.89–0.93× |
| V_e falling away from line sources near an HH axon | grounded walls too close |
| Far-field V_e at 24–77% of its true value on j7 and Hay | extracellular mesh far too coarse beyond a set distance |
| Real cells failing to fire, blamed on dendritic load and the time-stepping scheme | channel gates advanced once per section per step |
| j7's spike 0.3 ms late with a shallow undershoot | axon fused to a dendrite in the mesh |
| BBP's late spike and many dendrite errors | straightened sections; NEURON on the same shapes does it too |
| BBP's axon peak 6 mV off, j7's `a3_112` 34 mV off | NEURON's own segments too coarse; it agrees with the FEM at 9× |
| M&S spike 13 mV too tall | different reversal potentials, a setting rather than physics |

**Checks before adding an entry:**

1. Rerun NEURON with 9× the segments and a 5× smaller time step. If its own
   answer moves as much as the gap, the gap means nothing yet.
2. Give NEURON the shapes the mesh actually has.
3. For V_e, see how well the mesh recovers a known current.
4. Run the control that removes the proposed cause.

## Worth trying next

- The spike train with a narrow extracellular space, closer to tissue.
- A longer train: where does the diffusion shift level off?
- Probes a few µm from a real cell's initial segment, with the
  equal-diffusion control. Our real-cell probes start 20 µm from the origin.
- A ring of probes around BBP's soma.
