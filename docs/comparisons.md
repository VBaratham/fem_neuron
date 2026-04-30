# NEURON vs fem_neuron — side-by-side comparisons

Each plot below runs the same `run(h)` function once with `from neuron
import h` and once with `from fem_neuron import h`, and overlays both
**V_m** at the recording site (top panel) and **V_e** at two ECS probes
(bottom panel). Each scenario lives in `comparisons/<name>/scenario.py`;
the shared driver is `comparisons/runner.py`:

```bash
python comparisons/runner.py passive_cylinder
python comparisons/runner.py hh_single
python comparisons/runner.py hh_cable
python comparisons/runner.py ms_j7
```

V_e on the NEURON side is the Holt-Koch line-source approximation
applied to per-segment `i_membrane_`; on the fem_neuron side it's the
solver's `phi_e` snapped to the nearest ECS DOF. Both end up in µV.

These plots get regenerated as the simulator improves; the gap between
the two traces is the headline regression metric.

> **IClamp note:** the FEM IClamp delivers current as a localised
> `f_phi_i` volumetric source in a small ICS region around the IClamp's
> 3D position. NEURON's IClamp by contrast attaches to a *segment* of
> length `L/nseg` and the cable equation distributes the same current
> across that segment. So expect a small V_m offset (a few mV on thin
> cables) — the FEM 3D physics with a point-like injection is more
> concentrated than NEURON's segment-discretised cable.

## passive_cylinder

1000 µm × 10 µm passive cable, 0.5 nA step at the midpoint.

[`comparisons/passive_cylinder/scenario.py`](../comparisons/passive_cylinder/scenario.py)

![passive_cylinder overlay](../comparisons/passive_cylinder/overlay.png)

> **Why fem_neuron's V_m steady-state is ~5 mV above NEURON's:** the
> two backends represent the IClamp differently. NEURON binds it to
> the segment containing `x=0.5` (with `nseg=21`, that's a 47.6 µm
> slab of cable getting the current spread uniformly). fem_neuron's
> bulk_source delivers the same total current into a much smaller
> 3D region (~10 µm sphere around the inj point). Same total
> current, more spatially concentrated → higher V_m at the inj
> point. Both backends are internally consistent, just different
> spatial discretizations of "current at a node."

## hh_single

Single soma compartment, classic Hodgkin-Huxley mechanism, 0.4 nA step.

[`comparisons/hh_single/scenario.py`](../comparisons/hh_single/scenario.py)

![hh_single overlay](../comparisons/hh_single/overlay.png)

> **Why hh_single's V_e LSA looks flat through the AP:** with a single
> compartment, KCL forces total transmembrane current to equal the
> IClamp at all times (no axial currents to absorb the difference).
> i_membrane_ ≡ I_clamp throughout, so the LSA on it is flat post-stim
> by construction. The AP shows up in V_m and in the FEM solve (via
> 3D non-isopotential geometry effects) but cannot show up in LSA on
> a single point segment. See ``hh_cable`` for a multi-compartment
> scenario that does produce a propagating dipole.

## hh_cable

500 µm × 2 µm axon-like cable with HH, 21 segments. Brief 1 ms × 1 nA
pulse at sec(0) triggers an AP that propagates to the middle. As the
AP wavefront passes the recording site, the V_e probe sees the classic
biphasic dipole (Na sink leading, K source trailing).

[`comparisons/hh_cable/scenario.py`](../comparisons/hh_cable/scenario.py)

![hh_cable overlay](../comparisons/hh_cable/overlay.png)

## ms_j7

Mainen & Sejnowski 1996 layer-4 spiny stellate (cell `j7`, 81 sections,
1537 pt3d points), `fig1b` protocol. Cell files aren't redistributed in
this repo — run `python comparisons/ms_j7/setup.py` once to fetch ModelDB
2488 and compile its NMODL mechanisms.

[`comparisons/ms_j7/scenario.py`](../comparisons/ms_j7/scenario.py)

![ms_j7 overlay](../comparisons/ms_j7/overlay.png)
