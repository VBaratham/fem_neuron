# NEURON vs fem_neuron — side-by-side comparisons

Each plot below runs the same `run(h)` function once with `from neuron
import h` and once with `from fem_neuron import h`, and overlays both
**V_m** at the recording site (top panel) and **V_e** at two ECS probes
(bottom panel). Each scenario lives in `comparisons/<name>/scenario.py`;
the shared driver is `comparisons/runner.py`:

```bash
python comparisons/runner.py passive_cylinder
python comparisons/runner.py hh_single
python comparisons/runner.py ms_j7
```

V_e on the NEURON side is the Holt-Koch line-source approximation
applied to per-segment `i_membrane_`; on the fem_neuron side it's the
solver's `phi_e` snapped to the nearest ECS DOF. Both end up in µV.

These plots get regenerated as the simulator improves; the gap between
the two traces is the headline regression metric.

> **Note (2026-04-29):** the FEM V_e trace currently reads near-zero on
> single-section scenarios. The branched path's default Neumann IClamp
> distributes current uniformly over the entire `gamma_tag` (the whole
> soma membrane for one section) which leaves no localised phi_e
> gradient. Switching `fem_config.solver.iclamp_method` to
> `bulk_source` recovers ~13% of the LSA amplitude on this geometry —
> still well below the cylinder_compare reference (~60-70%) — but
> introduces a ~7 mV V_m offset because bulk-source physics differs
> from a point-source IClamp on a finite cable. The proper fix is a
> localised Neumann patch (apply current density only on facets near
> `inj_position` rather than the whole membrane tag); tracked.

## passive_cylinder

1000 µm × 10 µm passive cable, 0.5 nA step at the midpoint.

[`comparisons/passive_cylinder/scenario.py`](../comparisons/passive_cylinder/scenario.py)

![passive_cylinder overlay](../comparisons/passive_cylinder/overlay.png)

## hh_single

Single soma compartment, classic Hodgkin-Huxley mechanism, 0.4 nA step.

[`comparisons/hh_single/scenario.py`](../comparisons/hh_single/scenario.py)

![hh_single overlay](../comparisons/hh_single/overlay.png)

## ms_j7

Mainen & Sejnowski 1996 layer-4 spiny stellate (cell `j7`, 81 sections,
1537 pt3d points), `fig1b` protocol. Cell files aren't redistributed in
this repo — run `python comparisons/ms_j7/setup.py` once to fetch ModelDB
2488 and compile its NMODL mechanisms.

[`comparisons/ms_j7/scenario.py`](../comparisons/ms_j7/scenario.py)

![ms_j7 overlay](../comparisons/ms_j7/overlay.png)
