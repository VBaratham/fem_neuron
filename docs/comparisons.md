# NEURON vs fem_neuron — side-by-side comparisons

The plots below run **the same scenario script** through NEURON's `h` and through `fem_neuron.h` and overlay V_m at a single recording site.

Each scenario lives in `comparisons/<name>/scenario.py` as a single file
that builds the model against a supplied `h`. The shared driver
`comparisons/runner.py` imports the scenario, runs it once with
`from neuron import h`, then once with `from fem_neuron import h`, and
saves traces and overlay PNG into the scenario's directory:

```bash
python comparisons/runner.py passive_cylinder
python comparisons/runner.py hh_single
python comparisons/runner.py ms_j7
```

The two `h` objects are independent runtime singletons — they coexist in
one process without interfering, so the same `build(h)` function exercises
both backends with no per-backend branching. Anything FEM-specific
(direct solver, mesh sizing, …) is declared as `META["fem_config"]` in the
scenario and applied only on the fem_neuron leg of the run.

These plots are regenerated as the simulator improves; the gap between the
two traces is the headline regression metric.

## passive_cylinder

1000 µm × 10 µm passive cable (Rm=10 kΩ·cm², Ra=100 Ω·cm), 0.5 nA step at
the midpoint, recorded at `soma(0.5)`. Linear cable equation vs full 3D
KNP-EMI on a tetrahedral mesh.

[`comparisons/passive_cylinder/scenario.py`](../comparisons/passive_cylinder/scenario.py)

![passive_cylinder overlay](../comparisons/passive_cylinder/overlay.png)

## hh_single

50 µm × 50 µm soma with NEURON's classic Hodgkin-Huxley mechanism, 0.4 nA
step. Single action potential.

[`comparisons/hh_single/scenario.py`](../comparisons/hh_single/scenario.py)

![hh_single overlay](../comparisons/hh_single/overlay.png)

## ms_j7

Mainen & Sejnowski 1996 layer-4 spiny stellate (cell `j7`, 81 sections,
1537 pt3d points), `fig1b` protocol.

[`comparisons/ms_j7/scenario.py`](../comparisons/ms_j7/scenario.py)

![ms_j7 overlay](../comparisons/ms_j7/overlay.png)
