# NEURON vs fem_neuron — side-by-side comparisons

Each plot below runs the same `run(h)` function once with `from neuron
import h` and once with `from fem_neuron import h`, and overlays the V_m
trace. Each scenario lives in `comparisons/<name>/scenario.py`; the
shared driver is `comparisons/runner.py`:

```bash
python comparisons/runner.py passive_cylinder
python comparisons/runner.py hh_single
python comparisons/runner.py ms_j7
```

These plots get regenerated as the simulator improves; the gap between
the two traces is the headline regression metric.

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
