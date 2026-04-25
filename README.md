# fem_neuron

A drop-in replacement for the [NEURON](https://neuron.yale.edu/) simulator that solves a 3D finite element model (EMI: Extracellular/Membrane/Intracellular) on a mesh derived from the cell morphology, instead of the 1D cable equation.

The goal is self-consistent intra- and extracellular potential simulation for realistic morphologies — without the line-source approximation that LFPy and similar tools use.

```python
from fem_neuron import h   # instead of `from neuron import h`
# ... rest of a standard NEURON Python script works unchanged ...
```

**Status:** Early development. See [PROJECT_PLAN.md](./PROJECT_PLAN.md) for milestones, scope, and known gaps.

## Environment

Core dependencies:

- **FEniCSx** (`dolfinx`) — the FEM library
- **Gmsh** — mesh generation
- **NumPy / SciPy**
- **NEURON** (optional, for validation comparisons)

`dolfinx` is best installed from conda-forge (the pip wheels are fragile, especially on macOS). On the primary dev machine we use the existing `fenicsx-env` conda env (dolfinx 0.10, gmsh 4.15, petsc4py, mpi4py, pyvista already installed).

Set up:

```bash
conda activate fenicsx-env
pip install -e .[dev]
# When validating against NEURON:
pip install neuron
```

Verify:

```bash
python -c "import dolfinx, gmsh; print(dolfinx.__version__, gmsh.__version__)"
pytest
```

To recreate the env from scratch:

```bash
conda create -n fenicsx-env -c conda-forge python=3.12 fenics-dolfinx mpich gmsh python-gmsh pyvista
```
