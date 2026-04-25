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

`dolfinx` is best installed from conda-forge (the pip wheels are fragile, especially on macOS). The project env is `fem_neuron-env`:

```bash
conda activate fem_neuron-env
pip install -e .[dev]
```

Verify:

```bash
python -c "import dolfinx, multiphenicsx, neuron, gmsh; print(dolfinx.__version__)"
pytest
```

Recreate from scratch:

```bash
conda create -n fem_neuron-env -c conda-forge python=3.11 fenics-dolfinx=0.9 \
    mpich gmsh python-gmsh pyvista nanobind scikit-build-core ninja cmake
conda run -n fem_neuron-env pip install --no-build-isolation "multiphenicsx==0.3.9"
conda run -n fem_neuron-env pip install neuron pyyaml
conda run -n fem_neuron-env pip install -e ".[dev]"
```

**Why these versions?** Python 3.12+ triggers a nanobind binding bug in multiphenicsx (both 0.3.9 and 0.4.dev1) that rejects every Python sequence type for `Sequence[int]`. Python 3.11 is the working baseline. dolfinx is pinned to 0.9 because multiphenicsx 0.3.9 (the released version) requires `<0.10`, and 0.4.dev1 (which targets 0.10) has the same Python-3.12 bug plus additional dev-binding issues. Track upstream for a fix; revisit when multiphenicsx ships a 0.4 release that supports both dolfinx 0.10 and Python 3.12+. See `docs/dependencies_eval.md` and task #12 history.

`--no-build-isolation` is required because multiphenicsx's PyPI source needs `fenics-dolfinx` headers at build time, and `fenics-dolfinx` only exists on conda-forge — pip would otherwise try (and fail) to fetch it from PyPI.
