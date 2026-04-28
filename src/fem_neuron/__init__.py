"""fem_neuron — drop-in NEURON replacement using a 3D FEM (EMI) model.

Usage:
    from fem_neuron import h
    soma = h.Section(name="soma")
    ...

The `h` object is a façade over the FEM simulator that mimics NEURON's
HocObject-style namespace. See PROJECT_PLAN.md for the implemented surface.
"""

__version__ = "0.0.1"

from fem_neuron.config import config
from fem_neuron._h import h

__all__ = ["h", "config"]
