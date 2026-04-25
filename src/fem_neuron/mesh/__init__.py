"""Mesh generation for fem_neuron.

For M1 we have only `cylinder_to_xdmf` — a structured tet box with a
cylindrical sub-region tagged as ICS. The cylinder boundary is
stair-stepped (the "membrane" is whichever facets sit between an
ICS and an ECS cell); good enough for cable-equation validation.
SWC ingest comes in M2; AMS-backed smooth-boundary branched
morphologies in M4.
"""

from fem_neuron.mesh.cylinder import cylinder_to_xdmf

__all__ = ["cylinder_to_xdmf"]
