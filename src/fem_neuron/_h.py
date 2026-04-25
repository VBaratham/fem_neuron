"""The `h` façade — entry point that mimics `neuron.h`.

This is intentionally minimal at v0. As we implement more of the API,
new attributes are attached here. Anything we don't yet support raises
`NotImplementedError` with a pointer to PROJECT_PLAN.md so users get
a clear signal rather than a confusing AttributeError.
"""

from __future__ import annotations


class _HFacade:
    """NEURON `h` look-alike. See PROJECT_PLAN.md for implemented surface."""

    def __getattr__(self, name: str):
        raise NotImplementedError(
            f"fem_neuron.h.{name} is not yet implemented. "
            f"See PROJECT_PLAN.md for the planned API surface and milestones."
        )


h = _HFacade()
