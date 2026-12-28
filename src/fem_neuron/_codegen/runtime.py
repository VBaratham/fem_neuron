"""Runtime helpers imported by codegen-emitted IonicModel modules.

Per-section dispatch creates one IonicModel instance per (section,
mechanism), scoped to that section's membrane tag. All instances of a
mechanism share the problem-level state Functions (``p._<suffix>_<state>``)
and ion-shared variables (``p._ica``, ``p._cai``, ...), so each instance
must read and write only the membrane DOFs it owns. Otherwise N instances
advance every gate N times per step and overwrite each other's currents.
"""

from __future__ import annotations

import numpy as np


def owned_dofs(model, key: str):
    """Membrane DOFs (local indices into ``p.V``) whose state ``model`` advances.

    Each DOF is owned by exactly one instance per ``key`` (the NMODL
    suffix); a DOF shared by facets of two sections goes to whichever
    instance claims it first. Returns ``None`` (meaning every DOF) when
    the instance covers all membrane tags and nothing was claimed before.
    """
    import dolfinx
    from CGx.utils.misc import flatten_list

    p = model.problem
    n = p.phi_m_prev.x.array.size
    claimed = p.__dict__.setdefault("_fem_neuron_claimed_dofs", {})
    tags = set(flatten_list([model.tags]))
    if key not in claimed and tags >= set(flatten_list([p.gamma_tags])):
        claimed[key] = np.ones(n, dtype=bool)
        return None
    mask = claimed.setdefault(key, np.zeros(n, dtype=bool))
    fdim = p.mesh.topology.dim - 1
    p.mesh.topology.create_connectivity(fdim, 0)
    facets = p.boundaries.indices[np.isin(p.boundaries.values, sorted(tags))]
    dofs = dolfinx.fem.locate_dofs_topological(p.V, fdim, facets)
    dofs = dofs[~mask[dofs]]
    mask[dofs] = True
    return dofs


def ion_read(p, name: str, idx):
    """Ion-shared variable ``name`` (e.g. ``"ica"``) at DOFs ``idx``."""
    val = getattr(p, "_" + name, 0.0)
    if idx is None or np.ndim(val) == 0:
        return val
    return np.asarray(val)[idx]


def ion_write(p, name: str, idx, value) -> None:
    """Store ion-shared variable ``name`` at DOFs ``idx`` (all DOFs if None)."""
    attr = "_" + name
    if idx is None:
        setattr(p, attr, value)
        return
    n = p.phi_m_prev.x.array.size
    cur = getattr(p, attr, None)
    if not (isinstance(cur, np.ndarray) and cur.shape == (n,)):
        fill = float(cur) if cur is not None and np.ndim(cur) == 0 else 0.0
        cur = np.full(n, fill)
        setattr(p, attr, cur)
    cur[idx] = value


def as_scalar(name: str, value) -> float:
    """``value`` as a float; raises if it varies across DOFs.

    Factors like ``tadj`` in a conductance product are carried into the
    UFL form as a Constant, which is only valid if they are uniform.
    """
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"conductance factor {name!r} is empty")
    if arr.size > 1 and not np.allclose(arr, arr[0]):
        raise NotImplementedError(
            f"conductance factor {name!r} varies across membrane DOFs; only "
            f"uniform factors (e.g. tadj) are supported in the FEM current."
        )
    return float(arr[0])
