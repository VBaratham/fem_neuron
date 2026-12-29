"""Bend apart sections that pass too close to each other.

Straightening sections to chords (or tracing error) can make two processes
that only pass near each other overlap; the boolean fuse then joins them,
which short-circuits the cell. ``separate_paths`` finds such places and
gives the thinner path a small kink there.
"""
from __future__ import annotations

import numpy as np

from fem_neuron.mesh.branched import SectionPath

_STEP_UM = 0.5


def _sample(path: SectionPath):
    """Points every ``_STEP_UM`` along the path: (xyz, radius, arc length)."""
    p, d = np.asarray(path.points_um, float), np.asarray(path.diameters_um, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.union1d(np.linspace(0.0, s[-1], max(2, int(np.ceil(s[-1] / _STEP_UM)) + 1)), s)
    return np.stack([np.interp(u, s, p[:, k]) for k in range(3)], 1), np.interp(u, s, d) / 2, u


def _contacts(paths, clearance: float, root: int):
    """Closest approach of every pair of paths nearer than half of
    ``clearance`` (surface to surface), unless they share a joint or are
    just as close along the cell itself."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    xyz, rad, arc = zip(*(_sample(p) for p in paths))
    owner = np.repeat(np.arange(len(paths)), [len(a) for a in arc])
    first = np.r_[0, np.cumsum([len(a) for a in arc])]
    X, R, U = np.concatenate(xyz), np.concatenate(rad), np.concatenate(arc)
    tree = cKDTree(X)

    # The cell as a graph: along each path, plus joints where a path's end
    # lies on another path.
    same = np.flatnonzero(owner[1:] == owner[:-1])
    ei, ej, w = [same], [same + 1], [np.linalg.norm(X[same + 1] - X[same], axis=1)]
    joined = set()
    ends = np.r_[first[:-1], first[1:] - 1]
    for e, near in zip(ends, tree.query_ball_point(X[ends], _STEP_UM)):
        near = np.array([k for k in near if owner[k] != owner[e]], dtype=int)
        ei.append(np.full(len(near), e)); ej.append(near)
        joined.update((min(owner[e], o), max(owner[e], o)) for o in owner[near])
        w.append(np.linalg.norm(X[near] - X[e], axis=1) + 1e-9)
    graph = coo_matrix((np.concatenate(w), (np.concatenate(ei), np.concatenate(ej))),
                       shape=(len(X), len(X))).tocsr()

    # Paths overlap legitimately inside the soma.
    soma_xyz, soma_r = xyz[root], rad[root]
    d_soma, k = cKDTree(soma_xyz).query(X)
    free = np.flatnonzero((d_soma > soma_r[k] + R + clearance) & (owner != root))
    pairs = np.empty((0, 2), int)
    if len(free):
        sub = cKDTree(X[free])
        pairs = free[sub.query_pairs(2 * R[free].max() + clearance, output_type="ndarray")]
    a, b = pairs[:, 0], pairs[:, 1]
    gap = np.linalg.norm(X[a] - X[b], axis=1) - R[a] - R[b]
    # Only act on overlaps and near misses, then open them to `clearance`.
    ok = (owner[a] != owner[b]) & (gap < 0.5 * clearance)
    found = []
    order = np.flatnonzero(ok)[np.argsort(gap[ok])]
    reach: dict[int, np.ndarray] = {}
    done = set()
    for i in order:
        p, q = int(a[i]), int(b[i])
        pair = (min(owner[p], owner[q]), max(owner[p], owner[q]))
        # Paths leaving a shared joint only diverge.
        if pair in done or pair in joined:
            continue
        if p not in reach:
            reach[p] = dijkstra(graph, directed=False, indices=p, limit=200.0)
        # Close along the cell too: the two are leaving a shared joint.
        if reach[p][q] < 3 * (R[p] + R[q]) + 4 * clearance:
            continue
        done.add(pair)
        found.append((gap[i], owner[p], X[p], R[p], U[p], owner[q], X[q], R[q], U[q]))
    return found


def _bend(path: SectionPath, u: float, shift: np.ndarray) -> SectionPath:
    """Move the path sideways by ``shift`` at arc length ``u``."""
    p, d = np.asarray(path.points_um, float), np.asarray(path.diameters_um, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.array([np.interp(u, s, p[:, k]) for k in range(3)]) + shift
    near = np.flatnonzero(np.abs(s[1:-1] - u) < 2.0) + 1
    if len(near):   # reuse a kink that's already there
        p = p.copy()
        p[near[0]] += shift
    else:
        i = int(np.searchsorted(s, u))
        p, d = np.insert(p, i, at, axis=0), np.insert(d, i, np.interp(u, s, d))
    return SectionPath(points_um=p, diameters_um=d)


def separate_paths(paths, clearance_um: float, root: int = 0, max_rounds: int = 20):
    """Return (paths, moves): paths bent to pass ``clearance_um`` apart
    wherever two came within half of that, and one (moved index, other index, µm) per pair.

    Section ends stay put, so joints are unaffected.
    """
    paths = list(paths)
    moves: dict[tuple[int, int], float] = {}
    for _ in range(max_rounds):
        found = _contacts(paths, clearance_um, root)
        if not found:
            break
        progress = False
        for gap, i, xi, ri, ui, j, xj, rj, uj in found:
            def room(k, u):   # distance from the path's nearer end
                p = np.asarray(paths[k].points_um, float)
                return min(u, np.linalg.norm(np.diff(p, axis=0), axis=1).sum() - u)
            swap = room(i, ui) < 2.0 or (rj < ri and room(j, uj) >= 2.0)
            if swap:
                i, xi, ri, ui, j, xj, rj, uj = j, xj, rj, uj, i, xi, ri, ui
            if room(i, ui) < 2.0:
                continue   # both at their ends: nothing to bend
            away = xi - xj
            if np.linalg.norm(away) < 1e-3:
                p = np.asarray(paths[i].points_um, float)
                q = np.asarray(paths[j].points_um, float)
                away = np.cross(p[-1] - p[0], q[-1] - q[0])
            size = clearance_um - gap + 0.1
            paths[i] = _bend(paths[i], ui, away / np.linalg.norm(away) * size)
            moves[(int(i), int(j))] = moves.get((int(i), int(j)), 0.0) + float(size)
            progress = True
        if not progress:
            break
    return paths, [(i, j, d) for (i, j), d in moves.items()]
