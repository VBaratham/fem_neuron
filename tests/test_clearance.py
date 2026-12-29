"""mesh.min_clearance_um: processes that only pass close are bent apart."""
from __future__ import annotations

import numpy as np

from fem_neuron.mesh.branched import SectionPath
from fem_neuron.mesh.clearance import separate_paths


def _path(*pts, d=1.0):
    return SectionPath(points_um=np.array(pts, float), diameters_um=np.full(len(pts), d))


def _gap(a, b):
    def sample(p):
        q = np.asarray(p.points_um)
        return np.concatenate([np.linspace(u, v, 400) for u, v in zip(q[:-1], q[1:])])
    x, y = sample(a), sample(b)
    return np.linalg.norm(x[:, None] - y[None], axis=2).min() - 1.0


SOMA = _path((-10, 0, 0), (10, 0, 0), d=10.0)


def test_crossing_branches_are_separated_and_ends_stay_put():
    # Two branches from opposite soma ends whose tips cross at (0, 40, 0).
    left = [_path((-10, 0, 0), (-30, 40, 0)), _path((-30, 40, 0), (30, 40, 0))]
    right = [_path((10, 0, 0), (0, 20, 20)), _path((0, 20, 20), (0, 60, -20))]
    paths = [SOMA, *left, *right]
    out, moves = separate_paths(paths, 1.0)
    assert _gap(paths[2], paths[4]) < 0
    assert _gap(out[2], out[4]) > 0.9
    assert [set(m[:2]) for m in moves] == [{2, 4}]
    for before, after in zip(paths, out):
        np.testing.assert_allclose(after.points_um[[0, -1]], before.points_um[[0, -1]])


def test_branches_leaving_one_joint_are_left_alone():
    paths = [SOMA, _path((10, 0, 0), (40, 0, 0)),
             _path((40, 0, 0), (80, 3, 0)), _path((40, 0, 0), (80, -3, 0))]
    out, moves = separate_paths(paths, 1.0)
    assert moves == []
    assert all(a is b for a, b in zip(paths, out))
