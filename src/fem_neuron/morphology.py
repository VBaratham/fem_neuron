"""SWC morphology loader for fem_neuron.

Reads a .swc file, groups its contiguous unbranched point chains into
NEURON-style Sections, connects them via the shim's `Section.connect`,
and returns the list of Sections (root first).

The SWC format (see http://www.neuromorpho.org/myfaq.jsp):
    Each non-comment line has 7 whitespace-separated fields:
        id type x y z radius parent_id
    where:
        id         integer (≥ 1)
        type       integer (1=soma, 2=axon, 3=basal dend, 4=apical dend, ...)
        x, y, z    coordinates in micrometers
        radius     in micrometers
        parent_id  parent point's id, or -1 for the root

A "Section" in NEURON parlance is an unbranched cable. We build one
Section per maximal chain of contiguous SWC points such that:
    - the chain starts at a branch point or the root,
    - the chain ends at a branch point or a terminal, and
    - all interior points have exactly one child.

Each Section records:
    - L   (total path length along the chain, µm)
    - diam (mean diameter — twice the average radius, µm)
    - the parent Section (None for the root) and where on the parent
      this child connects (0.0 for proximal, 1.0 for distal)

This is a v0 morphology layer: we average the radius along each
section, ignoring the spatial variation of diameter (NEURON itself
also averages within each segment when nseg > 1, so this is a similar
simplification at the section granularity).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math


# -----------------------------------------------------------------------------
# Raw SWC parser
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SwcPoint:
    """One row of an SWC file."""
    id: int
    type: int
    x: float
    y: float
    z: float
    r: float
    parent_id: int


def parse_swc(path: str | Path) -> list[SwcPoint]:
    """Parse an SWC file into a list of SwcPoints.

    Skips comment lines (starting with '#') and blank lines. Raises
    ValueError on malformed rows.
    """
    points: list[SwcPoint] = []
    with open(path) as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 7:
                raise ValueError(
                    f"{path}:{lineno}: SWC row has {len(parts)} fields; expected 7. Line: {raw!r}"
                )
            try:
                pt = SwcPoint(
                    id=int(parts[0]),
                    type=int(parts[1]),
                    x=float(parts[2]),
                    y=float(parts[3]),
                    z=float(parts[4]),
                    r=float(parts[5]),
                    parent_id=int(parts[6]),
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: malformed SWC row: {raw!r}") from exc
            points.append(pt)
    if not points:
        raise ValueError(f"{path}: empty or comment-only SWC file")
    return points


# -----------------------------------------------------------------------------
# SWC → connected list of `_Section`
# -----------------------------------------------------------------------------


def _children_map(points: list[SwcPoint]) -> dict[int, list[int]]:
    """Build a parent_id → [child_id, ...] map."""
    by_parent: dict[int, list[int]] = {}
    for p in points:
        if p.parent_id != -1:
            by_parent.setdefault(p.parent_id, []).append(p.id)
    return by_parent


def _root_id(points: list[SwcPoint]) -> int:
    """Find the SWC root (parent_id = -1)."""
    roots = [p.id for p in points if p.parent_id == -1]
    if len(roots) != 1:
        raise ValueError(f"SWC must have exactly one root; got {len(roots)}")
    return roots[0]


def _euclid(a: SwcPoint, b: SwcPoint) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def load_swc(path: str | Path):
    """Load an SWC file, return a list of `_Section`s (root first), already connected.

    Each Section corresponds to one maximal unbranched chain in the SWC tree:
    it starts at a branch point (or root) and ends at the next branch point
    or a terminal. L is the total chain length, diam is the chain's average
    diameter (= 2 * mean radius along the chain).

    Sections after the first are connected to their parent via
    `child.connect(parent(1.0))` — i.e. the proximal end of the child
    attaches to the distal end of the parent. This matches how SWC-style
    morphologies are conventionally interpreted.
    """
    from fem_neuron._h import h, _Section  # local to avoid circular import at module load

    points = parse_swc(path)
    by_id: dict[int, SwcPoint] = {p.id: p for p in points}
    children = _children_map(points)
    root_id = _root_id(points)

    sections: list[_Section] = []
    parent_section_for_chain_start: dict[int, _Section | None] = {root_id: None}
    # For non-root chains: the chain's first point is the BRANCH POINT
    # (= the parent's distal SWC point). This way the section's length
    # includes the branch-point→first-child segment, matching NEURON's
    # convention that a section's L spans from its parent connection to
    # the next branch/terminal.
    parent_point_id_for_chain_start: dict[int, int | None] = {root_id: None}

    queue: list[int] = [root_id]
    while queue:
        start_id = queue.pop(0)
        parent_section = parent_section_for_chain_start.get(start_id, None)
        parent_point_id = parent_point_id_for_chain_start.get(start_id, None)

        if parent_point_id is None:
            chain: list[SwcPoint] = [by_id[start_id]]
        else:
            chain = [by_id[parent_point_id], by_id[start_id]]

        cur_id = start_id
        while True:
            kids = children.get(cur_id, [])
            if len(kids) == 1:
                cur_id = kids[0]
                chain.append(by_id[cur_id])
            else:
                break  # branch point or terminal

        # Length = sum of consecutive Euclidean distances along the chain
        # (this includes the branch-point → first-child segment for non-root sections).
        L = sum(_euclid(chain[i], chain[i + 1]) for i in range(len(chain) - 1))
        if L <= 0:
            # Single point (degenerate root); clamp to 2r or 1 µm so mesh
            # generation has something to work with.
            L = max(2 * chain[0].r, 1.0)
        # Diameter average: skip the branch point at the head of the chain.
        # Otherwise a thin dendrite hanging off a fat soma would inherit the
        # soma's radius into its mean. The branch point's geometry already
        # belongs to the parent section.
        if parent_point_id is None:
            radius_pts = chain                    # root: every point counts
        else:
            radius_pts = chain[1:]                # skip the branch point
        mean_r = sum(p.r for p in radius_pts) / len(radius_pts)

        sec = h.Section(name=f"swc_{chain[0].id}_{chain[-1].id}")
        sec.L = float(L)
        sec.diam = float(2.0 * mean_r)
        sec._swc_type = chain[-1].type
        sec._swc_chain_ids = [p.id for p in chain]

        # Populate sec._pt3d from the SWC chain so the branched mesher
        # (M4 stage 3) gets real 3D coordinates. We use the section's
        # mean diameter for every point — variable-radius support is
        # M4 stage 3b. The branch-point's coords are included for
        # non-root sections (so the cylinder starts AT the branch point).
        for p in chain:
            sec._pt3d.append((float(p.x), float(p.y), float(p.z), float(2.0 * mean_r)))

        if parent_section is not None:
            sec.connect(parent_section(1.0))

        sections.append(sec)

        # Enqueue children of the branch/terminal point as chain starts.
        # The new chain's first point is the branch point itself.
        if len(children.get(cur_id, [])) > 1:
            for kid in children[cur_id]:
                parent_section_for_chain_start[kid] = sec
                parent_point_id_for_chain_start[kid] = cur_id
                queue.append(kid)

    return sections
