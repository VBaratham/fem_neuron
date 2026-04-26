"""The `h` façade — entry point that mimics `neuron.h`.

NEURON's execution model is declarative + lazy: the user writes a
script that builds geometry, inserts mechanisms, attaches recordings,
sets parameters — and only at `h.continuerun()` does anything actually
run. Our shim mirrors that. We collect declarations into in-memory
proxy objects (Section, Segment, IClamp, Vector), and on
`h.continuerun()` we translate into a `CylinderScenario` and dispatch
to `_validation.cylinder_compare.run_fem`.

Currently supported (M2 minimal):
    h.Section(name=...)            — single section only (no branching)
    sec.L, sec.diam, sec.Ra, sec.cm, sec.nseg
    sec.insert("pas")              — passive leak mechanism
    for seg in sec: ...            — iterate segments
    seg.pas.g, seg.pas.e           — set/get passive params
    seg._ref_v                     — recording reference for V_m at seg
    h._ref_t                       — recording reference for time
    h.IClamp(sec(x))               — current clamp at a segment
    iclamp.delay, iclamp.dur, iclamp.amp
    h.Vector()
    vec.record(ref)                — register a recording
    vec.to_python()                — read out after run
    h.dt, h.finitialize(v_init), h.continuerun(t_stop)
    h.load_file(path)              — no-op (only stdrun.hoc is recognized)

Anything else raises NotImplementedError with a pointer to PROJECT_PLAN.md.

NEURON conventions (preserved at the API surface):
    L      [µm]                     length of section
    diam   [µm]                     diameter
    Ra     [Ω·cm]                   axial resistivity
    cm     [µF/cm²]                 specific membrane capacitance
    pas.g  [S/cm²]                  leak conductance
    pas.e  [mV]                     leak reversal potential
    IClamp.amp  [nA], delay/dur [ms]
    h.dt   [ms], h.continuerun(t_stop) [ms]

Internally we convert to SI for `CylinderScenario` (which already owns
the conversion).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fem_neuron._validation.cylinder_compare import SimResult


# =============================================================================
# References — what `vec.record(...)` accepts
# =============================================================================


@dataclass(frozen=True)
class _RefT:
    """Sentinel for h._ref_t — the simulation time vector."""
    pass


@dataclass(frozen=True)
class _RefV:
    """Sentinel for sec(x)._ref_v — V_m at a segment."""
    section_id: int
    x: float


# =============================================================================
# Mechanisms (passive leak only at M2)
# =============================================================================


class _PasMech:
    """Per-segment view onto a passive-leak mechanism's parameters.

    NEURON's `seg.pas.g` and `seg.pas.e` would normally let you set
    different values per segment. For M2 we treat the section as having
    uniform pas params; assigning to one segment's `.g` updates the
    whole section's value.
    """

    def __init__(self, section: "_Section"):
        self._section = section

    @property
    def g(self) -> float:
        return self._section._pas_g

    @g.setter
    def g(self, val: float):
        self._section._pas_g = float(val)

    @property
    def e(self) -> float:
        return self._section._pas_e

    @e.setter
    def e(self, val: float):
        self._section._pas_e = float(val)


class _HhMech:
    """Per-segment view onto a Hodgkin-Huxley mechanism's parameters.

    M3 minimal: accepts the standard NEURON hh attribute names but uses
    cgx's HH defaults at run time. Setting non-default conductances or
    reversal potentials is not honored yet.
    """

    def __init__(self, section: "_Section"):
        self._section = section

    # NEURON's hh has gnabar (S/cm²), gkbar (S/cm²), gl (S/cm²),
    # ena, ek, el (mV). We accept reads/writes but currently don't
    # propagate non-default values — cgx's HH uses its built-in defaults.
    @property
    def gnabar(self) -> float:
        return self._section._hh.get("gnabar", 0.12)
    @gnabar.setter
    def gnabar(self, v: float):
        self._section._hh["gnabar"] = float(v)
    @property
    def gkbar(self) -> float:
        return self._section._hh.get("gkbar", 0.036)
    @gkbar.setter
    def gkbar(self, v: float):
        self._section._hh["gkbar"] = float(v)
    @property
    def gl(self) -> float:
        return self._section._hh.get("gl", 0.0003)
    @gl.setter
    def gl(self, v: float):
        self._section._hh["gl"] = float(v)
    @property
    def ena(self) -> float:
        return self._section._hh.get("ena", 50.0)
    @ena.setter
    def ena(self, v: float):
        self._section._hh["ena"] = float(v)
    @property
    def ek(self) -> float:
        return self._section._hh.get("ek", -77.0)
    @ek.setter
    def ek(self, v: float):
        self._section._hh["ek"] = float(v)
    @property
    def el(self) -> float:
        return self._section._hh.get("el", -54.3)
    @el.setter
    def el(self, v: float):
        self._section._hh["el"] = float(v)


# =============================================================================
# Segment — sec(x)
# =============================================================================


class _Segment:
    """A point along a section, addressed by normalized x ∈ [0, 1]."""

    def __init__(self, section: "_Section", x: float):
        self._section = section
        self.x = float(x)

    @property
    def _ref_v(self):
        """Reference for `Vector.record(seg._ref_v)`."""
        return _RefV(section_id=id(self._section), x=self.x)

    @property
    def pas(self) -> _PasMech:
        if "pas" not in self._section._mechanisms:
            raise AttributeError(
                "section has no 'pas' mechanism — call sec.insert('pas') first"
            )
        return _PasMech(self._section)

    @property
    def hh(self) -> _HhMech:
        if "hh" not in self._section._mechanisms:
            raise AttributeError(
                "section has no 'hh' mechanism — call sec.insert('hh') first"
            )
        return _HhMech(self._section)

    @property
    def ena(self) -> float:
        if "hh" in self._section._mechanisms:
            return self._section._hh.get("ena", 50.0)
        raise AttributeError("seg.ena requires hh inserted")
    @ena.setter
    def ena(self, v: float):
        if "hh" not in self._section._mechanisms:
            raise AttributeError("seg.ena requires hh inserted")
        self._section._hh["ena"] = float(v)

    @property
    def ek(self) -> float:
        if "hh" in self._section._mechanisms:
            return self._section._hh.get("ek", -77.0)
        raise AttributeError("seg.ek requires hh inserted")
    @ek.setter
    def ek(self, v: float):
        if "hh" not in self._section._mechanisms:
            raise AttributeError("seg.ek requires hh inserted")
        self._section._hh["ek"] = float(v)


# =============================================================================
# Section
# =============================================================================


class _Section:
    """A single NEURON-style cylindrical section."""

    def __init__(self, name: str | None, parent_h: "_HFacade"):
        self.name = name or "Section"
        self._parent_h = parent_h
        # NEURON defaults (most are placeholders; user is expected to set them)
        self.L: float = 100.0          # µm
        self.diam: float = 500.0       # µm — clearly non-physical default; user must set
        self.Ra: float = 35.4          # Ω·cm
        self.cm: float = 1.0           # µF/cm²
        self.nseg: int = 1
        self._mechanisms: set[str] = set()
        self._pas_g: float = 0.001     # S/cm²
        self._pas_e: float = -65.0     # mV
        self._hh: dict = {}            # hh-mech params; reads see NEURON defaults
        # Topology (set by Section.connect; root section has parent_section=None)
        self._parent_section: _Section | None = None
        self._parent_x: float = 1.0

    def insert(self, mech_name: str):
        if mech_name not in ("pas", "hh"):
            raise NotImplementedError(
                f"sec.insert({mech_name!r}) — only 'pas' (M2) and 'hh' (M3) "
                f"are supported. See PROJECT_PLAN.md for the milestone schedule."
            )
        self._mechanisms.add(mech_name)
        return None

    def connect(self, parent_or_segment, parent_x: float | None = None):
        """Attach this section to a parent.

        Mirrors NEURON's two calling conventions:
            child.connect(parent_segment)            # parent_segment = parent(x)
            child.connect(parent_section, x_norm)    # legacy positional form

        `x_norm` is where on the parent this child connects, in [0, 1].
        Default 1.0 (distal end of parent), matching NEURON's default.

        For the M4 stage 1 implementation we record the topology but the
        branched mesher (M4 stage 3) is what actually uses it. Calling
        `h.continuerun()` with multiple connected sections falls back to
        simulating only the root section with a warning.
        """
        if isinstance(parent_or_segment, _Segment):
            if parent_x is not None:
                raise TypeError(
                    "connect(parent_segment) takes the segment alone; "
                    "use connect(parent_section, x) for the two-arg form."
                )
            parent_section = parent_or_segment._section
            x = parent_or_segment.x
        elif isinstance(parent_or_segment, _Section):
            parent_section = parent_or_segment
            x = 1.0 if parent_x is None else float(parent_x)
        else:
            raise TypeError(
                f"connect expects a Section or Segment; got {type(parent_or_segment).__name__}"
            )

        if not 0.0 <= x <= 1.0:
            raise ValueError(f"parent_x must be in [0, 1]; got {x}")

        self._parent_section = parent_section
        self._parent_x = x
        return None

    def __call__(self, x: float) -> _Segment:
        return _Segment(self, x)

    def __iter__(self):
        # Iterate over evenly spaced segments (centers of nseg sub-intervals)
        for i in range(self.nseg):
            x = (i + 0.5) / self.nseg
            yield _Segment(self, x)


# =============================================================================
# IClamp
# =============================================================================


class _IClamp:
    """Current-clamp point process, attached at a segment."""

    def __init__(self, segment: _Segment, parent_h: "_HFacade"):
        self._segment = segment
        self._parent_h = parent_h
        self.delay: float = 0.0  # ms
        self.dur: float = 0.0    # ms
        self.amp: float = 0.0    # nA


# =============================================================================
# Vector
# =============================================================================


class _Vector:
    """A recording vector. After h.continuerun(), `to_python()` returns a list."""

    def __init__(self, parent_h: "_HFacade"):
        self._parent_h = parent_h
        self._target: _RefT | _RefV | None = None
        self._data: list[float] | None = None

    def record(self, ref: _RefT | _RefV) -> "_Vector":
        if not isinstance(ref, (_RefT, _RefV)):
            raise TypeError(
                f"Vector.record expects a _RefT or _RefV reference; got {type(ref).__name__}. "
                f"Use h._ref_t or seg._ref_v."
            )
        self._target = ref
        self._parent_h._vectors.append(self)
        return self

    def to_python(self) -> list[float]:
        if self._data is None:
            return []
        return list(self._data)

    def __len__(self) -> int:
        return len(self._data) if self._data is not None else 0


# =============================================================================
# The h façade itself
# =============================================================================


class _HFacade:
    """NEURON's `h` look-alike."""

    def __init__(self):
        self.dt: float = 0.025          # ms
        self.t: float = 0.0             # ms
        self._sections: list[_Section] = []
        self._iclamps: list[_IClamp] = []
        self._vectors: list[_Vector] = []
        self._v_init: float | None = None
        self._t_array: list[float] | None = None  # populated by run

    # --- factories ---

    def Section(self, name: str | None = None) -> _Section:
        sec = _Section(name=name, parent_h=self)
        self._sections.append(sec)
        return sec

    def IClamp(self, segment: _Segment) -> _IClamp:
        if not isinstance(segment, _Segment):
            raise TypeError(f"h.IClamp expects a Segment (sec(x)); got {type(segment).__name__}")
        clamp = _IClamp(segment, parent_h=self)
        self._iclamps.append(clamp)
        return clamp

    def Vector(self) -> _Vector:
        return _Vector(parent_h=self)

    # --- references ---

    @property
    def _ref_t(self) -> _RefT:
        return _RefT()

    # --- HOC compatibility no-ops ---

    def load_file(self, path: str):
        """No-op for `stdrun.hoc`. Anything else is unsupported."""
        if "stdrun.hoc" not in str(path):
            raise NotImplementedError(
                f"h.load_file({path!r}) — only 'stdrun.hoc' is recognized as a no-op in M2. "
                f"Real HOC interpretation is far out of scope."
            )

    # --- simulation control ---

    def finitialize(self, v_init: float):
        """Set the initial membrane potential. Doesn't actually run anything;
        the FEM problem is built lazily when `continuerun` is called.
        """
        self._v_init = float(v_init)
        self.t = 0.0

    def continuerun(self, t_stop: float):
        """Build the FEM scenario from collected state, run, and populate
        every registered Vector.
        """
        if self._v_init is None:
            raise RuntimeError("Call h.finitialize(v_init) before h.continuerun(t_stop).")
        if len(self._sections) == 0:
            raise RuntimeError("No Section created — call h.Section() first.")
        if len(self._sections) > 1:
            # M4 stage 1: parsing + Section.connect() work, but the branched
            # mesher isn't here yet. We simulate only the root section to
            # exercise the API; full branched topology lands at M4 stage 3.
            roots = [s for s in self._sections if s._parent_section is None]
            if len(roots) != 1:
                raise NotImplementedError(
                    f"Multi-section topology with {len(roots)} roots is not yet "
                    "supported (M4 stage 3+). Pass a single connected tree."
                )
            print(
                f"[fem_neuron h.continuerun] {len(self._sections)} sections present "
                f"but only the root will be simulated (M4 mesh stage pending)."
            )
            sec = roots[0]
        else:
            sec = self._sections[0]
        if not sec._mechanisms:
            raise NotImplementedError(
                "Insert at least one mechanism on your section before calling continuerun. "
                "Currently supported: 'pas' (M2), 'hh' (M3)."
            )
        if not sec._mechanisms.issubset({"pas", "hh"}):
            unknown = sec._mechanisms - {"pas", "hh"}
            raise NotImplementedError(f"Unsupported mechanisms: {unknown}")
        # Single-mechanism only for now
        if len(sec._mechanisms) > 1:
            raise NotImplementedError("Mixing pas + hh on the same section not yet supported.")
        mechanism = "passive" if "pas" in sec._mechanisms else "hh"

        # IClamp aggregation
        if len(self._iclamps) > 1:
            raise NotImplementedError(
                f"Only one IClamp per simulation is supported in M2; got {len(self._iclamps)}."
            )
        iclamp = self._iclamps[0] if self._iclamps else None

        # Sample positions for V_m recording
        v_refs = [v._target for v in self._vectors if isinstance(v._target, _RefV)]
        if v_refs and any(r.section_id != id(sec) for r in v_refs):
            raise NotImplementedError("Vector.record(seg._ref_v) only supported for the single configured section.")
        sample_x_norm = tuple(r.x for r in v_refs) or (0.5,)

        # Translate NEURON units → CylinderScenario fields
        from fem_neuron._validation import CylinderScenario, run_fem

        # NEURON's `pas.g` is in S/cm² → R_m in Ω·cm² is 1/g
        Rm_ohm_cm2 = 1.0 / sec._pas_g if sec._pas_g > 0 else float("inf")

        # NEURON's IClamp at sec(x) injects current into segment containing x.
        # With nseg=N, that segment occupies a fraction 1/N of the cable. We
        # mirror that here so M3's whole-compartment injection (nseg=1) covers
        # the full cylinder, and longer cables with nseg>>1 inject narrowly.
        inj_extent_norm = 1.0 / max(1, int(sec.nseg))

        # Mesh-resolution heuristic. We want cells roughly isotropic and small
        # enough to resolve the cylinder. Lateral cell size is fixed by
        # n_lateral=10 over a box of width 2*(R + ecs_pad) where ecs_pad
        # defaults to max(10, 2R) in cylinder_to_xdmf. So lateral cells are
        # ~3-7 µm. Match that axially with a floor of 4 cells (so very short
        # compartments like M3's 20 µm sphere-equivalent don't get under-
        # resolved at n_axial=2).
        n_axial_override = max(4, int(round(sec.L / 5.0)))

        # If the user set hh.ena/ek, propagate; cgx will use Nernst by default
        # otherwise. (Honouring per-segment overrides is M3-extension territory.)

        scenario_kwargs = dict(
            L_um=sec.L,
            diam_um=sec.diam,
            Ra_ohm_cm=sec.Ra,
            Rm_ohm_cm2=Rm_ohm_cm2,
            Cm_uF_cm2=sec.cm,
            e_leak_mV=sec._pas_e,
            v_init_mV=self._v_init,
            t_stop_ms=float(t_stop),
            dt_ms=self.dt,
            sample_x_norm=sample_x_norm,
            I_inj_nA=iclamp.amp if iclamp else 0.0,
            inj_x_norm=iclamp._segment.x if iclamp else 0.0,
            inj_extent_norm=inj_extent_norm,
            direct_solver=False,
            mechanism=mechanism,
            n_axial_override=n_axial_override,
        )
        scenario = CylinderScenario(**scenario_kwargs)

        with tempfile.TemporaryDirectory(prefix="fem_neuron_h_") as tmp:
            result = run_fem(scenario, work_dir=Path(tmp))

        # Populate vectors
        t_ms = result.t_s * 1e3
        for vec in self._vectors:
            if isinstance(vec._target, _RefT):
                vec._data = list(t_ms)
            elif isinstance(vec._target, _RefV):
                # Find matching sample index
                idx = next(
                    (i for i, r in enumerate(v_refs) if r is vec._target),
                    None,
                )
                if idx is None:
                    # Match by approximate x position
                    idx = int(min(range(len(sample_x_norm)),
                                  key=lambda i: abs(sample_x_norm[i] - vec._target.x)))
                # V_m_xt_V is shape (n_x, n_t), in V → convert to mV
                vec._data = list(result.V_m_xt_V[idx, :] * 1e3)

        self.t = float(t_stop)

    # --- everything else ---

    def __getattr__(self, name: str):
        raise NotImplementedError(
            f"fem_neuron.h.{name} is not yet implemented. "
            f"See PROJECT_PLAN.md for the planned API surface and milestones."
        )


h = _HFacade()
