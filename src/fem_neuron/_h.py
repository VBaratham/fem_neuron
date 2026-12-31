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

    def __setattr__(self, name: str, value):
        """Handle NEURON-style ``seg.<param>_<suffix> = value`` assignments
        for inserted mechanisms. Routes to ``section._mech_params`` so
        ``_continuerun_cell`` reads the right values when constructing
        codegen IonicModel instances.

        Three things must hold for routing to fire:
          1. The attribute name matches ``<param>_<suffix>``.
          2. ``<suffix>`` is one of the inserted mechanisms.
          3. We're already past __init__ (otherwise self._section / self.x
             writes would loop).

        On NEURON's real h, ``seg.<param>_<suffix>`` sets a per-segment
        RANGE value. Our shim stores at section level (per-segment
        non-uniformity isn't yet supported); the cgx multi-mech dispatch
        treats each section's mech as spatially uniform across its
        gamma_tag, so a per-section scalar is the right granularity for
        now. We accept the per-segment write and silently keep the last
        value written.
        """
        # During __init__, _section/x aren't set yet — fall through to
        # default attribute set so we can populate them.
        if "_section" not in self.__dict__ or name.startswith("_") or name == "x":
            object.__setattr__(self, name, value)
            return
        # Built-ins handled by their own properties (ena/ek/pas/hh).
        if name in ("ena", "ek"):
            object.__setattr__(self, name, value)
            return
        # Try to parse as <param>_<suffix>.
        if "_" in name:
            sec = self._section
            for suffix in sec._mechanisms:
                if name.endswith("_" + suffix):
                    param = name[: -(len(suffix) + 1)]
                    if suffix == "pas":
                        # Built-in pas: route to section's _pas_g/_pas_e.
                        if param == "g":
                            sec._pas_g = float(value)
                        elif param == "e":
                            sec._pas_e = float(value)
                        else:
                            sec._mech_params.setdefault("pas", {})[param] = float(value)
                        return
                    if suffix == "hh":
                        sec._hh[param] = float(value)
                        return
                    # Codegen-emitted mech: stash on _mech_params.
                    sec._mech_params.setdefault(suffix, {})[param] = float(value)
                    return
        # Not a recognised mechanism param — fall through to default
        # attribute set (lets debuggers/tests stash arbitrary attrs).
        object.__setattr__(self, name, value)


# =============================================================================
# Section
# =============================================================================


class _CallableStr(str):
    """str that is also callable (returns itself). Lets ``sec.name`` behave
    both as an attribute (legacy fem_neuron code) and as a method matching
    NEURON's ``sec.name()`` API."""
    __slots__ = ()

    def __call__(self) -> str:
        return str(self)


class _Section:
    """A single NEURON-style cylindrical section."""

    def __init__(self, name: str | None, parent_h: "_HFacade"):
        # NEURON exposes `sec.name()` as a method returning a string. Wrap
        # the name in a `str` subclass that is also callable, so existing
        # `sec.name`-as-attribute code keeps working alongside the canonical
        # NEURON API `sec.name()`.
        self.name = _CallableStr(name or "Section")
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
        # Per-section parameter values for codegen-emitted mechanisms,
        # keyed by NMODL SUFFIX. Populated by `_apply_builtin_mech_params`
        # during HOC ingest; consumed by `_build_multi_mech_class_list`.
        self._mech_params: dict[str, dict[str, float]] = {}
        # Per-section NMODL ASSIGNED-block ion values (ena, ek, eca, …)
        # captured from ``psection['ions']`` during HOC ingest. Keyed by
        # ion name → {ena|ek|eca|nai|nao|...: value}. Consumed by
        # ``_continuerun_cell`` when populating the CellScenario
        # ena_mV / ek_mV / eca_mV fields (uniform-across-sections only).
        self._ions: dict[str, dict[str, float]] = {}
        # Topology (set by Section.connect; root section has parent_section=None)
        self._parent_section: _Section | None = None
        self._parent_x: float = 1.0
        # 3D geometry (M4 stage 3 — set by h.pt3dadd / h.pt3dclear).
        # Each entry is (x, y, z, diam) in µm. If empty, the section is
        # treated as a 1D cable with implicit geometry (sec.L, sec.diam).
        self._pt3d: list[tuple[float, float, float, float]] = []

    def insert(self, mech_name: str):
        """Insert a mechanism into this section by NMODL SUFFIX.

        Built-ins (`pas`, `hh`) take their hand-written cgx paths.
        Anything else must have been registered via the M6 codegen —
        either auto-discovered from `_fem_neuron_generated/` in CWD
        (handled at `_HFacade.__init__`) or registered by an explicit
        `h.load_mechanisms(path)` call.
        """
        registry = self._parent_h._mech_registry
        if not registry.has(mech_name):
            known = registry.known_suffixes()
            raise NotImplementedError(
                f"sec.insert({mech_name!r}) — mechanism not registered. "
                f"Known: {known}. To use a custom NMODL mechanism, run "
                f"`python -m fem_neuron.compile_mods <dir-with-mod-files>` "
                f"first; the result auto-loads from the CWD on next "
                f"`from fem_neuron import h`."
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
        # NEURON's stdrun.hoc default; HOC ingest also picks up `tstop = …`
        # statements from the loaded file.
        self.tstop: float = 5.0         # ms
        self.celsius: float = 6.3       # °C — NEURON default
        self._sections: list[_Section] = []
        self._iclamps: list[_IClamp] = []
        self._vectors: list[_Vector] = []
        self._v_init: float | None = None
        self._t_array: list[float] | None = None  # populated by run

        # V_e probe positions registered before continuerun by callers
        # using ``fem_neuron.recording.record_v_e``. The branched-cell
        # path forwards these to ``CellScenario.probe_positions_um``;
        # after the run, ``_last_v_e_xt_V`` holds the (n_t, n_probes)
        # phi_e trace in volts (and ``_last_v_e_probes_actual_um`` holds
        # the snapped positions for diagnostic) so the recorder's
        # ``.read()`` can return.
        self._v_e_probes_um: list[tuple[float, float, float]] = []
        self._last_v_e_xt_V = None
        self._last_v_e_probes_actual_um = None

        # Auto-discover compiled-from-NMODL mechanisms in the CWD. Mirrors
        # NEURON's auto-detection of `./<arch>/.libs/libnrnmech.so` after
        # `nrnivmodl`. Users can also call `h.load_mechanisms(path)`
        # explicitly for non-CWD paths.
        from fem_neuron.mechanisms.registry import get_registry
        self._mech_registry = get_registry()
        self._mech_registry.discover_default()
        # Auto-discover NEURON-side compiled mechanism libraries
        # (`<arch>/libnrnmech.{dylib,so}`) produced by `nrnivmodl` /
        # `compile_mods`. These get passed to the HOC subprocess parser
        # so it can resolve `insert <suffix>` calls.
        self._neuron_dlls: list[Path] = list(
            self._mech_registry.discover_neuron_libs_default()
        )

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

    def allsec(self):
        """Iterator over all sections, mirroring NEURON's ``h.allsec()``."""
        return iter(self._sections)

    def _register_v_e_probes(self, positions_um) -> None:
        """Register bulk-ECS V_e probe positions for the next continuerun.

        Called from ``fem_neuron.recording.record_v_e``. Positions are in
        microns, in the same frame as section pt3d. The branched-cell
        runner snaps each probe to the nearest ECS DOF and writes the
        time series back to ``self._last_v_e_xt_V``.
        """
        self._v_e_probes_um = [tuple(map(float, p)) for p in positions_um]
        self._last_v_e_xt_V = None

    def load_file(self, path: str):
        """Load a HOC file. `stdrun.hoc` is a no-op (run-control library).

        For any other path we hand off to a NEURON subprocess (see
        `_validation.hoc_subprocess`), parse the resulting cell graph,
        and populate `h._sections` / `h._iclamps` so subsequent shim
        API calls see the imported model.

        This is M6.5 first-cut: geometry + topology + built-in
        mechanism parameters (`pas`, `hh`) are honored exactly. For
        codegen-emitted (custom) mechanisms, we register the mech but
        currently ignore per-section parameter overrides — the
        IonicModel runs with its `.mod`-file defaults. Per-section
        parameter heterogeneity is the next M6.5 slice.
        """
        if "stdrun.hoc" in str(path):
            return
        from fem_neuron._validation.hoc_subprocess import parse_hoc_subprocess
        parsed = parse_hoc_subprocess(
            path,
            nrn_load_dlls=[str(p) for p in self._neuron_dlls],
            mech_global_specs=self._mech_global_specs(),
        )
        self._populate_from_parsed_hoc(parsed)

    def _mech_global_specs(self) -> dict[str, list[str]]:
        """Build the ``{suffix: [param_names]}`` allow-list the HOC parser
        uses to query NMODL GLOBAL overrides via ``h.<param>_<suffix>``.

        Source: each registered codegen-emitted class's ``__init__``
        kwargs minus a few that are shim-internal (``problem``,
        ``tags``, ``time_steps_ODE``, ``celsius`` — celsius gets its
        own propagation path). NEURON's response to symbols that don't
        correspond to real GLOBALs is silently dropped by the
        subprocess, so a generous allow-list is harmless.
        """
        import inspect
        skip = {"self", "problem", "tags", "time_steps_ODE", "celsius"}
        specs: dict[str, list[str]] = {}
        for suffix in self._mech_registry.known_suffixes():
            cls = self._mech_registry.get(suffix)
            if cls is None or not hasattr(cls, "__init__"):
                continue
            try:
                sig = inspect.signature(cls.__init__)
            except (TypeError, ValueError):
                continue
            names = [
                n for n, p in sig.parameters.items()
                if p.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
                and n not in skip
            ]
            if names:
                specs[suffix] = names
        return specs

    def _populate_from_parsed_hoc(self, parsed: dict) -> None:
        """Build _Section / _IClamp objects from a `parse_hoc_subprocess` dict."""
        # Globals first so subsequent code (e.g. `continuerun(tstop)`) sees them.
        g = parsed.get("globals", {})
        if g.get("dt") is not None:
            self.dt = float(g["dt"])
        if g.get("v_init") is not None:
            self._v_init = float(g["v_init"])
        if g.get("tstop") is not None:
            self.tstop = float(g["tstop"])
        if g.get("celsius") is not None:
            self.celsius = float(g["celsius"])

        # NMODL GLOBAL overrides captured by the HOC subprocess.
        # Applied per-section as a low-priority backstop in
        # `_apply_builtin_mech_params` — per-section RANGE overrides
        # from `density_mechs` still win when both are set.
        mech_globals = parsed.get("mech_globals", {})

        # Build sections in declaration order. Track name → section so we
        # can wire up `connect` afterwards.
        by_name: dict[str, _Section] = {}
        for sd in parsed["sections"]:
            sec = self.Section(name=sd["name"])
            sec.L = float(sd["L"])
            sec.diam = float(sd["diam"])
            sec.Ra = float(sd["Ra"])
            sec.cm = float(sd["cm"])
            sec.nseg = int(sd["nseg"])
            for x, y, z, d in sd.get("pt3d", []):
                sec._pt3d.append((float(x), float(y), float(z), float(d)))
            for mech_name, params in sd.get("mechanisms", {}).items():
                sec.insert(mech_name)  # raises if not registered
                # GLOBALs first (lower priority), then RANGE per-section
                # overrides on top so they win when names collide.
                merged = {**mech_globals.get(mech_name, {}), **params}
                _apply_builtin_mech_params(sec, mech_name, merged)
            # NMODL ASSIGNED-block ion values (ena/ek/eca + concentrations).
            # Keep only scalar fields (uniform across segments) for now —
            # per-segment heterogeneity isn't on the FEM-side path yet.
            for ion_name, fields in sd.get("ions", {}).items():
                sec._ions[ion_name] = {
                    k: float(v) for k, v in fields.items()
                    if isinstance(v, (int, float))
                }
            by_name[sd["name"]] = sec

        # Wire up parent connections (after all sections exist).
        for sd in parsed["sections"]:
            parent_dict = sd.get("parent")
            if not parent_dict:
                continue
            child = by_name[sd["name"]]
            parent_sec = by_name.get(parent_dict["name"])
            if parent_sec is None:  # pragma: no cover - should always resolve
                raise RuntimeError(
                    f"HOC parser referenced parent section "
                    f"{parent_dict['name']!r} which wasn't itself parsed."
                )
            child.connect(parent_sec, float(parent_dict["x"]))

        # IClamps.
        for cd in parsed.get("iclamps", []):
            sec = by_name.get(cd["sec_name"])
            if sec is None:
                continue
            clamp = self.IClamp(sec(float(cd["x"])))
            clamp.delay = float(cd["delay"])
            clamp.dur = float(cd["dur"])
            clamp.amp = float(cd["amp"])

    def load_mechanisms(self, path: str | "Path") -> list[str]:
        """Register every `<suffix>.py` in `path` as a usable mechanism.

        Mirrors NEURON's `h.nrn_load_dll(...)` for compiled mechanism
        libraries. The `path` should be a directory written by
        `python -m fem_neuron.compile_mods <dir>` — typically named
        `_fem_neuron_generated`. Returns the list of newly-registered
        SUFFIX strings (so the caller can sanity-check what got loaded).

        Auto-discovery in CWD already runs on `_HFacade.__init__`, so
        most users won't need to call this directly.
        """
        from pathlib import Path as _Path
        return self._mech_registry.discover([_Path(path)])

    # --- Import3d_* HOC compatibility (M4 stage 5) ---
    #
    # Many published Python-NEURON scripts import morphologies via
    #
    #     imp = h.Import3d_SWC_read()
    #     imp.input("file.swc")
    #     gui = h.Import3d_GUI(imp, 0)
    #     gui.instantiate(None)
    #
    # We support that pattern by mapping Import3d_SWC_read.input → our
    # `morphology.parse_swc`, and instantiate → the same logic
    # `morphology.load_swc` uses to build connected `_Section` trees.
    # Output sections are appended to `h._sections`, the same place
    # `h.Section()` puts them, so the rest of the shim sees them.

    def Import3d_SWC_read(self):
        return _Import3dSWCRead(parent_h=self)

    def Import3d_GUI(self, importer, _flag=0):
        if not hasattr(importer, "_instantiate"):
            raise TypeError(
                f"Import3d_GUI expects an Import3d_*_read importer; "
                f"got {type(importer).__name__}"
            )
        return _Import3dGUI(importer, parent_h=self)

    def Import3d_Neurolucida3(self):
        raise NotImplementedError(
            "Import3d_Neurolucida3 is not yet implemented. fem_neuron currently "
            "loads only SWC; convert your .asc to .swc (e.g., via NEURON's HOC "
            "Import3d_Neurolucida3 once, exporting the resulting Sections to "
            "an SWC file) and use Import3d_SWC_read instead. Tracked at M4 "
            "stage 5b in PROJECT_PLAN.md."
        )

    # --- 3D geometry (M4 stage 3) ---

    def pt3dclear(self, *, sec: _Section):
        """Clear the section's 3D point list.

        NEURON form: `h.pt3dclear(sec=sec)`.
        """
        if not isinstance(sec, _Section):
            raise TypeError(f"sec= must be a Section; got {type(sec).__name__}")
        sec._pt3d.clear()

    def pt3dadd(self, x: float, y: float, z: float, diam: float, *, sec: _Section):
        """Append a (x, y, z, diam) point to the section's 3D path.

        NEURON form: `h.pt3dadd(x, y, z, d, sec=sec)`. All in µm. Used by
        Import3d_*, by SWC loaders, and by hand-built models that need
        explicit 3D placement (e.g., for branched morphologies in M4
        stage 3+).
        """
        if not isinstance(sec, _Section):
            raise TypeError(f"sec= must be a Section; got {type(sec).__name__}")
        sec._pt3d.append((float(x), float(y), float(z), float(diam)))

    def n3d(self, *, sec: _Section) -> int:
        """Number of pt3d points on a section."""
        return len(sec._pt3d)

    def x3d(self, i: int, *, sec: _Section) -> float:
        return sec._pt3d[int(i)][0]

    def y3d(self, i: int, *, sec: _Section) -> float:
        return sec._pt3d[int(i)][1]

    def z3d(self, i: int, *, sec: _Section) -> float:
        return sec._pt3d[int(i)][2]

    def diam3d(self, i: int, *, sec: _Section) -> float:
        return sec._pt3d[int(i)][3]

    # --- simulation control ---

    @property
    def v_init(self) -> float:
        """NEURON's HOC global ``v_init`` — initial membrane potential
        used by ``finitialize()`` when called with no argument. Mirrors
        the value parsed out of the loaded HOC (or the −65 mV NEURON
        default if nothing set it). Writeable so that
        ``h.v_init = -70`` works the same as NEURON.
        """
        return self._v_init if self._v_init is not None else -65.0

    @v_init.setter
    def v_init(self, value: float) -> None:
        self._v_init = float(value)

    def finitialize(self, v_init: float | None = None):
        """Set the initial membrane potential. Doesn't actually run
        anything; the FEM problem is built lazily when `continuerun` is
        called.

        NEURON's `h.finitialize()` defaults to `v_init` if no argument is
        given. We mirror that.
        """
        if v_init is None:
            v_init = self._v_init if self._v_init is not None else -65.0
        self._v_init = float(v_init)
        self.t = 0.0

    def run(self):
        """NEURON's `h.run()` — full simulation start-to-tstop wrapper.

        Equivalent of stdrun.hoc's `run()`: calls `finitialize()` (which
        seeds membrane potential from `v_init` or the default −65 mV)
        and then `continuerun(tstop)`. HOC scripts that drive their
        simulation with `run()` (instead of `finitialize` + `continuerun`)
        work without modification.
        """
        self.finitialize()
        self.continuerun(self.tstop)

    def continuerun(self, t_stop: float):
        """Build the FEM scenario from collected state, run, and populate
        every registered Vector.
        """
        if self._v_init is None:
            raise RuntimeError("Call h.finitialize(v_init) before h.continuerun(t_stop).")
        if len(self._sections) == 0:
            raise RuntimeError("No Section created — call h.Section() first.")

        # Synthesize pt3d for any section that doesn't already have it. The
        # branched path is the canonical FEM-side simulator (gmsh body-fitted
        # mesh, Neumann IClamp with delay/dur, V_e probes); cylinder_compare's
        # structured-box / bulk-source path is now opt-in only via
        # ``config.solver.legacy_single_cylinder_path``. NEURON sections
        # without pt3d don't have an inherent 3D orientation, so we lay each
        # one along z from (0,0,0) to (0,0,L); for chained / multi-section
        # setups without pt3d we still fall through to the linear-chain
        # composer since a synthesized z-axis would collide.
        if len(self._sections) == 1 and not self._sections[0]._pt3d:
            sec0 = self._sections[0]
            sec0._pt3d = [
                (0.0, 0.0, 0.0, float(sec0.diam)),
                (0.0, 0.0, float(sec0.L), float(sec0.diam)),
            ]

        if len(self._sections) > 1:
            # M4 stage 2: a linear chain of same-diameter sections can be
            # composed into a single equivalent cable.
            chain = _try_compose_linear_chain(self._sections)
            if chain is not None:
                return self._continuerun_linear_chain(chain, t_stop)
            # M4 stage 3: branched topology with sections that have pt3d
            # coordinates. Same-diameter and same-mechanism only for now.
            if all(len(s._pt3d) >= 2 for s in self._sections):
                return self._continuerun_cell(t_stop)
            raise NotImplementedError(
                "Multi-section topology requires either a linear chain "
                "(stage 2) or pt3d coordinates on every section (stage 3+). "
                "Got sections without pt3d points and a non-linear topology."
            )

        # Single section: route through the same branched path as the
        # rest of the shim. The legacy bulk-source ``cylinder_compare``
        # path that used to live below is still exercised by the validation
        # tests, but the shim no longer reaches it — IClamp delay/dur,
        # V_e probes, and per-section mechanisms now all come from one
        # place.
        return self._continuerun_cell(t_stop)

        sec = self._sections[0]
        if not sec._mechanisms:
            raise NotImplementedError(
                "Insert at least one mechanism on your section before calling continuerun. "
                "Currently supported: 'pas' (M2), 'hh' (M3), and any NMODL "
                "mechanism compiled via `python -m fem_neuron.compile_mods`."
            )
        # Mechanism dispatch:
        #   - single built-in (`pas` / `hh`) → legacy mechanism string
        #     ("passive" / "hh") — keeps M2/M3 and the per-ion-leak
        #     bookkeeping in cylinder_compare unchanged.
        #   - everything else (single custom mech, or any multi-mech) →
        #     mechanism="custom" with a list of (class, kwargs) so
        #     per-section parameter overrides flow through.
        custom_mech_class: type | None = None
        custom_mech_classes: list[tuple[type, dict]] = []
        if sec._mechanisms == {"pas"}:
            mechanism = "passive"
        elif sec._mechanisms == {"hh"}:
            mechanism = "hh"
        else:
            mechanism = "custom"
            custom_mech_classes = _build_multi_mech_class_list(
                sec, self._mech_registry, celsius=self.celsius,
            )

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

        # Mesh-resolution heuristic. The structured box mesh has lateral cell
        # size = 2*(R+ecs_pad)/n_lateral; with n_lateral=10 and ecs_pad=200 µm
        # (config default) thin cables (R=5 µm) end up with 41 µm cells and
        # NO cell centroid lands inside the cylinder. Pin ecs_pad so at least
        # 2-3 lateral cells fall inside the cylinder. Axial resolution must
        # also be fine enough that the IClamp's per-segment injection slab
        # (extent = L/nseg) contains ≥ 1 cell; we therefore pick n_axial >
        # nseg so the slab and an axial cell are comparable.
        R_um = 0.5 * sec.diam
        ecs_pad_um_override = max(10.0, 4.0 * R_um)
        n_axial_override = max(20, int(sec.nseg) + 1)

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
            # `False` here lets cylinder_compare.run_fem fall back to
            # `fem_neuron.config.solver.direct_solver`, so a scenario can
            # opt into MUMPS via fem_config without us hard-coding it.
            direct_solver=False,
            mechanism=mechanism,
            custom_mechanism_class=custom_mech_class,
            custom_mechanism_classes=tuple(custom_mech_classes),
            n_axial_override=n_axial_override,
            ecs_pad_um=ecs_pad_um_override,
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

    def _continuerun_linear_chain(self, chain: "LinearChain", t_stop: float):
        """Run a linear chain of same-diameter sections by composing them
        into a single equivalent CylinderScenario with combined length.

        Section-local positions get mapped to combined-cable normalized
        positions via the chain's `to_global_x_norm` method.
        """
        # Mechanism / mechanism params come from the chain (validated uniform)
        mechanism = "passive" if chain.mechanism == "pas" else "hh"
        Rm_ohm_cm2 = 1.0 / chain.pas_g if chain.pas_g > 0 else float("inf")

        # IClamp aggregation
        if len(self._iclamps) > 1:
            raise NotImplementedError(
                f"Only one IClamp per simulation is supported; got {len(self._iclamps)}."
            )
        iclamp = self._iclamps[0] if self._iclamps else None
        inj_x_norm_combined = 0.0
        inj_extent_norm = 1.0
        if iclamp is not None:
            inj_sec = iclamp._segment._section
            inj_x_norm_combined = chain.to_global_x_norm(inj_sec, iclamp._segment.x)
            # IClamp covers a single segment of nseg=N → fraction 1/N of THAT
            # section, which is L_sec/(N * L_total) of the combined cable.
            inj_extent_norm = inj_sec.L / (chain.L_total * max(1, int(inj_sec.nseg)))

        # Sample positions: map each Vector(seg._ref_v) to combined coords
        v_refs = [v._target for v in self._vectors if isinstance(v._target, _RefV)]
        sample_x_combined = []
        for r in v_refs:
            sec = chain.section_by_id[r.section_id]
            sample_x_combined.append(chain.to_global_x_norm(sec, r.x))
        sample_x_norm = tuple(sample_x_combined) or (0.5,)

        from fem_neuron._validation import CylinderScenario, run_fem
        n_axial_override = max(4, int(round(chain.L_total / 5.0)))
        ecs_pad_um_override = max(10.0, 4.0 * 0.5 * chain.diam)
        scenario = CylinderScenario(
            L_um=chain.L_total,
            diam_um=chain.diam,
            Ra_ohm_cm=chain.Ra,
            Rm_ohm_cm2=Rm_ohm_cm2,
            Cm_uF_cm2=chain.cm,
            e_leak_mV=chain.pas_e,
            v_init_mV=self._v_init,
            t_stop_ms=float(t_stop),
            dt_ms=self.dt,
            sample_x_norm=sample_x_norm,
            I_inj_nA=iclamp.amp if iclamp else 0.0,
            inj_x_norm=inj_x_norm_combined,
            inj_extent_norm=inj_extent_norm,
            direct_solver=False,
            mechanism=mechanism,
            n_axial_override=n_axial_override,
            ecs_pad_um=ecs_pad_um_override,
        )
        with tempfile.TemporaryDirectory(prefix="fem_neuron_chain_") as tmp:
            result = run_fem(scenario, work_dir=Path(tmp))

        t_ms = result.t_s * 1e3
        for vec in self._vectors:
            if isinstance(vec._target, _RefT):
                vec._data = list(t_ms)
            elif isinstance(vec._target, _RefV):
                idx = next(
                    (i for i, r in enumerate(v_refs) if r is vec._target),
                    None,
                )
                if idx is None:
                    idx = int(min(range(len(sample_x_norm)),
                                  key=lambda i: abs(sample_x_norm[i] - vec._target.x)))
                vec._data = list(result.V_m_xt_V[idx, :] * 1e3)
        self.t = float(t_stop)

    def _continuerun_cell(self, t_stop: float):
        """Run a branched cell with explicit pt3d coordinates per section.

        Builds a `CellScenario` from the shim state and dispatches to
        `_validation.cell_compare.run_fem_cell`. M4 stage 3
        constraint: all sections must have the same diameter and the
        same single mechanism (pas or hh).
        """
        import numpy as np
        from fem_neuron.mesh.branched import SectionPath
        from fem_neuron._validation.cell_compare import (
            CellScenario, run_fem_cell,
        )

        # Branched cells: per-section `cm` flows through cgx as a
        # per-gamma_tag override (M&S myelinated axon: cm=0.04 µF/cm²;
        # soma+dendrites: cm=1.0). `Ra` is NOT used by cgx's KNP-EMI
        # solve — cgx derives intracellular axial conductance from
        # per-ion diffusivities via Nernst-Einstein, not a single
        # bulk Ra. So per-section Ra variation is silently a no-op
        # on the FEM side; NEURON-side comparison runs still honor
        # `sec.Ra` (NEURON's 1D-cable convention).
        ref = self._sections[0]

        # Decide between legacy single-mech dispatch (one IonicModel for
        # the whole membrane) and per-section dispatch (each section gets
        # its own IonicModel, scoped to its gamma_tag). We use legacy
        # whenever every section has the same mechanisms and values —
        # that's still the cheaper code path because it doesn't require
        # the mesher to emit per-section physical groups.
        # Same mechanisms with different parameters or cm need it too: the
        # whole-membrane path applies the first section's to all of them.
        def _params(sec):
            return (sec._mechanisms, sec.cm,
                    (sec._pas_g, sec._pas_e) if "pas" in sec._mechanisms else None,
                    sec._hh if "hh" in sec._mechanisms else None)
        all_uniform = all(_params(s) == _params(ref) for s in self._sections)
        # Drop sections too short to mesh and merge their geometric
        # extent into the kept ancestor's pt3d polyline. M&S 1996
        # has e.g. `leakyseal` with L=0.1 µm, which is well below
        # h_membrane (default 1.5 µm); gmsh either fails or produces
        # sliver tets at that scale. Skipping alone leaves 3D gaps;
        # merging extends the parent's polyline so geometry stays
        # continuous and the dropped section's children attach at
        # the parent's (extended) endpoint.
        from fem_neuron.config import config as _fem_config
        h_threshold_um = _fem_config.mesh.short_section_threshold_um
        dropped_set = {s for s in self._sections if s.L < h_threshold_um}
        kept_sections = [s for s in self._sections if s not in dropped_set]
        if not kept_sections:
            raise RuntimeError(
                f"All sections were below the {h_threshold_um}-µm mesh threshold; "
                "nothing to mesh."
            )

        def _kept_ancestor(s):
            cur = s._parent_section
            while cur is not None and cur in dropped_set:
                cur = cur._parent_section
            return cur

        # Build extended pt3d per kept section (originals + any dropped
        # descendants' terminal points). Sort dropped descendants by
        # parent_x so the resulting polyline traces in geometric order.
        extended_pt3d: dict[int, list[tuple[float, float, float, float]]] = {
            id(s): list(s._pt3d) for s in kept_sections
        }
        appended_to: dict[int, list[tuple[float, "_Section"]]] = {
            id(s): [] for s in kept_sections
        }
        for d in dropped_set:
            anc = _kept_ancestor(d)
            if anc is None or not d._pt3d:
                continue  # root or empty pt3d — nothing meaningful to merge
            appended_to[id(anc)].append((float(d._parent_x), d))
        for anc_id, items in appended_to.items():
            for _, d in sorted(items, key=lambda kv: kv[0]):
                extended_pt3d[anc_id].append(d._pt3d[-1])

        if dropped_set:
            import warnings
            sample = sorted(d.name for d in dropped_set)[:5]
            warnings.warn(
                f"{len(dropped_set)} sections with L < {h_threshold_um} µm "
                f"merged into parents (mesh resolution can't resolve them). "
                f"Their mechanisms are absorbed into the parent's domain. "
                f"Examples: {sample}{'…' if len(dropped_set) > 5 else ''}",
                stacklevel=2,
            )

        per_section_mechanisms: tuple = ()
        if all_uniform and len(ref._mechanisms) == 1:
            mech_name = next(iter(ref._mechanisms))
            if mech_name == "pas":
                mechanism = "passive"
            elif mech_name == "hh":
                # ``soma.insert("hh")`` always routes to the M6 codegen
                # translation of NEURON's bundled ``hh.mod`` so the FEM
                # side matches NEURON's exact gNa/gK/gL parameters and
                # USEION-default reversals (ena=50, ek=-77). cgx's
                # hand-written ``HodgkinHuxley`` class with its per-ion
                # leak split is still selectable by passing
                # ``mechanism="hh"`` directly to the validation runners.
                _warn_ignored_hh_params(self._sections)
                mechanism = "hh_generated"
            else:
                mechanism = "custom"
        else:
            # Heterogeneous (or multi-mech-per-section) → per-section path.
            # Only kept sections get an entry; dropped sections' mechs
            # were too geometrically small to represent in the FEM.
            mechanism = "custom"
            per_section_mechanisms = tuple(
                tuple(_build_multi_mech_class_list(
                    s, self._mech_registry, celsius=self.celsius,
                ))
                for s in kept_sections
            )

        # Build SectionPath list from kept sections' (extended) pt3d.
        # Optionally simplify each polyline to its first + last points
        # — drastically cuts segment count on real reconstructions
        # at the cost of curvature detail (config.mesh.simplify_pt3d_polyline).
        simplify_pt3d = _fem_config.mesh.simplify_pt3d_polyline
        match_area = _fem_config.bio.match_membrane_area
        section_paths = []
        membrane_areas_um2: list[float] = []   # NEURON's lateral areas
        meshed_pts: dict[int, np.ndarray] = {}
        for s in kept_sections:
            pt3d_list = extended_pt3d[id(s)]
            pts = np.asarray(
                [(p[0], p[1], p[2]) for p in pt3d_list], dtype=np.float64,
            )
            diams = np.asarray([p[3] for p in pt3d_list], dtype=np.float64)
            # Sections without explicit pt3d diameters fall back to
            # `sec.diam` for all points (matches NEURON's behavior when
            # pt3dadd wasn't called).
            if (diams <= 0).any() or len(diams) == 0:
                diams = np.full(len(pts), float(s.diam))
            seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            area = float(np.sum(np.pi * 0.5 * (diams[:-1] + diams[1:]) * seg_len))
            membrane_areas_um2.append(area)
            if simplify_pt3d and pts.shape[0] > 2:
                chord = float(np.linalg.norm(pts[-1] - pts[0]))
                ends = np.array([diams[0], diams[-1]])
                pts = np.stack([pts[0], pts[-1]])
                if match_area == "all" and s._parent_section is not None:
                    # Keep the section's axial resistance; its membrane is
                    # scaled to `area` separately. The equal-area chord is
                    # shorter and fatter: 35% less resistance for the
                    # median Hay cell1 section, 18% for M&S j7.
                    r_axial = float(np.sum(
                        seg_len / np.maximum(diams[:-1] * diams[1:], 1e-12)))
                    r_chord = chord / float(ends[0] * ends[1])
                    scale = np.sqrt(r_chord / r_axial) if r_axial > 0 else 1.0
                else:
                    # Scale the endpoint diameters so the chord frustum keeps
                    # the section's lateral membrane area. Endpoints alone
                    # shrank Hay cell1's contour-traced soma (diam 3.8 at both
                    # ends, 18 in the middle) from 1131 to ~280 µm².
                    chord_area = np.pi * chord * 0.5 * float(ends.sum())
                    scale = area / chord_area if chord_area > 0 else 1.0
                diams = ends * scale
            meshed_pts[id(s)] = pts
            section_paths.append(SectionPath(points_um=pts, diameters_um=diams))

        # Bridge close-disconnected ICS components when configured. For each
        # kept section with a parent, if its first pt3d is geometrically
        # within `disconnected_ics_max_bridge_um` of (but not touching)
        # the parent's pt3d at parent_x, synthesize a thin connector
        # SectionPath. Beyond the threshold, leave the gap and let the
        # mesher accept multi-component ICS (axial conduction is
        # under-counted across the gap, but the cell still meshes).
        bridge_threshold = _fem_config.mesh.disconnected_ics_max_bridge_um
        # Child section each bridge belongs to; the bridge's membrane gets
        # that section's mechanisms and cm.
        bridged_children: list = []
        if bridge_threshold > 0:
            n_bridged = 0
            for s in kept_sections:
                parent = s._parent_section
                if parent is None or parent in dropped_set:
                    continue
                if id(parent) not in meshed_pts or len(meshed_pts[id(s)]) == 0:
                    continue
                head_self = meshed_pts[id(s)][0]
                # Attachment point on the parent's polyline *as meshed*
                # (after simplify_pt3d_polyline), not its original pt3d.
                target_xyz = _polyline_point(meshed_pts[id(parent)], s._parent_x)
                gap = float(np.linalg.norm(target_xyz - head_self))
                # Skip if already touching (no bridge needed) or gap is
                # beyond the user's "consider this close" threshold.
                if gap < 1e-6 or gap > bridge_threshold:
                    continue
                d_bridge = min(float(parent.diam), float(s.diam))
                section_paths.append(SectionPath(
                    points_um=np.stack([target_xyz, head_self]),
                    diameters_um=np.array([d_bridge, d_bridge]),
                ))
                bridged_children.append(s)
                n_bridged += 1
            if n_bridged:
                print(
                    f"[fem_neuron.config.mesh] bridged {n_bridged} "
                    f"close-disconnected ICS pairs (threshold "
                    f"{bridge_threshold:g} µm)"
                )

        clearance = _fem_config.mesh.min_clearance_um
        if clearance > 0:
            from fem_neuron.mesh.clearance import separate_paths
            root = next(i for i, s in enumerate(kept_sections) if s._parent_section is None)
            section_paths, moves = separate_paths(section_paths, clearance, root)
            for i, s in enumerate(kept_sections):
                meshed_pts[id(s)] = np.asarray(section_paths[i].points_um)
            names = [s.name() for s in kept_sections] + [
                f"{s.name()} connector" for s in bridged_children]
            for i, j, dist in moves:
                print(f"[fem_neuron.config.mesh] bent {names[i]} {dist:.1f} µm "
                      f"away from {names[j]}")

        def profiles_along(profile) -> tuple:
            return tuple(
                None if s._parent_section is None or len(extended_pt3d[id(s)]) < 3
                else profile(
                    [q[:3] for q in extended_pt3d[id(s)]],
                    [q[3] if q[3] > 0 else float(s.diam) for q in extended_pt3d[id(s)]],
                    path.points_um, path.diameters_um)
                for s, path in zip(kept_sections, section_paths)
            ) + (None,) * len(bridged_children)

        axial_profiles: tuple = ()
        membrane_profiles: tuple = ()
        if simplify_pt3d:
            from fem_neuron.mesh.axial_profile import conductivity_profile, membrane_profile
            if _fem_config.bio.match_axial_profile:
                axial_profiles = profiles_along(conductivity_profile)
            if _fem_config.bio.match_membrane_profile and match_area == "all":
                membrane_profiles = profiles_along(membrane_profile)

        # IClamp positions: build per-IClamp specs (multi-IClamp support).
        # Each clamp carries (section, x, amp, delay, dur); we map each to
        # an iclamps entry consumed by cell_compare's IClamp loop.
        iclamps_specs = []
        for clmp in self._iclamps:
            sec = clmp._segment._section
            iclamps_specs.append({
                "I_inj_nA": float(clmp.amp),
                "section_idx": _iclamp_section_index(
                    clmp, kept_sections, verbose=True,
                ),
                "inj_position_um": _section_x_to_3d(sec, clmp._segment.x),
                "inj_radius_um": (
                    _fem_config.solver.iclamp_inj_radius_um
                    if _fem_config.solver.iclamp_inj_radius_um > 0
                    else max(2.0, sec.diam)
                ),
                "delay_ms": float(clmp.delay),
                "dur_ms": float(clmp.dur) if clmp.dur > 0 else float("inf"),
            })
        # Legacy single-IClamp scalar fields (used when iclamps_specs is
        # empty or has exactly one entry — the scenario builder still
        # populates them for backward compat with non-shim drivers).
        clamp = self._iclamps[0] if self._iclamps else None
        inj_xyz = (
            iclamps_specs[0]["inj_position_um"] if iclamps_specs else None
        )

        # Vector(_ref_v) → 3D positions
        v_refs = [v._target for v in self._vectors if isinstance(v._target, _RefV)]
        sample_xyz = []
        sample_sections = []
        for r in v_refs:
            sec = next(s for s in self._sections if id(s) == r.section_id)
            if id(sec) in meshed_pts:
                # Read on the section's own membrane, along its polyline as
                # meshed; nearest-membrane-anywhere put j7's soma(0.5) on
                # the hillock and Hay's 6.5 µm off.
                sample_xyz.append(_polyline_point(meshed_pts[id(sec)], r.x))
                sample_sections.append(kept_sections.index(sec))
            else:
                sample_xyz.append(_section_x_to_3d(sec, r.x))
                sample_sections.append(None)

        Rm_ohm_cm2 = 1.0 / ref._pas_g if ref._pas_g > 0 else float("inf")
        # Per-section cm in µF/cm². Aligned with kept_sections so the
        # downstream gamma_tag mapping (TAG_MEMBRANE_BASE + i) picks up
        # the right value per section. Empty when all sections share
        # ref.cm (cgx falls back to its single C_M Constant).
        tagged_sections = list(kept_sections) + bridged_children
        if per_section_mechanisms:
            per_section_mechanisms = per_section_mechanisms + tuple(
                per_section_mechanisms[kept_sections.index(c)] for c in bridged_children
            )
        per_section_cm: tuple[float, ...] = ()
        if any(abs(s.cm - ref.cm) > 1e-9 for s in tagged_sections):
            per_section_cm = tuple(float(s.cm) for s in tagged_sections)
        # Uniform-across-sections ion reversals (mV) from HOC's ASSIGNED
        # ena/ek/eca. Per-section heterogeneity isn't supported by the
        # current scalar plumbing — fall back to None when sections
        # disagree, which leaves cgx's Nernst-from-defaults behavior
        # intact.
        ena_mV = _uniform_ion_field(kept_sections, "na", "ena")
        ek_mV = _uniform_ion_field(kept_sections, "k", "ek")
        eca_mV = _uniform_ion_field(kept_sections, "ca", "eca")
        # Auto-pick thin sections for mesh refinement. Default threshold
        # is 0 (off); when set in config, sections with diam below the
        # threshold get the refined h_membrane.
        refined_thresh = float(_fem_config.mesh.refined_section_diam_threshold_um)
        if refined_thresh > 0:
            refined_indices = tuple(
                i for i, s in enumerate(kept_sections)
                if float(s.diam) < refined_thresh
            )
        else:
            refined_indices = ()
        scen = CellScenario(
            sections=section_paths,
            Ra_ohm_cm=ref.Ra,
            Rm_ohm_cm2=Rm_ohm_cm2,
            Cm_uF_cm2=ref.cm,
            e_leak_mV=ref._pas_e,
            v_init_mV=self._v_init,
            t_stop_ms=float(t_stop),
            dt_ms=self.dt,
            mechanism=mechanism,
            per_section_mechanisms=per_section_mechanisms,
            per_section_cm_uF_cm2=per_section_cm,
            I_inj_nA=clamp.amp if clamp else 0.0,
            inj_position_um=inj_xyz,
            # Use the IClamp's own section diameter — not the first
            # section's. M&S puts IClamp on soma(0.5); soma is ~23 µm
            # diameter, while the first section in HOC parse order is
            # often a thin dendrite (~1-2 µm). Using ref.diam here was
            # making the injection sphere tiny (35 µm³) and far too
            # focal — most current would be sunk locally and only a
            # trickle reached the rest of the soma membrane.
            inj_radius_um=(
                _fem_config.solver.iclamp_inj_radius_um
                if _fem_config.solver.iclamp_inj_radius_um > 0
                else (
                    max(2.0, clamp._segment._section.diam) if clamp else 2.0
                )
            ),
            iclamp_section_idx=(
                iclamps_specs[0]["section_idx"] if iclamps_specs else -1
            ),
            iclamp_delay_ms=(
                iclamps_specs[0]["delay_ms"] if iclamps_specs else 0.0
            ),
            iclamp_dur_ms=(
                iclamps_specs[0]["dur_ms"] if iclamps_specs else float("inf")
            ),
            iclamps=tuple(iclamps_specs),
            sample_positions_um=tuple(tuple(p) for p in sample_xyz) or (),
            sample_section_indices=tuple(sample_sections),
            membrane_areas_um2=tuple(
                (i, area) for i, (sec, area) in enumerate(zip(kept_sections, membrane_areas_um2))
                if match_area == "all"
                or (match_area == "soma" and sec._parent_section is None)
            ),
            axial_profiles=axial_profiles,
            membrane_profiles=membrane_profiles,
            probe_positions_um=tuple(self._v_e_probes_um),
            ena_mV=ena_mV,
            ek_mV=ek_mV,
            eca_mV=eca_mV,
            refined_section_indices=refined_indices,
            refined_h_membrane_um=float(_fem_config.mesh.refined_h_membrane_um),
            refined_grade_distance_um=float(_fem_config.mesh.refined_grade_distance_um),
        )
        # MPI-safe tempdir: rank 0 creates, broadcasts path. All ranks
        # then operate on the same shared filesystem path so the
        # branched mesher's collective XDMF write doesn't collide.
        # (Without this, each rank gets its own per-process tempdir
        # and dolfinx's MPI.COMM_WORLD-bound XDMFFile fails with
        # "Failed to create HDF5 file" on n>1.)
        try:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
            if comm.rank == 0:
                _tmp = tempfile.mkdtemp(prefix="fem_neuron_branched_")
            else:
                _tmp = None
            _tmp = comm.bcast(_tmp, root=0)
        except ImportError:
            _tmp = tempfile.mkdtemp(prefix="fem_neuron_branched_")
            comm = None
        try:
            result = run_fem_cell(scen, work_dir=Path(_tmp))
        finally:
            # Rank 0 cleans up; barrier ensures all ranks finish reading
            # before deletion.
            if comm is not None:
                comm.Barrier()
                if comm.rank == 0:
                    import shutil
                    shutil.rmtree(_tmp, ignore_errors=True)
            else:
                import shutil
                shutil.rmtree(_tmp, ignore_errors=True)

        t_ms = result.t_s * 1e3
        for vec in self._vectors:
            if isinstance(vec._target, _RefT):
                vec._data = list(t_ms)
            elif isinstance(vec._target, _RefV):
                idx = next(
                    (i for i, r in enumerate(v_refs) if r is vec._target),
                    None,
                )
                if idx is None or idx >= result.V_m_xt_V.shape[0]:
                    continue
                vec._data = list(result.V_m_xt_V[idx, :] * 1e3)
        # If the caller registered V_e probes (via record_v_e), stash the
        # snapped phi_e trace so the recorder's .read() can pick it up.
        v_e_xt_V = result.extra.get("V_e_probe_xt_V")
        if v_e_xt_V is not None:
            import numpy as _np
            self._last_v_e_xt_V = _np.asarray(v_e_xt_V)
            self._last_v_e_probes_actual_um = _np.asarray(
                result.extra.get("probe_positions_um_actual"),
            )
        # Stash per-step diagnostic state at sample_dofs for callers that
        # want to inspect codegen-mech gates and ASSIGNED currents.
        # Keyed by attribute name (``_na_m``, ``_ina``, ...). Available
        # via ``h._last_mech_state_xt`` after continuerun. Also stash
        # ICS/ECS concentrations at sample_dofs (mol/m³).
        self._last_mech_state_xt = dict(result.extra.get("mech_state_xt", {}))
        self._last_c_i_xt = result.extra.get("c_i_xt_mol_per_m3")
        self._last_c_e_xt = result.extra.get("c_e_xt_mol_per_m3")
        self._last_ion_names = result.extra.get("ion_names")
        # phi_i / phi_e at sample dofs per step (V). Lets analysis
        # decompose V_m = phi_i - phi_e to see if one of the two is
        # uniform while the other has structure.
        self._last_phi_i_xt = result.extra.get("phi_i_xt_V")
        self._last_phi_e_xt = result.extra.get("phi_e_xt_V")
        # End-of-run full-membrane V_m snapshot at every membrane DOF.
        self._last_membrane_v_m = result.extra.get("membrane_v_m_snapshot_V")
        self._last_membrane_xyz_um = result.extra.get("membrane_dof_xyz_um")
        self._last_membrane_tag = result.extra.get("membrane_dof_tag")
        self.t = float(t_stop)

    # --- everything else ---

    def __getattr__(self, name: str):
        raise NotImplementedError(
            f"fem_neuron.h.{name} is not yet implemented. "
            f"See PROJECT_PLAN.md for the planned API surface and milestones."
        )


# =============================================================================
# Import3d_* HOC compatibility (M4 stage 5)
# =============================================================================


class _Import3dSWCRead:
    """Mirrors HOC's `Import3d_SWC_read` — a two-phase importer:
    `.input(path)` parses the SWC file, `.instantiate(_)` builds connected
    `_Section`s and appends them to `h._sections` (so subsequent shim API
    calls see them).
    """

    def __init__(self, parent_h: "_HFacade"):
        self._parent_h = parent_h
        self._swc_path: str | None = None

    def input(self, path):
        """Phase 1: read the SWC file. Mirrors HOC's importer.input(path).

        We just record the path here; actual parsing happens at
        instantiate time so the user can chain .input → .instantiate
        like NEURON's flow.
        """
        self._swc_path = str(path)

    def instantiate(self, _target=None):
        """Phase 2: build connected `_Section` objects from the SWC file."""
        return self._instantiate(_target)

    def _instantiate(self, _target):
        if self._swc_path is None:
            raise RuntimeError(
                "Call importer.input(path) before instantiate()."
            )
        from fem_neuron.morphology import load_swc
        load_swc(self._swc_path)        # pushes sections into h._sections
        return None


class _Import3dGUI:
    """Mirrors HOC's `Import3d_GUI(importer, flag)` — a thin wrapper that
    forwards `.instantiate` to the underlying importer. Real NEURON's
    Import3d_GUI also draws a GUI; we ignore that.
    """

    def __init__(self, importer, parent_h: "_HFacade"):
        self._importer = importer
        self._parent_h = parent_h

    def instantiate(self, target=None):
        return self._importer._instantiate(target)


def _apply_builtin_mech_params(sec: "_Section", mech_name: str, params: dict) -> None:
    """Apply per-section parameter values for any inserted mechanism.

    HOC scripts set channel densities like ``g_pas = 0.0001`` or
    ``gnabar_na = 0.5`` per section. After parsing, ``params`` is a
    flat dict of {param_name: value (scalar) | per-segment list}.
    Non-uniform per-segment values (e.g. Hay 2011's distance-dependent
    Ih) are averaged over the section's segments.

    Built-ins (`pas`, `hh`) get their parameters stashed on
    section-level fields used by the legacy single-mech FEM dispatch
    paths. For codegen-emitted (custom) mechanisms, the parameter
    dict is stashed on `sec._mech_params[mech_name]` so
    `_build_multi_mech_class_list` can pass them through to the
    IonicModel constructor as kwargs (filtered to its actual
    signature so we don't trip over NMODL ASSIGNED/STATE entries
    that aren't constructor params).
    """
    if mech_name == "pas":
        if "g" in params:
            sec._pas_g = float(_scalar(params["g"]))
        if "e" in params:
            sec._pas_e = float(_scalar(params["e"]))
    elif mech_name == "hh":
        for key in ("gnabar", "gkbar", "gl", "el"):
            if key in params:
                sec._hh[key] = float(_scalar(params[key]))
    else:
        # Codegen-emitted mech: stash everything; constructor-kwarg
        # filtering happens at instantiation time.
        sec._mech_params[mech_name] = {
            k: _scalar(v) for k, v in params.items()
        }


def _iclamp_section_index(clamp, kept_sections: list, *, verbose: bool = False) -> int:
    """Return the IClamp's section index in `kept_sections`, or -1 if not found.

    Used by the Neumann IClamp dispatch to target the correct gamma_tag.
    Falls back to -1 (caller's centroid heuristic) when the IClamp's
    section was filtered out by the sub-mesh-section merge step — in
    that case the IClamp's section was merged into a parent, and the
    parent's gamma_tag is the right target. Today's implementation
    doesn't track that mapping, so we fall back to centroid (which finds
    the parent if it's geometrically close, fingers crossed).
    """
    if clamp is None:
        return -1
    sec = clamp._segment._section
    # Use identity comparison (i.e. `is`) since _Section relies on default
    # object identity for equality. `in` would do `==` which is also
    # identity for default-identity classes — but be explicit.
    for i, s in enumerate(kept_sections):
        if s is sec:
            if verbose:
                print(
                    f"[shim IClamp] section={sec.name!r} (id={id(sec):x}) "
                    f"→ kept_sections idx={i} (of {len(kept_sections)} kept), "
                    f"gamma_tag={100 + i}",
                    flush=True,
                )
            return i
    if verbose:
        print(
            f"[shim IClamp] section={sec.name!r} NOT in kept_sections "
            f"(was it dropped by sub-mesh-merge? L={sec.L} µm, "
            f"threshold tied to h_membrane). Falling back to centroid heuristic.",
            flush=True,
        )
    return -1


def _scalar(v) -> float:
    """If `v` is a list of per-segment values, return their mean (membrane
    tags are per section, so a section-level density that preserves the
    section's total conductance is the best single value); else float(v)."""
    if isinstance(v, (list, tuple)):
        return float(sum(v) / len(v)) if v else 0.0
    return float(v)


def _uniform_ion_field(sections, ion_name: str, field: str) -> float | None:
    """Return ``sections[i]._ions[ion_name][field]`` if every section that
    declares the ion agrees on the value. Returns None if absent everywhere
    or if sections disagree (heterogeneous reversals aren't on the
    scalar-plumbing path; cgx's Nernst fallback applies in that case).
    """
    seen = set()
    for sec in sections:
        ion = getattr(sec, "_ions", {}).get(ion_name)
        if not ion or field not in ion:
            continue
        try:
            seen.add(round(float(ion[field]), 6))
        except (TypeError, ValueError):
            continue
    if len(seen) == 1:
        return next(iter(seen))
    return None


def _build_multi_mech_class_list(
    sec: "_Section", registry, *, celsius: float | None = None,
) -> list[tuple[type, dict]]:
    """Build the (IonicModel-class, kwargs) list for cgx multi-mech dispatch.

    Built-in `pas` routes to PassiveLeak and `hh` to the bundled codegen class
    with the per-section parameters captured by `_apply_builtin_mech_params`;
    everything else is a codegen-emitted class from the registry, run
    with its `.mod`-file defaults (per-section param plumbing for
    custom mechs is the next M6.5 slice).

    ``celsius`` is the simulation's operating temperature (typically
    ``h.celsius``). Codegen-emitted channels accept it as a constructor
    kwarg; without this propagation they default to the NMODL/HH
    boilerplate value of 6.3 °C and silently run with the wrong
    Q10/tadj — at body temperature (37 °C) that's a ~15× kinetics
    error and ~3× conductance error in Na/K-style channels, enough to
    suppress AP firing entirely.
    """
    out: list[tuple[type, dict]] = []
    for mech_name in sorted(sec._mechanisms):
        if mech_name == "pas":
            from fem_neuron.mechanisms.passive import PassiveLeak
            out.append((PassiveLeak, {
                "g_leak": float(sec._pas_g) * 1e4,   # S/cm² → S/m²
                "e_leak": float(sec._pas_e) * 1e-3,  # mV → V
                "ion_name": "Cl",
            }))
        elif mech_name == "hh":
            # Same codegen translation of NEURON's hh.mod as the uniform path.
            from fem_neuron.mechanisms._generated.hh import HhGenerated
            from fem_neuron.config import config as _fc
            kw = {**sec._hh, "time_steps_ODE": 25}
            if celsius is not None:
                kw["celsius"] = float(celsius)
            if _fc.bio.reversal_source != "mechanism":
                kw["reversal_source"] = _fc.bio.reversal_source
            out.append((HhGenerated, kw))
        else:
            cls = registry.get(mech_name)
            if cls is None:  # pragma: no cover - insert() rejects unknowns
                raise RuntimeError(
                    f"sec.insert({mech_name!r}) succeeded but the registry "
                    f"no longer has the class — this should not happen."
                )
            # Per-section overrides from the HOC win over the global
            # default; ``h.celsius`` wins over the codegen template's
            # built-in 6.3°C. Filter at the end so NMODL ASSIGNED/STATE
            # entries (`m`, `minf`, `mtau`, …) get dropped before they
            # reach __init__.
            candidates = dict(sec._mech_params.get(mech_name, {}))
            if celsius is not None:
                candidates.setdefault("celsius", float(celsius))
            from fem_neuron.config import config as _fc
            if _fc.bio.reversal_source != "mechanism":
                candidates["reversal_source"] = _fc.bio.reversal_source
            candidates.setdefault("time_steps_ODE", 25)
            kwargs = _filter_to_init_kwargs(cls, candidates)
            out.append((cls, kwargs))
    return out


def _warn_ignored_hh_params(sections: list) -> None:
    """Uniform-membrane runs instantiate hh with hh.mod's defaults."""
    defaults = {"gnabar": 0.12, "gkbar": 0.036, "gl": 0.0003, "el": -54.3,
                "ena": 50.0, "ek": -77.0}
    custom = sorted({k for s in sections for k, v in s._hh.items()
                     if abs(v - defaults[k]) > 1e-9})
    if custom:
        import warnings
        warnings.warn(f"hh parameters {custom} are ignored when every section has only "
                      "hh; the FEM uses hh.mod's defaults.", stacklevel=3)


def _filter_to_init_kwargs(cls: type, candidates: dict) -> dict:
    """Return the subset of `candidates` that `cls.__init__` accepts."""
    import inspect
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):  # pragma: no cover
        return {}
    accepted = {
        name for name, param in sig.parameters.items()
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return {k: v for k, v in candidates.items() if k in accepted}


def _polyline_point(pts, x: float):
    """Point at normalized arc length ``x`` ∈ [0, 1] along polyline ``pts``."""
    import numpy as np
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] == 1:
        return pts[0]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if arc[-1] <= 0:
        return pts[0]
    return np.array([np.interp(x * arc[-1], arc, pts[:, k]) for k in range(3)])


def _section_x_to_3d(sec, x: float) -> tuple[float, float, float]:
    """Map a section-local normalized x ∈ [0,1] to a 3D position by
    interpolating the section's pt3d polyline.
    """
    import numpy as np
    if not sec._pt3d:
        raise ValueError(f"Section {sec.name!r} has no pt3d points.")
    pts = np.asarray([(p[0], p[1], p[2]) for p in sec._pt3d], dtype=np.float64)
    if pts.shape[0] == 1:
        return tuple(pts[0])
    deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(deltas)])
    L = arc[-1] if arc[-1] > 0 else 1.0
    target_arc = float(x) * L
    if target_arc <= 0:
        return tuple(pts[0])
    if target_arc >= L:
        return tuple(pts[-1])
    j = int(np.searchsorted(arc, target_arc))
    a = (target_arc - arc[j - 1]) / (arc[j] - arc[j - 1])
    p = (1 - a) * pts[j - 1] + a * pts[j]
    return tuple(p)


# =============================================================================
# Multi-section composition (M4 stage 2)
# =============================================================================


from dataclasses import dataclass


@dataclass
class LinearChain:
    """Result of composing a same-diameter linear chain of sections into a
    single equivalent cable.

    The chain is ordered root → leaf. Each section spans a contiguous slice
    of the combined cable; `to_global_x_norm(sec, x)` maps a section-local
    normalized x ∈ [0, 1] to the corresponding combined-cable x ∈ [0, 1].
    """
    sections: list                 # ordered root → leaf
    section_by_id: dict            # id(sec) → sec
    L_total: float                 # combined length (µm)
    diam: float                    # uniform diameter
    Ra: float
    cm: float
    pas_g: float
    pas_e: float
    mechanism: str                 # "pas" or "hh"
    cum_offset: list               # cum_offset[i] = sum of L of sections [0..i-1]

    def to_global_x_norm(self, sec, x_local: float) -> float:
        """Map (section, x in [0,1]) to combined-cable x_norm in [0,1]."""
        try:
            i = self.sections.index(sec)
        except ValueError:
            raise ValueError(f"Section {sec.name!r} is not part of this chain.")
        offset = self.cum_offset[i]
        return (offset + x_local * sec.L) / self.L_total


def _try_compose_linear_chain(sections: list) -> "LinearChain | None":
    """Try to compose `sections` as a linear chain of same-diameter sections.

    Returns a LinearChain on success, or None if the topology is not a
    linear chain or the sections aren't homogeneous in diameter / params.

    Linear chain criteria:
      - exactly one root (parent is None)
      - each non-root section is connected to its parent at parent_x = 1.0
        (proximal-of-child to distal-of-parent — NEURON's standard
        end-to-end attachment)
      - each section has at most one child in `sections`
    """
    roots = [s for s in sections if s._parent_section is None]
    if len(roots) != 1:
        return None
    # Build child map; reject if any section has >1 child within this set
    children: dict = {id(s): [] for s in sections}
    for s in sections:
        if s._parent_section is not None:
            if id(s._parent_section) not in children:
                return None     # parent not in our section set
            children[id(s._parent_section)].append(s)
    for s, kids in zip(sections, [children[id(s)] for s in sections]):
        if len(kids) > 1:
            return None         # branch — not linear
    # Walk the chain root → leaf
    ordered = []
    cur = roots[0]
    while cur is not None:
        ordered.append(cur)
        kids = children[id(cur)]
        if not kids:
            break
        nxt = kids[0]
        if nxt._parent_x != 1.0:
            return None  # non-end-to-end attachment — defer to stage 3
        cur = nxt
    if len(ordered) != len(sections):
        return None  # disconnected sections

    # Homogeneity checks (M4 stage 2 limitations)
    ref = ordered[0]
    for s in ordered[1:]:
        if not (
            abs(s.diam - ref.diam) < 1e-9
            and abs(s.Ra - ref.Ra) < 1e-9
            and abs(s.cm - ref.cm) < 1e-9
            and abs(s._pas_g - ref._pas_g) < 1e-9
            and abs(s._pas_e - ref._pas_e) < 1e-9
            and s._mechanisms == ref._mechanisms
        ):
            return None  # heterogeneous chain — needs stage 3+

    if len(ref._mechanisms) != 1:
        return None  # multi-mechanism — defer
    mechanism = next(iter(ref._mechanisms))
    if mechanism not in ("pas", "hh"):
        return None

    L_total = sum(s.L for s in ordered)
    cum_offset = [0.0]
    for s in ordered[:-1]:
        cum_offset.append(cum_offset[-1] + s.L)

    return LinearChain(
        sections=ordered,
        section_by_id={id(s): s for s in ordered},
        L_total=L_total,
        diam=ref.diam,
        Ra=ref.Ra,
        cm=ref.cm,
        pas_g=ref._pas_g,
        pas_e=ref._pas_e,
        mechanism=mechanism,
        cum_offset=cum_offset,
    )


h = _HFacade()
