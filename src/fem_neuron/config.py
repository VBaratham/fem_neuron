"""User-tunable modeling decisions for ``fem_neuron``.

The framework is documented in ``docs/configuration.md``. In short:
``fem_neuron.config`` is a singleton with nested dataclass children
(``mesh``, ``codegen``, ``solver``, ``bio``, ``compare``). Set option
attributes before building the model; the mesher / solver / codegen
read from the singleton at the moment they need each value, so changes
take effect even after ``from fem_neuron import h``.

Example::

    from fem_neuron import h, config
    config.mesh.primitive_shape = "polygonal_prism"
    config.mesh.cross_section_n = 12
    config.mesh.disconnected_ics_max_bridge_um = 1.0

    soma = h.Section(name="soma")
    soma.insert("hh")
    h.run()

The dataclasses below are the single source of truth for configurable
options — each field carries a help string in the parent class's
``_HELP`` table and (where applicable) a tuple of allowed values in
``_CHOICES``. Both are consumed by ``show_options()`` and by the
``tools/gen_config_doc.py`` script that regenerates the option
catalog in ``docs/configuration.md``.

If you add a new option here, also:
  1. Add an entry to ``_HELP`` describing what it does.
  2. If the option takes a finite enumerated set, add it to ``_CHOICES``.
  3. Wire the consuming call site to read it from ``config``.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, ClassVar


# Bumped when the option set changes in a way that could break existing
# scripts (renamed option, changed default semantics, removed option).
# Snapshots embed this so a downstream tool can detect mismatch.
CONFIG_API_VERSION = 1


class _OptionGroup:
    """Mixin: typo-guard + valid-value enforcement on attribute set.

    Subclasses are dataclasses; they declare fields normally and (optionally)
    populate the class-level ``_CHOICES`` and ``_HELP`` tables.
    """

    _CHOICES: ClassVar[dict[str, tuple[Any, ...]]] = {}
    _HELP: ClassVar[dict[str, str]] = {}

    def __setattr__(self, name: str, value: Any) -> None:
        # Allow private attribute writes (dataclass machinery uses these).
        if not name.startswith("_"):
            valid = {f.name for f in fields(self)}
            if name not in valid:
                raise AttributeError(
                    f"{type(self).__name__} has no option {name!r}. "
                    f"Available: {sorted(valid)}"
                )
            choices = self._CHOICES.get(name)
            if choices is not None and value not in choices:
                raise ValueError(
                    f"{type(self).__name__}.{name} must be one of {choices}; "
                    f"got {value!r}"
                )
        super().__setattr__(name, value)


@dataclass
class MeshConfig(_OptionGroup):
    """Geometry / mesher options. See ``docs/configuration.md`` §A."""

    primitive_shape: str = "cylinder_cone"
    cross_section_n: int = 12
    short_section_threshold_um: float = 1.5
    short_section_handling: str = "merge_into_parent"
    disconnected_ics_max_bridge_um: float = 0.0
    simplify_pt3d_polyline: bool = False
    h_membrane_um: float = 1.5
    h_outer_um: float = 80.0
    grade_distance_um: float | None = None
    ecs_pad_um: float = 200.0
    # Per-section refinement: sections with diam below this threshold get
    # a finer h_membrane (``refined_h_membrane_um``) instead of the
    # global ``h_membrane_um``. 0.0 = disabled (default; uniform h).
    # Used to recover NEURON-cable-equivalent axial impedance on thin
    # axon hillock / initial-segment sections (M&S j7 iseg has diam=0.79
    # µm vs the global 1.5 µm; pas-only diagnostic shows the FEM cable
    # gradient is 40% of NEURON's because the thin-tube ICS isn't
    # geometrically resolved).
    refined_section_diam_threshold_um: float = 0.0
    refined_h_membrane_um: float = 0.3
    refined_grade_distance_um: float = 5.0

    _CHOICES: ClassVar = {
        "primitive_shape": (
            "cylinder_cone",
            "polygonal_prism",
            "swept_polygonal_prism",
        ),
        "short_section_handling": (
            "merge_into_parent",
            "drop_and_warn",
            "refine_local",
        ),
    }
    _HELP: ClassVar = {
        "primitive_shape": (
            "Geometric primitive used to extrude each section. "
            "'cylinder_cone' uses gmsh.occ.addCylinder/addCone (smooth "
            "lateral surface, but periodic-parameterization failures on "
            "dense reconstructions). 'polygonal_prism' replaces those "
            "with regular N-gon prisms (all-flat surfaces, ~1% area "
            "error at N=12, gmsh-robust). 'swept_polygonal_prism' "
            "additionally sweeps the polygon along each section's pt3d "
            "polyline."
        ),
        "cross_section_n": (
            "Number of sides on the polygonal cross-section when "
            "primitive_shape is a 'polygonal_*' variant. Higher = "
            "smoother surface, lower area error, more elements."
        ),
        "short_section_threshold_um": (
            "Sections with L below this length are handled per "
            "'short_section_handling'. Default tied to h_membrane_um "
            "(below which the mesher can't resolve the section)."
        ),
        "short_section_handling": (
            "What to do with sections shorter than "
            "short_section_threshold_um. 'merge_into_parent' appends "
            "the section's terminal pt3d to the kept ancestor's "
            "polyline (today's default; right for placeholder sections). "
            "'drop_and_warn' eliminates without merge (can leave "
            "orphans). 'refine_local' uses a finer h locally so the "
            "section IS mesh-able (justified for signal-relevant "
            "sub-µm features like nodes-of-Ranvier)."
        ),
        "disconnected_ics_max_bridge_um": (
            "When gmsh fuse leaves multiple ICS components and two "
            "topologically-`connect`ed sections have endpoints within "
            "this distance, insert a thin bridge cone. 0.0 disables "
            "bridging (today's default; multi-component ICS is "
            "accepted but axial conduction undercounts across gaps)."
        ),
        "simplify_pt3d_polyline": (
            "When True, each section's pt3d polyline is reduced to "
            "just first + last points before meshing — one prism "
            "segment per section instead of N. Loses curvature detail "
            "in curved dendrites but cuts segment count by ~10-20× on "
            "real reconstructions, enabling polygonal_prism on real "
            "cells (M&S j7) within practical wall clock. Use when "
            "shape detail matters less than V_m / V_e fidelity."
        ),
        "h_membrane_um": (
            "Target tetrahedron edge length near the membrane (gmsh "
            "Distance+Threshold size field, SizeMin)."
        ),
        "h_outer_um": (
            "Target tetrahedron edge length in the bulk ECS far from "
            "the cell (gmsh size field, SizeMax)."
        ),
        "grade_distance_um": (
            "Width of the transition zone between h_membrane_um and "
            "h_outer_um. None = use ecs_pad_um."
        ),
        "ecs_pad_um": (
            "ECS bounding-box padding beyond the cell's bounding box. "
            "Larger = better far-field V_e accuracy + more elements."
        ),
        "refined_section_diam_threshold_um": (
            "Diameter (µm) below which a section is auto-classified as "
            "'thin' and gets the refined mesh size. 0.0 disables (uniform "
            "h_membrane everywhere)."
        ),
        "refined_h_membrane_um": (
            "Target tet edge length near the membrane of thin sections "
            "selected by ``refined_section_diam_threshold_um``."
        ),
        "refined_grade_distance_um": (
            "Distance (µm) over which the refined h grades back up to "
            "``h_membrane_um``. After this distance the global threshold "
            "field takes over."
        ),
    }


@dataclass
class CodegenConfig(_OptionGroup):
    """NMODL codegen options. See ``docs/configuration.md`` §D."""

    verbatim_handling: str = "raise"
    derivative_method_default: str = "forward_euler"
    nonspecific_carrier_ion: str = "Cl"
    channel_registration_order: str = "alphabetical"

    _CHOICES: ClassVar = {
        "verbatim_handling": ("raise", "warn_skip"),
        "derivative_method_default": ("forward_euler", "backward_euler"),
        "channel_registration_order": ("alphabetical", "topological"),
    }
    _HELP: ClassVar = {
        "verbatim_handling": (
            "What to do when an NMODL source contains a VERBATIM C "
            "block. 'raise' fails codegen with a clear error pointing "
            "at the file/line (today's default). 'warn_skip' emits the "
            "IonicModel as if the VERBATIM weren't there (the channel "
            "runs without whatever the C did — silently wrong)."
        ),
        "derivative_method_default": (
            "Fallback ODE integrator when Sympy can't reduce a "
            "DERIVATIVE block to closed-form Rush-Larsen. "
            "'forward_euler' is conditionally stable, fine at typical "
            "dt=0.025 ms. 'backward_euler' is unconditionally stable, "
            "~2× more expensive (not yet implemented)."
        ),
        "nonspecific_carrier_ion": (
            "Ion through which NMODL NONSPECIFIC_CURRENT (e.g. "
            "hh.mod's `il`) is routed in our KNP-EMI form. Default Cl "
            "since Cl has no voltage-gated current in HH."
        ),
        "channel_registration_order": (
            "Order in which IonicModels' update_gating_variables runs. "
            "Matters for cross-mech ion plumbing (ca → cad → kca). "
            "'alphabetical' = today's default (brittle). 'topological' "
            "would use USEION READ/WRITE dependencies (not yet "
            "implemented)."
        ),
    }


@dataclass
class SolverConfig(_OptionGroup):
    """Numerics options. See ``docs/configuration.md`` §C."""

    ksp_rtol: float = 1e-8
    time_steps_ode: int = 25
    direct_solver: bool = False
    reassemble_lhs_every: int = 1
    reuse_lhs_matrix: bool = False
    ksp_nonzero_initial_guess: bool = True
    iclamp_method: str = "bulk_source"
    iclamp_inj_radius_um: float = 0.0  # 0 = use shim's `max(2, sec.diam)` heuristic
    picard_max_iters: int = 0  # 0 = off (legacy operator splitting)
    picard_tol_mV: float = 0.1
    cn_half_step: bool = False
    cn_implicit_g: bool = False
    partial_trace_every_steps: int = 0  # 0 = off; N>0 flushes every N steps

    _CHOICES: ClassVar = {
        "iclamp_method": ("bulk_source", "neumann"),
    }

    _HELP: ClassVar = {
        "ksp_rtol": (
            "Linear-solve relative tolerance for the FEM step. 1e-8 is "
            "the documented floor for KNP-EMI (relaxing to 1e-7 "
            "produces V_m drift > 70 mV)."
        ),
        "time_steps_ode": (
            "Number of ODE substeps per FEM step in the gating-variable "
            "update. Matches cgx HodgkinHuxley default (25)."
        ),
        "direct_solver": (
            "Use MUMPS direct solver instead of preconditioned GMRES. "
            "Hardcoded True in older M1 demos; use only for tiny "
            "problems (scales as O(n^1.5))."
        ),
        "reassemble_lhs_every": (
            "Reassemble the LHS block matrix every N steps. cgx's "
            "bilinear form has time-varying coefficients (Nernst-Planck "
            "flux uses c_prev) but concentrations evolve slowly vs dt "
            "for typical scenarios — N>1 amortizes assembly cost. HH "
            "gating affects only the RHS, so this is safe for HH-only "
            "runs. 1 (default) = reassemble every step."
        ),
        "reuse_lhs_matrix": (
            "Reuse the step-1 LHS forever (== reassemble_lhs_every=∞). "
            "Right for passive cables; risky once concentrations drift. "
            "False (default) honors reassemble_lhs_every."
        ),
        "ksp_nonzero_initial_guess": (
            "KSP warm-start — feed previous step's solution as initial "
            "guess to the next step's KSP solve. Drops iterations "
            "dramatically once the solution stabilizes. True (default) "
            "matches cgx default."
        ),
        "iclamp_method": (
            "How IClamp current is injected into the FEM solve. "
            "'bulk_source' (default) sets ``problem.f_phi_i`` to a "
            "volumetric source in a small ICS region near the "
            "IClamp's 3D position — gives a localised phi_e gradient, "
            "so FEM V_e tracks NEURON's LSA. The historical iterative-"
            "solver convergence failure of bulk_source at >30 sections "
            "(KSP rtol = 1e-8 stop kicking in before the source signal "
            "is resolved) is sidestepped by ``direct_solver=True``, "
            "which is the default for cells with >10 sections. "
            "'neumann' applies the current as a Neumann flux on the "
            "entire ``gamma_tag`` membrane, which smears phi_e for "
            "single-section cells but is well-conditioned at any scale."
        ),
        "iclamp_inj_radius_um": (
            "Injection sphere radius (µm) for the bulk_source IClamp. "
            "0 = use the shim's heuristic ``max(2.0, sec.diam)``. "
            "Set explicitly to control how spatially focal the "
            "injection is. Ignored for neumann (which integrates "
            "over the whole gamma_tag's facets)."
        ),
        "picard_max_iters": (
            "Picard fixed-point iterations per FEM dt step. The default "
            "(0) uses cgx's legacy operator splitting where gates are "
            "updated from V_n then the PDE solves for V_{n+1}, leaving "
            "a 1-step lag that drives dt-frequency ringing on stiff HH "
            "dynamics (see docs/results.md 2026-05-02). Setting >=1 "
            "wraps each step in a loop that snapshots the gate state, "
            "updates gates from the latest V_{n+1} estimate, "
            "re-assembles, and re-solves until V_{n+1} stops changing "
            "by more than ``picard_tol_mV``. Cost: ~1.5-3x per step "
            "depending on convergence. Recommended values: 3-5 for "
            "branched cells with HH-style firing."
        ),
        "picard_tol_mV": (
            "Convergence threshold for Picard iteration: max |V_new - "
            "V_old_iter| across all membrane DOFs, in mV. Lower = "
            "more iterations. 0.1 mV is a tight default for HH APs "
            "(amplitude ~120 mV, so 0.1/120 ≈ 0.1% relative)."
        ),
        "cn_half_step": (
            "Crank-Nicolson half-step time integration. When True, "
            "each FEM step is split into two dt/2 PDE solves with a "
            "full-dt gate update at the midpoint, eliminating "
            "operator-split lag and giving O(dt^2) accuracy (matches "
            "NEURON's scheme). Mutually exclusive with picard_max_iters "
            "(if both set, CN-half-step takes precedence). Cost: 2 "
            "LHS reassemblies + 2 KSP solves per step (~2x wall vs "
            "legacy implicit-Euler)."
        ),
        "cn_implicit_g": (
            "Linearized-implicit channel-conductance term on the LHS, "
            "matching NEURON's CN scheme. When True, V-gated channel "
            "conductances `g(gates)` from each model's "
            "`_eval_g_for_ion` method are placed on the bilinear "
            "form's diagonal at membrane DOFs as `dt*g*V_{n+1}`. The "
            "resulting linear system 'knows' how channel currents "
            "respond to V at the AP threshold, bounding rapid V "
            "transients that explicit-on-V_n treatment can't. Pairs "
            "naturally with cn_half_step but works alone too. Cost: "
            "small — one extra term per membrane DOF in the LHS "
            "matrix; KSP convergence may need MUMPS direct solver "
            "at peak conductance values."
        ),
        "partial_trace_every_steps": (
            "Flush a partial trace npz every N FEM steps. 0 = off "
            "(traces only written at end of run). Useful for long "
            "Picard runs where you want to peek at the V_m shape "
            "mid-simulation. Output goes to the recorder's working "
            "directory as ``trace_fem_partial.npz`` and is "
            "overwritten on each flush."
        ),
    }


@dataclass
class BioConfig(_OptionGroup):
    """Biophysics modeling-philosophy options. See ``docs/configuration.md`` §B."""

    # Multiplier applied to ALL ion diffusion coefficients (D_Na, D_K,
    # D_Cl) right after problem construction. cgx ships textbook free-
    # water D values (D_K=1.96e-9 m²/s etc.), which give ICS σ_i ≈ 1
    # S/m. Real cytoplasm has effective D ~0.4-0.6× free water due to
    # macromolecular crowding and tortuosity (Kushmerick & Podolsky
    # 1969; Mastro et al. 1984). NEURON's empirical Ra=150 Ω·cm
    # corresponds to σ_i = 0.667 S/m → setting this to ~0.65 matches
    # NEURON's effective axial impedance. Default 1.0 = leave cgx D's
    # untouched.
    axial_conductivity_scale: float = 1.0

    _CHOICES: ClassVar = {}
    _HELP: ClassVar = {
        "axial_conductivity_scale": (
            "Multiplier on all ion diffusion coefficients (D_Na, D_K, "
            "D_Cl). Reducing scales σ_i down; ~0.65 matches NEURON's "
            "Ra=150 Ω·cm. Also slows ionic mass transport — for short "
            "simulations (M&S 40 ms diagnostics) this is fine; for "
            "long ion-homeostasis runs keep at 1.0."
        ),
    }


@dataclass
class CompareConfig(_OptionGroup):
    """NEURON-side comparison settings. See ``docs/configuration.md`` §E."""

    override_neuron_hh_reversals: bool = True
    neuron_hh_ena_mV: float = 64.0
    neuron_hh_ek_mV: float = -90.0

    _HELP: ClassVar = {
        "override_neuron_hh_reversals": (
            "When True, validation drivers override seg.ena/seg.ek on "
            "NEURON-side HH sims to match cgx's Nernst values "
            "(apples-to-apples AP shape). False uses NEURON defaults."
        ),
        "neuron_hh_ena_mV": "Override value for seg.ena (mV) when override_neuron_hh_reversals.",
        "neuron_hh_ek_mV": "Override value for seg.ek (mV) when override_neuron_hh_reversals.",
    }


@dataclass
class Config(_OptionGroup):
    """Top-level configuration namespace. Singleton at ``fem_neuron.config``."""

    api_version: int = CONFIG_API_VERSION
    mesh: MeshConfig = field(default_factory=MeshConfig)
    codegen: CodegenConfig = field(default_factory=CodegenConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    bio: BioConfig = field(default_factory=BioConfig)
    compare: CompareConfig = field(default_factory=CompareConfig)

    _HELP: ClassVar = {
        "api_version": (
            "Pin option semantics. Bumped when option names change "
            "or default-value semantics shift. Snapshots embed this."
        ),
        "mesh": "Geometry / mesher options.",
        "codegen": "NMODL codegen options.",
        "solver": "Numerics options.",
        "bio": "Biophysics modeling-philosophy options.",
        "compare": "NEURON-side comparison settings.",
    }

    def reset(self) -> None:
        """Restore all options to defaults. Useful between test cases."""
        cls = type(self)
        for f in fields(self):
            if f.name == "api_version":
                continue
            sub_cls = type(getattr(self, f.name))
            setattr(self, f.name, sub_cls())

    @contextmanager
    def override(self, overrides: dict | None):
        """Temporarily apply nested config overrides; restore on exit.

        ``overrides`` is a ``{group: {field: value}}`` dict, e.g.
        ``{"solver": {"direct_solver": True, "reuse_lhs_matrix": True}}``.
        ``None`` or ``{}`` is a no-op. Per-field ``__setattr__`` validation
        on the option groups still applies.

        Usage::

            with fem_neuron.config.override({"solver": {"direct_solver": True}}):
                run_simulation(...)
        """
        if not overrides:
            yield self
            return
        saved: dict[str, dict[str, Any]] = {}
        try:
            for group, entries in overrides.items():
                sub = getattr(self, group)
                saved[group] = {k: getattr(sub, k) for k in entries}
                for k, v in entries.items():
                    setattr(sub, k, v)
            yield self
        finally:
            for group, entries in saved.items():
                sub = getattr(self, group)
                for k, v in entries.items():
                    setattr(sub, k, v)

    def snapshot(self) -> dict:
        """Return a JSON-able dict capturing the full current config plus
        run metadata. Designed to be embedded in result objects' ``extra``
        dict and/or written as a sidecar next to artifact files for
        reproducibility.
        """
        from fem_neuron import __version__ as _fn_version

        return {
            "fem_neuron_version": _fn_version,
            "config_api_version": self.api_version,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "config": _config_to_plain(self),
        }

    def show_options(self, *, file=None) -> None:
        """Print every option, current value, and one-line help.

        Discoverability helper — meant to be called interactively from
        a Python prompt or notebook so the user can see what's tunable.
        """
        import sys
        out = file if file is not None else sys.stdout
        print(f"fem_neuron.config (api_version={self.api_version})", file=out)
        for f in fields(self):
            if f.name == "api_version":
                continue
            sub = getattr(self, f.name)
            sub_help = type(self)._HELP.get(f.name, "")
            print(f"\n[{f.name}] — {sub_help}", file=out)
            for sf in fields(sub):
                val = getattr(sub, sf.name)
                hlp = type(sub)._HELP.get(sf.name, "")
                choices = type(sub)._CHOICES.get(sf.name)
                line = f"  {sf.name} = {val!r}"
                if choices is not None:
                    line += f"  choices: {choices}"
                if hlp:
                    line += f"\n      {hlp}"
                print(line, file=out)


def _config_to_plain(cfg: Config) -> dict:
    """Recursive asdict that handles our nested option groups."""
    out = {}
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        if hasattr(v, "__dataclass_fields__"):
            out[f.name] = _config_to_plain(v)
        else:
            out[f.name] = v
    return out


# The singleton. Importing `fem_neuron.config` returns this object; users
# mutate its sub-namespaces directly. We intentionally do NOT freeze it —
# callers expect to set options after import.
config = Config()


__all__ = [
    "config",
    "Config",
    "MeshConfig",
    "CodegenConfig",
    "SolverConfig",
    "BioConfig",
    "CompareConfig",
    "CONFIG_API_VERSION",
]
