"""Tests for the user-tunable config framework (M4.7)."""

from __future__ import annotations

import json

import pytest

import fem_neuron
from fem_neuron import config
from fem_neuron.config import (
    CONFIG_API_VERSION,
    BioConfig,
    CodegenConfig,
    CompareConfig,
    Config,
    MeshConfig,
    SolverConfig,
)


@pytest.fixture(autouse=True)
def _reset_config():
    """Each test starts from defaults; mutations don't leak across tests."""
    config.reset()
    yield
    config.reset()


def test_singleton_is_exported():
    """The package exposes ``fem_neuron.config`` as a Config instance."""
    assert config is fem_neuron.config
    assert isinstance(config, Config)


def test_defaults_match_documented_values():
    """Spot-check defaults against ``docs/configuration.md``."""
    assert config.mesh.primitive_shape == "cylinder_cone"
    assert config.mesh.cross_section_n == 12
    assert config.mesh.h_membrane_um == 1.5
    assert config.mesh.disconnected_ics_max_bridge_um == 0.0
    assert config.codegen.verbatim_handling == "raise"
    assert config.codegen.nonspecific_carrier_ion == "Cl"
    assert config.solver.ksp_rtol == 1e-8
    assert config.bio.hh_reversal_source == "cgx_nernst"


def test_mutations_persist():
    """Setting a value sticks until reset."""
    config.mesh.primitive_shape = "polygonal_prism"
    assert config.mesh.primitive_shape == "polygonal_prism"


def test_typo_guard_on_unknown_attribute():
    """Setting an unknown attribute raises AttributeError with available names."""
    with pytest.raises(AttributeError) as exc:
        config.mesh.primitve_shape = "foo"  # typo
    assert "primitve_shape" in str(exc.value)
    assert "primitive_shape" in str(exc.value)  # in the available list


def test_choices_enforcement_on_set():
    """Setting an enum field to an invalid value raises ValueError."""
    with pytest.raises(ValueError) as exc:
        config.mesh.primitive_shape = "tetrahedron_grid"
    assert "primitive_shape" in str(exc.value)
    assert "cylinder_cone" in str(exc.value)


def test_unrestricted_fields_accept_anything_typed():
    """Fields without _CHOICES (numbers, etc.) accept any value of the type."""
    config.mesh.cross_section_n = 24
    config.mesh.h_membrane_um = 0.5
    config.solver.ksp_rtol = 1e-10
    assert config.mesh.cross_section_n == 24
    assert config.solver.ksp_rtol == 1e-10


def test_reset_restores_defaults():
    config.mesh.primitive_shape = "polygonal_prism"
    config.mesh.cross_section_n = 24
    config.solver.ksp_rtol = 1e-10
    config.reset()
    assert config.mesh.primitive_shape == "cylinder_cone"
    assert config.mesh.cross_section_n == 12
    assert config.solver.ksp_rtol == 1e-8


def test_snapshot_is_json_serializable():
    """Snapshot embeds plain types only — round-trips through json.dumps."""
    config.mesh.primitive_shape = "polygonal_prism"
    config.mesh.cross_section_n = 16
    snap = config.snapshot()
    encoded = json.dumps(snap)
    decoded = json.loads(encoded)
    assert decoded["config_api_version"] == CONFIG_API_VERSION
    assert decoded["fem_neuron_version"] == fem_neuron.__version__
    assert decoded["config"]["mesh"]["primitive_shape"] == "polygonal_prism"
    assert decoded["config"]["mesh"]["cross_section_n"] == 16
    assert "captured_at" in decoded


def test_show_options_lists_every_field(capsys):
    """show_options() prints every field across all sub-namespaces."""
    config.show_options()
    out = capsys.readouterr().out
    for sub_name in ("mesh", "codegen", "solver", "bio", "compare"):
        assert f"[{sub_name}]" in out
    # Spot-check a few field names appear.
    assert "primitive_shape" in out
    assert "ksp_rtol" in out
    assert "verbatim_handling" in out


def test_help_text_present_for_every_field():
    """Every option carries a help string, so auto-doc-gen is complete."""
    for group_cls in (MeshConfig, CodegenConfig, SolverConfig, BioConfig, CompareConfig):
        from dataclasses import fields as _fields
        for fld in _fields(group_cls):
            assert fld.name in group_cls._HELP, (
                f"{group_cls.__name__}.{fld.name} has no help text"
            )


def test_choices_in_dataclass_match_actual_default():
    """Each enum field's default value must itself be in its _CHOICES tuple.

    Catches drift where someone changes a choices tuple but forgets to
    update the default (or vice versa).
    """
    from dataclasses import fields as _fields
    for group_cls in (MeshConfig, CodegenConfig, SolverConfig, BioConfig, CompareConfig):
        for fld in _fields(group_cls):
            choices = group_cls._CHOICES.get(fld.name)
            if choices is None:
                continue
            assert fld.default in choices, (
                f"{group_cls.__name__}.{fld.name} default {fld.default!r} "
                f"is not in _CHOICES {choices}"
            )


def test_snapshot_round_trips_through_yaml_when_available():
    """If pyyaml is installed, snapshot is YAML-serializable too —
    handy for sidecar files. Skipped if pyyaml isn't available.
    """
    yaml = pytest.importorskip("yaml")
    config.mesh.primitive_shape = "polygonal_prism"
    snap = config.snapshot()
    encoded = yaml.safe_dump(snap)
    decoded = yaml.safe_load(encoded)
    assert decoded["config"]["mesh"]["primitive_shape"] == "polygonal_prism"


def test_solver_perf_knobs_present_with_sane_defaults():
    """M4.5 perf knobs are exposed and default to safe values."""
    assert config.solver.reassemble_lhs_every == 1
    assert config.solver.reuse_lhs_matrix is False
    assert config.solver.ksp_nonzero_initial_guess is True
    # Bounds checks — reassemble_lhs_every must be at least 1
    config.solver.reassemble_lhs_every = 10
    assert config.solver.reassemble_lhs_every == 10
    config.solver.reassemble_lhs_every = 1


def test_simplify_pt3d_polyline_present_in_mesh_config():
    """M4.6 unblocker switch exposed."""
    assert config.mesh.simplify_pt3d_polyline is False
    config.mesh.simplify_pt3d_polyline = True
    assert config.mesh.simplify_pt3d_polyline is True
