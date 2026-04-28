"""Regenerate the config-options table in ``docs/configuration.md``.

The dataclasses in ``fem_neuron.config`` are the single source of truth
for option names, defaults, choices, and help text. Run this script
whenever you add or change an option:

    python -u tools/gen_config_doc.py

It rewrites the section between the markers
``<!-- BEGIN AUTO-GENERATED OPTION TABLE -->`` and
``<!-- END AUTO-GENERATED OPTION TABLE -->`` in
``docs/configuration.md``. Everything outside the markers is preserved.

Address of meta-question #3 from configuration.md: the dataclass field
annotations + the ``_HELP`` / ``_CHOICES`` class-level tables are the
canonical source. The narrative prose in configuration.md (rationale,
trade-offs, alternatives we considered but didn't expose) stays
hand-written; only the option *table* is auto-generated.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import sys
import textwrap


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from fem_neuron.config import (  # noqa: E402
    BioConfig,
    CodegenConfig,
    CompareConfig,
    Config,
    MeshConfig,
    SolverConfig,
)


CATEGORY_TITLES = {
    "mesh":    "A. Geometry / mesher",
    "bio":     "B. Biophysics",
    "solver":  "C. Numerics",
    "codegen": "D. Codegen / NMODL",
    "compare": "E. NEURON-side comparison",
}


def _format_default(value) -> str:
    if value is None:
        return "`None`"
    if isinstance(value, str):
        return f"`{value!r}`"
    return f"`{value!r}`"


def _format_choices(choices) -> str:
    if choices is None:
        return ""
    parts = ", ".join(f"`{c!r}`" for c in choices)
    return f"choices: {parts}"


def _render_group(group_name: str, group_cls: type) -> str:
    """Markdown section for one option group."""
    title = CATEGORY_TITLES.get(group_name, group_name)
    lines = [f"### {title} (`config.{group_name}`)", ""]
    lines.append("| Option | Type | Default | Choices | Description |")
    lines.append("|---|---|---|---|---|")
    for fld in fields(group_cls):
        type_str = (
            getattr(fld.type, "__name__", str(fld.type))
            if not isinstance(fld.type, str)
            else fld.type
        )
        default_str = _format_default(fld.default)
        if fld.default is None or callable(getattr(fld, "default_factory", None)):
            try:
                default_str = _format_default(fld.default)
            except Exception:
                default_str = "*see source*"
        choices = group_cls._CHOICES.get(fld.name)
        choices_str = _format_choices(choices)
        help_str = group_cls._HELP.get(fld.name, "")
        # Escape | so it doesn't break the markdown table cell.
        help_str = help_str.replace("|", "\\|")
        lines.append(
            f"| `{fld.name}` | `{type_str}` | {default_str} | "
            f"{choices_str} | {help_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_table() -> str:
    sections = []
    sections.append(
        f"_Auto-generated from `fem_neuron.config` "
        f"(api_version={Config().api_version})._  "
        f"_Run `python tools/gen_config_doc.py` to regenerate after changes._"
    )
    sections.append("")
    sections.append(_render_group("mesh",    MeshConfig))
    sections.append(_render_group("bio",     BioConfig))
    sections.append(_render_group("solver",  SolverConfig))
    sections.append(_render_group("codegen", CodegenConfig))
    sections.append(_render_group("compare", CompareConfig))
    return "\n".join(sections).rstrip() + "\n"


BEGIN = "<!-- BEGIN AUTO-GENERATED OPTION TABLE -->"
END = "<!-- END AUTO-GENERATED OPTION TABLE -->"


def main():
    md_path = REPO_ROOT / "docs" / "configuration.md"
    text = md_path.read_text()
    if BEGIN not in text:
        print(
            f"error: {md_path} has no {BEGIN!r} marker; can't regenerate.\n"
            "Add the BEGIN/END marker pair at the spot where the table should appear.",
            file=sys.stderr,
        )
        return 2
    if END not in text:
        print(f"error: {md_path} has BEGIN marker but no END marker.", file=sys.stderr)
        return 2

    pre, _ = text.split(BEGIN, 1)
    _, post = text.split(END, 1)
    new_table = render_table()
    new_text = (
        pre + BEGIN + "\n\n" + new_table + "\n" + END + post
    )
    if new_text == text:
        print("docs/configuration.md is already up to date — nothing to write.")
        return 0
    md_path.write_text(new_text)
    print(f"Updated {md_path} option table.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
