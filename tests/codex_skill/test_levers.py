# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The skills' lever cards are NOOA's optimization cards, verbatim.

The proposer picks a lever from NOOA's ``Optimize`` index and the builder reads the card
for its optimization type (``components/cards.py``). The skills carry the same text as
generated markdown under the experimenter-codex skill's ``references/levers/``; this test fails
when it drifts.

Regenerate after changing ``cards.py`` or ``assets/models.yaml``:

    uv run python tests/codex_skill/test_levers.py
"""

import inspect
import re
import sys
from pathlib import Path

from experimenter.experimenter.components import cards

PACKAGE = Path(__file__).parents[2] / "src" / "experimenter"
LEVERS = PACKAGE / "skills" / "experimenter-codex" / "references" / "levers"
CATALOG = PACKAGE / "assets" / "models.yaml"
CARDS = {
    "prompts": cards.PromptsLever,
    "tools": cards.ToolsLever,
    "context": cards.ContextLever,
    "topology": cards.TopologyLever,
    "models_and_configs": cards.ModelsAndConfigsLever,
}
HEADER = (
    "<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->\n"
    "<!-- SPDX-License-Identifier: Apache-2.0 -->\n"
    "<!-- GENERATED from experimenter/components/cards.py by tests/codex_skill/test_levers.py; "
    "do not edit. -->\n\n"
)


def _card(cls: type) -> str:
    doc = inspect.getdoc(cls) or ""
    summary, _, body = doc.partition("\n\n")
    # A literal "\\n" inside one card's code example renders as an unindented line, which
    # stops inspect.getdoc from removing the docstring's 4-space indent; strip it per line.
    if sum(line.startswith("    ") for line in body.splitlines() if line) > len(body.splitlines()) // 2:
        body = "\n".join(line[4:] if line.startswith("    ") else line for line in body.splitlines())
    return f"{HEADER}> {summary}\n\n{body.strip()}\n"


def _optimization_types(text: str) -> list[str]:
    """The optimization types a card's subtype tables route to."""
    return re.findall(r"^\|[^|\n]*\| `([a-z_]+)` \|$", text, re.MULTILINE)


def expected_files() -> dict[str, str]:
    files = {f"{name}.md": _card(cls) for name, cls in CARDS.items()}
    routing = "\n".join(
        f"| `{optimization_type}` | `{name}` | `levers/{name}.md` |"
        for name in CARDS
        for optimization_type in _optimization_types(files[f"{name}.md"])
    )
    files["index.md"] = (
        _card(cards.Optimize)
        + "\n## Optimization type → card\n\n"
        + "The builder reads the card that owns its proposal's `optimization_type`.\n\n"
        + "| Optimization type | Lever | Card |\n| --- | --- | --- |\n"
        + routing
        + "\n"
    )
    files["models.yaml"] = CATALOG.read_text(encoding="utf-8")
    return files


def test_lever_cards_match_noaas_cards() -> None:
    for name, content in expected_files().items():
        path = LEVERS / name
        assert path.is_file(), f"missing {path}; regenerate with this file's __main__"
        assert path.read_text(encoding="utf-8") == content, f"{name} drifted from cards.py; regenerate"


def test_every_optimization_type_has_exactly_one_card() -> None:
    from typing import get_args

    from experimenter.experimenter.components.models import OptimizationType

    routed = [t for name in CARDS for t in _optimization_types(expected_files()[f"{name}.md"])]
    assert sorted(routed) == sorted(get_args(OptimizationType))


if __name__ == "__main__":
    LEVERS.mkdir(parents=True, exist_ok=True)
    for name, content in expected_files().items():
        (LEVERS / name).write_text(content, encoding="utf-8")
    print(f"wrote {len(expected_files())} files to {LEVERS}", file=sys.stderr)
