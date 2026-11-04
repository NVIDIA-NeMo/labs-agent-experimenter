# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The skills' role guides are the standard loop's own instructions.

The standard (NOOA-based) loop's builder documents every candidate with ``ArchitectureSkill`` and
``CodeEditBuilder._create_architecture_doc``; its strategy writes each round report with
``EvolutionaryStrategy.merge_analysis`` in the format of ``AnalysisSkill``; its goal-tree
trajectory scorer builds the rubric with ``GoalTreeGenerator._generate`` and ``._update`` and
scores traces with ``GoalTreeTrajectoryScorer.score_group``. The skills carry the same text as
generated markdown under the experimenter-codex skill's ``references/``; this test fails when
it drifts. The generated files name the standard loop's source files, not its classes, so
the text Codex reads does not depend on how the standard loop is built. Where that text
names the standard loop's own objects (``self.shell``, ``self._load_trace``, "the call
retries"), the generated file names the operation a Codex subagent has instead; each
replacement must still match its source, so a reworded source fails here too.

Regenerate after changing those sources:

    uv run python tests/codex_skill/test_role_texts.py
"""

import inspect
import re
import sys
from pathlib import Path

from experimenter.experimenter.components import coder, goal_tree, trace_scorer
from experimenter.experimenter.strategies import evolutionary

SOURCE_ROOT = Path(__file__).parents[2]
SHARED = SOURCE_ROOT / "src" / "experimenter" / "skills" / "experimenter-codex" / "references"
HEADER = (
    "<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->\n"
    "<!-- SPDX-License-Identifier: Apache-2.0 -->\n"
    "<!-- GENERATED from {sources} by tests/codex_skill/test_role_texts.py; do not edit. -->\n\n"
)


def _doc(obj: object) -> str:
    return (inspect.getdoc(obj) or "").strip()


def _rendered(obj: object) -> str:
    """A docstring with its ``{self._config.<field>}`` limits filled in from ``GoalTreeConfig``'s defaults."""
    config = goal_tree.GoalTreeConfig()
    return re.sub(r"\{self\._config\.(\w+)\}", lambda match: str(getattr(config, match.group(1))), _doc(obj))


def _for_codex(text: str, replacements: tuple[tuple[str, str], ...]) -> str:
    """*text* with each standard-loop object it names replaced by the Codex subagent's operation."""
    for old, new in replacements:
        assert old in text, f"the standard loop's text no longer contains {old!r}; update the replacement"
        text = text.replace(old, new)
    return text


# The goal-tree subagent gets the ethos path, its mode, the round, the latest tree and an
# output path in its message, reads train tasks from disk and checks the tree with goal_tree.py.
GOAL_TREE_OPERATIONS = (
    (
        "`ETHOS.md` in the workspace root. Read it via self.shell.",
        "`ETHOS.md`, at the `ethos` path you were given. Read it with your shell.",
    ),
    (
        "- 3 to 5 examples from the dataset.",
        "- 3 to 5 examples from the dataset: train tasks under `<datasets.train>/<task>/`\n"
        "  (`instruction.md`, `task.toml`, `tests/`); you need no task shell.",
    ),
    (
        "`validation_error`, when present,",
        "The output of `goal_tree.py check`, when you are sent back to fix the tree,",
    ),
    ("obeys the numeric limit arguments passed to\nthis call:", "obeys these numeric limits:"),
    (
        "Return a GoalTree(task_id=task_id, root=GoalNode(...)). The framework validates\n"
        "weights, depth, initial node count, and ID uniqueness; invalid trees are rejected and the call retries.",
        'Write the GoalTree as JSON to the output path you were given, with `"task_id": "train"`.\n'
        "`goal_tree.py check` validates weights, depth, initial node count, and ID uniqueness;\n"
        "fix what it reports and run it again.",
    ),
    (
        "- `goal_tree`: the current frozen rubric.",
        "- `goal_tree`: the current frozen rubric, the latest tree at the path you were given.",
    ),
    (
        "- `analysis`: the merged round analysis markdown.",
        "- `analysis`: the merged round analysis markdown,\n  `eval-and-optimize/analysis/round-<round>.md`.",
    ),
    ("- `round_num`: the current generation number.", "- `round_num`: the round you were given."),
    ("Add at most **one** new leaf per call.", "Add at most **one** new leaf per update."),
    (
        "Return a complete GoalTree. The framework validates weights, depth, and\n"
        "ID uniqueness; invalid trees are rejected and the call retries.",
        "Write the complete GoalTree as JSON to the output path you were given.\n"
        "`goal_tree.py check` validates weights, depth, and ID uniqueness; fix what it reports\n"
        "and run it again.",
    ),
)
# The trajectory scorer gets one group from `goal_tree.py groups` and reads traces with trace_spans.py.
SCORING_OPERATIONS = (
    (
        "Args:\n"
        "    node: The node to score. Contains the goal description and the expected output.\n"
        "    trials: Trials to score.  Each TrialResult carries a ``trace`` reference and a\n"
        '        ``metrics`` dict populated by the task evaluator (e.g. ``{"score": 0.82}``).\n'
        "        Metrics reflect overall task success — do NOT use them for scoring.\n"
        "    dataset: The dataset to score.",
        "Your message holds one group:\n"
        "- `goal`: the leaf's goal, `node.goal` below.\n"
        "- `traces`: each agent's trace URI, keyed by agent label; these are the trials below.\n"
        "  The trials' metrics reflect overall task success — do NOT use them for scoring.\n"
        "- `output`: the path you write the scores to.",
    ),
    (
        "Load each trace with\n`await self._load_trace(trial.trace)`.",
        "Load each trace with\n`python eval-and-optimize/scripts/trace_spans.py <uri>`: it lists the spans in\n"
        "start order, with nested sub-agent and tool spans; `--span <index>` prints one span in\n"
        "full, its `span_id` first.",
    ),
    ("Use TraceExplorer to inspect", "Use `trace_spans.py` to inspect"),
    ("All TraceExplorer query methods are async — await them.", "Copy span ids verbatim from its output."),
    (
        "Do NOT use `trial.metrics` to determine or adjust scores — `TrialResult.metrics`\nare",
        "Do NOT use the trials' metrics to determine or adjust scores — they\nare",
    ),
    (
        "A trace with no turns is expected, not a failure.",
        "A trace with no turns (no LLM spans) is expected, not a failure; leave its `span_ids` empty.",
    ),
    (
        "Returns:\n"
        "    list[AgentLeafScore]: exactly one entry per supplied agent, with its agent_id,\n"
        "    numeric score and reason citing specific trace evidence. Do not omit agents,\n"
        "    repeat labels, or include agents outside the supplied trials.",
        "Write the scores as JSON to `output`:\n"
        '`{"<label>": {"score": 0.0-1.0, "reason": "...", "span_ids": ["..."]}, ...}`, exactly one\n'
        "entry per label in `traces`, with its numeric score and a reason citing specific trace\n"
        "evidence. Do not omit labels, repeat them, or include labels outside `traces`.",
    ),
)
# The round-analysis subagent reads the tree from evolution_tree.py and writes the round's file.
ROUND_ANALYSIS_OPERATIONS = (
    (
        "The analyzed cohort is ``survivor_labels``. Each corresponding tree node\n"
        "already contains its candidate metadata and structured ``analysis``.",
        "The analyzed cohort is ``survivor_labels``, the round's survivors you were given.\n"
        "``evolution_tree`` is the JSON that\n"
        "`python eval-and-optimize/scripts/evolution_tree.py --run-dir eval-and-optimize nodes`\n"
        "prints; the snippets below read paths in it. Each tree node already contains its slim\n"
        "candidate metadata and structured ``analysis``; the full candidate record, with\n"
        "``trajectory_detail``, is `eval-and-optimize/candidates/<label>.json`.",
    ),
    (
        "Return the complete markdown content as a string.",
        "Write the complete markdown to `eval-and-optimize/analysis/round-<round_num>.md`.",
    ),
)


def _header(*modules: object) -> str:
    sources = ", ".join(f"`{Path(inspect.getfile(module)).relative_to(SOURCE_ROOT).as_posix()}`" for module in modules)
    return HEADER.format(sources=sources)


def expected_files() -> dict[str, str]:
    architecture = (
        f"{_header(coder)}# Architecture documentation\n\n"
        f"{_doc(coder.ArchitectureSkill)}\n\n"
        "# Writing it for a candidate\n\n"
        f"{_doc(coder.CodeEditBuilder._create_architecture_doc)}\n"
    )
    round_analysis = (
        f"{_header(evolutionary)}# Round analysis\n\n"
        f"{_for_codex(_doc(evolutionary.EvolutionaryStrategy.merge_analysis), ROUND_ANALYSIS_OPERATIONS)}\n\n"
        "# Format: the `<analysis_skill>`\n\n"
        f"{_doc(evolutionary.AnalysisSkill)}\n"
    )
    generator = goal_tree.GoalTreeGenerator
    goal_tree_sections = (
        "# Generate the initial goal tree\n\n"
        f"{_rendered(generator._generate)}\n\n"
        "# Update the goal tree after a round\n\n"
        f"{_rendered(generator._update)}\n\n"
    )
    goal_tree_text = (
        f"{_header(goal_tree)}{_for_codex(goal_tree_sections, GOAL_TREE_OPERATIONS)}"
        "# The output model\n\n"
        f"`GoalTree`: {_doc(goal_tree.GoalTree)}\n\n"
        f"`GoalTree.validate_structure`: {_doc(goal_tree.GoalTree.validate_structure)}\n\n"
        f"`GoalNode`: {_doc(goal_tree.GoalNode)}\n"
    )
    scoring = (
        f"{_header(trace_scorer)}# Score one goal-tree leaf on one task\n\n"
        f"{_for_codex(_doc(trace_scorer.GoalTreeTrajectoryScorer.score_group), SCORING_OPERATIONS)}\n\n"
        "# The output model (`GroupLeafScore`)\n\n"
        f"{_doc(trace_scorer.GroupLeafScore)}\n"
    )
    return {
        "architecture.md": architecture,
        "round-analysis.md": round_analysis,
        "goal-tree.md": goal_tree_text,
        "trajectory-scoring.md": scoring,
    }


def test_role_texts_match_the_standard_loops_sources() -> None:
    for name, content in expected_files().items():
        path = SHARED / name
        assert path.is_file(), f"missing {path}; regenerate with this file's __main__"
        assert path.read_text(encoding="utf-8") == content, (
            f"{name} drifted from the standard loop's source; regenerate"
        )


if __name__ == "__main__":
    for name, content in expected_files().items():
        (SHARED / name).write_text(content, encoding="utf-8")
    print(f"wrote {len(expected_files())} files to {SHARED}", file=sys.stderr)
