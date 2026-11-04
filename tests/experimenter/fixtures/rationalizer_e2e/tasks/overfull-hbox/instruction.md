<!-- SPDX-FileCopyrightText: Sam Buchanan and the Terminal-Bench contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Adapted from Terminal-Bench 2.1 (harbor-framework/terminal-bench-2-1); modified by NVIDIA. -->

<instruction>
You are working in a terminal task environment. The target runtime is exposed through the `sidecar` MCP server.
- Use `sidecar.run(command, cwd="/")` for every command that inspects or modifies task files.
- The verifier checks the sidecar runtime, not the agent container.
- Do not use local shell tools, FileTool, BashTool, or local Python file APIs to read or write `/app` task files. Local `/app` is the agent container and will be ignored by the verifier.
- To create or edit files such as `/app/regex.txt`, run the write command inside `sidecar.run` using heredoc, `printf`, or Python executed by `sidecar.run`.
- Parse the `sidecar.run` return value and inspect stdout, stderr, and return code.
Make all task-required changes, builds, installations, and output files in the sidecar runtime unless the task explicitly says otherwise.
</instruction>

## Task: Overfull Hbox

Ensure that the LaTeX document main.tex compiles successfully using the installed TeX distribution and pdflatex compiler with no "overfull hbox" warnings. In doing so, the only edits you may make are to replace words in input.tex with their specified synonyms in synonyms.txt (each line specifies a family of allowed synonyms). Do not edit main.tex or synonyms.txt.
