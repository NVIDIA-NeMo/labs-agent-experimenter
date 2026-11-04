<!-- SPDX-FileCopyrightText: Copyright (c) 2025 Alexander David Egg, Martin Iglesias Goyanes, Andreu Mora, Friso H. Kingma, Thomas Wolf, Leandro Von Werra -->
<!-- SPDX-FileCopyrightText: AdithyaSK (dabstep-harbor) -->
<!-- SPDX-FileCopyrightText: Harbor Framework contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 AND CC-BY-4.0 -->
<!-- From AdithyaSK/dabstep-harbor on Hugging Face, with the official DABstep question and guidelines; modified by NVIDIA. -->

<environment>
You are working directly in the task container. Use local shell and file-editing tools to inspect the shared financial dataset and documentation under `/workdir/data/`. Do not modify files under `/tests` or run the verifier. Your only required deliverable is `/workdir/answer.txt`; write the final answer there exactly as requested, with no additional explanation.
</environment>

You are an expert data analyst and you will answer factoid questions by referencing files in the data directory: `/workdir/data/`
Don't forget to reference any documentation in the data dir before answering a question.

Here is the question you need to answer: For the 10th of the year 2023, what are the Fee IDs applicable to Belles_cookbook_store?

Here are the guidelines you MUST follow when answering the question above: Answer must be a list of values in comma separated list, eg: A, B, C. If the answer is an empty list, reply with an empty string. If a question does not have a relevant or applicable answer for the task, please respond with 'Not Applicable'

Before answering the question, reference any documentation in the data dir and leverage its information in your reasoning / planning.

When you have computed the final answer, write ONLY the final answer to `/workdir/answer.txt` (e.g. if the answer is 42, the file should contain just `42`).
