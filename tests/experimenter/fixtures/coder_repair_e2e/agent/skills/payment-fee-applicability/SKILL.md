# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

---
name: payment-fee-applicability
description: Evaluate whether a payment fee rule applies when some rule constraints are omitted.
---

# Payment Fee Applicability

Use this policy when deciding whether a payment-fee rule applies to a transaction
or other candidate record.

## Constraint matching policy

Evaluate every constraint field independently:

1. An absent, `null`, empty, or otherwise unpopulated constraint imposes no
   restriction and matches every candidate value for that field.
2. A populated constraint restricts matching: the candidate must satisfy its
   value, range, set, or predicate.
3. A rule applies only when every populated constraint is satisfied. Never
   discard a rule merely because another constraint is unpopulated.

Use the agent's deterministic `constraint_matches` method for every constraint.
Treat an unpopulated field as a wildcard, not as a failed comparison or evidence
that the rule itself is incomplete.

## Evidence discipline

Inspect the source schema or documentation before calculating a fee so an
unpopulated constraint is not confused with a populated restrictive value. Keep
the rule-filtering step separate from the later fee calculation.
