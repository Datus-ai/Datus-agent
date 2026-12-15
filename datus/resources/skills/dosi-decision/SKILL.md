---
name: dosi-decision
description: Write or revise a static Dosi decision definition from project semantic model metrics and submit it for validation.
user_invocable: false
allowed_agents:
  - decision_analysis
---

# Author a Dosi decision

This bundle contains only SKILL.md and references/decision-language.md. Do not search the installation, guess paths, or look for validation scripts. The save_decision tool validates the definition before writing it.

Before drafting or revising the rule, use `read_file` to open [the decision language reference](references/decision-language.md) under the `skill_location` returned by `load_skill`. It includes a complete definition and shows how metric grain, time windows and missing values affect its branches.

1. Confirm the subject is a dataset in the selected project model and has a declared primary key. If it is missing, resolve the dataset or key before creating a directory. Identify missing-value behavior, outcomes and thresholds. Inspect real metrics before reporting distributions. Ask about unresolved business choices.
2. Create one directory with `start_new_decision`, or use `read_decision` on the explicitly selected slug. If a name is ambiguous, list matching directories and ask which one to edit.
3. Write one static definition with the model's actual identifiers and an explicit fallback. Copy the exact project-relative YAML path from `read_file` into `model_path`, including the datasource directory and extension (for example, `subject/semantic_models/finance/portfolio.yml`). The dataset identifier belongs in the decision header.
4. Generate labels for outcomes, parameters and named intermediate values in the locale specified by `save_decision`. Send the complete flat map for that locale, keeping existing labels for unchanged identifiers from the corresponding `labelsByLocale` entry. The tool uses the chat request language or English when no language is set.
5. Save the definition and labels in one `save_decision` call with the current file digest and model path. On conflict, reread and reconcile before saving.
6. Return the saved project path. For a requested trial, use `preview_decision` with the saved fileDigest, verified keys and explicit as-of date. Use one call per composite key. Report only observed subjects, outcomes and matched conditions. If unavailable, identify the missing access or inputs and point to Trial Run in the IDE.
