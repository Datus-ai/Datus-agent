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
2. Create one directory with `start_new_decision`, or revise in place using `read_decision` with the exact `decision_name` or known `decision_slug`. If ambiguous, ask which matching decision to edit. Reuse an earlier read from this edit. Do not start a new draft, re-interview or query distributions to apply explicit changes using existing metrics.
3. Write one static definition with the model's actual identifiers and an explicit fallback. Copy the exact project-relative YAML path from `read_file` into `model_path`, including the datasource directory and extension (for example, `subject/semantic_models/finance/portfolio.yml`). The dataset identifier belongs in the decision header.
4. Write the complete structured labels object described below in the locale specified by `save_decision`. Keep accurate business terms from the corresponding `labelsByLocale` entry. The tool uses the chat request language or English when no language is set.
5. Save the definition and labels in one `save_decision` call with the current file digest and model path. For revisions use the returned slug and model binding. Pass `description` for branch changes and whenever the previous summary would be stale, preserve the title unless a rename was requested, and keep unaffected labels. Rebuild rule IDs after inserting or removing branches, including any fallback wording. On conflict, reread and reconcile before saving.
6. Return the saved project path. For a requested trial, use `preview_decision` with the saved fileDigest, verified keys and explicit as-of date. Use one call per composite key. Report only observed subjects, outcomes and matched conditions. If unavailable, identify the missing access or inputs and point to Trial Run in the IDE.

## Evidence for readers

For new decisions, agree on a short business name, its meaning and the evidence each outcome may disclose. Show a sample explanation when two outcomes sound alike. Reuse confirmed choices. Preserve identifiers and existing arguments on edits unless the user requests a contract change.

- Return the smallest set of approved facts needed to explain each result, including missing data. Use named arguments on the outcome. Reuse the measured value, comparison baseline and effective parameter so overrides are reflected. Keep unknowns distinct from false and zero.
- When several alternatives lead to one outcome, name each condition once in a let and return its flag. For example, for two approved flags use `elif late or damaged then REVIEW(late: late, damaged: damaged)`. Both can be true. Keep additional context distinct from the conditions that selected the outcome.
- Readers can see every argument. Omit private fields, raw records and unrelated intermediate values. Use flags alone when measurements are restricted. Do not add data to a label-only revision.

## Resetting experimental files

Flat labels from the earlier local prototype are unsupported. If a project owner needs to reset a test decision, have them back up its directory and move the old `labels.json` outside the project. Then read the decision again by slug and regenerate structured labels from the existing definition and model. Never remove files or replace a decision automatically after a validation error.

## Writing labels for people who do not read code

For the growth_check example in the reference, pass this object as `labels` (translate the values into the requested language).

```json
{
  "names": {
    "id": "Item ID", "recent": "Units Sold in the Last 7 Days",
    "baseline": "Units Sold in the Previous 7 Days",
    "REVIEW": "No Prior Sales to Compare", "PROMOTE": "Promote This Item",
    "KEEP": "Keep the Current Plan",
    "REVIEW.baseline": "Units Sold in the Previous 7 Days",
    "PROMOTE.recent": "Units Sold in the Last 7 Days",
    "PROMOTE.baseline": "Units Sold in the Previous 7 Days",
    "PROMOTE.growth": "Growth Threshold (Fraction)",
    "KEEP.recent": "Units Sold in the Last 7 Days",
    "KEEP.baseline": "Units Sold in the Previous 7 Days",
    "KEEP.growth": "Growth Threshold (Fraction)"
  },
  "rules": {
    "1": "No units were sold in the previous 7 days, or sales were unavailable.",
    "2": "Sales in the last 7 days grew by more than {growth} over the previous 7 days.",
    "else": "Sales did not exceed the growth target."
  },
  "parameters": {
    "growth": {"label": "Sales growth over the previous 7 days", "comparison": "gt", "format": "percent"}
  }
}
```

- Always send all three objects, using {} for an empty section. Name every outcome, subject key, let, metric and named output (OUTCOME.argument). State what happened or the agreed action. Distinguish no data, incomplete history and no alert. Avoid jargon and vague categories. Do not hardcode adjustable values in names.
- Explain every condition by ordered branch ID (1, 2, else; nested 1.1, 1.2, 1.else; always for unconditional). Preserve first-match priority. Summarize combinations as "any two of these three", "exactly one" or "all" only when equivalent. Write sentences, never identifiers, boolean code or SQL. Use {parameter_name} for adjustable numbers; the UI supplies the value and unit. Do not append % or units to a placeholder.
- Each parameter needs a short label including the baseline/window where relevant. The UI appends the comparison and input. Use gt for strictly above, gte for at least, lt for strictly below, lte for at most, eq or ne for equality or inequality. Describe the quantity users edit: for positive baselines, today < baseline * (1 - drop) means the decline is gt, not lt. For multiple incompatible comparisons, omit comparison and explain each use in rules.
- Check the equality case for every threshold against the definition, the parameter comparison and every rule sentence. For a strict comparison use "more than {value}" or "less than {value}". Reserve "at least" and "at most" for inclusive comparisons. In Chinese use 超过 / 低于 for strict comparisons and 至少 / 至多 for inclusive ones. Never use 以上 or 以下 for a strict threshold. Keep the field label a noun phrase, without comparison words or units repeated by the form.
- Use format "percent" only for fractions displayed as percentages (0.10 becomes 10%). For plain numbers, multiples and values already expressed in percent points, use format "number" and an optional localized unit such as "days" or "%". Set advanced to true for history coverage and rarely changed settings. Example: {"label":"Recorded nights in the previous 7 days","comparison":"gte","unit":"days","advanced":true}. Do not change units or meaning between languages.
