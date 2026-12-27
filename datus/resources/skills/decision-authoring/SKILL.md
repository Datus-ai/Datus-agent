---
name: decision-authoring
description: Save a decision of the project with labels for readers who do not see its code, revise a saved one, and try it on chosen subjects.
user_invocable: false
allowed_agents:
  - decision_analysis
---

# Save and label a decision

The `dosi-decision` skill says how a rule is designed and written. This one says how a decision is kept in the project: its files, its labels and its trials. Write the files with the decision tools only.

1. Confirm the subject and its key exist in the selected project model before creating a directory. If either is missing, resolve it first.
2. Create one directory with `start_new_decision`, or revise in place using `read_decision` with the exact `decision_name` or known `decision_slug`. If ambiguous, ask which matching decision to edit. Reuse an earlier read from this edit. Do not start a new draft, re-interview or query distributions to apply explicit changes using existing metrics.
3. Copy the exact project-relative YAML path from `read_file` into `model_path`, including the datasource directory and extension (for example, `subject/semantic_models/finance/portfolio.yml`).
4. Write the complete structured labels object described below in the locale specified by `save_decision`. Keep accurate business terms from the corresponding `labelsByLocale` entry. The tool uses the chat request language or English when no language is set.
5. Save the definition and labels in one `save_decision` call with the current file digest and model path. The tool checks the definition before it writes. For revisions use the returned slug and model binding. Pass `description` for branch changes and whenever the previous summary would be stale, preserve the title unless a rename was requested, and keep unaffected labels. Rebuild rule IDs after inserting or removing branches, including any fallback wording. On conflict, reread and reconcile before saving.
6. Return the saved project path. For a requested trial, use `preview_decision` with the saved fileDigest, verified keys and explicit as-of date. Use one call per composite key. Report only observed subjects, outcomes and matched conditions. If unavailable, identify the missing access or inputs and point to Trial Run in the IDE.

## Evidence for readers

For new decisions, agree on a short business name, its meaning and the evidence each outcome may disclose. Show a sample explanation when two outcomes sound alike. Reuse confirmed choices. Preserve identifiers and what an outcome already carries on edits unless the user requests a contract change.

- An outcome carries the smallest set of approved facts needed to explain it, including missing data, each under a name of its own. Carry the values and the thresholds the rule itself compared, so that a changed threshold shows. Keep unknowns distinct from false and zero.
- When several conditions lead to one outcome, carry a flag for each, so that a reader sees which of them held. Several can hold at once. Keep additional context distinct from the conditions that selected the outcome.
- Readers can see everything an outcome carries. Omit private fields, raw records and unrelated intermediate values. Use flags alone when measurements are restricted. Do not add data to a label-only revision.

## Resetting experimental files

Flat labels from the earlier local prototype are unsupported. If a project owner needs to reset a test decision, have them back up its directory and move the old `labels.json` outside the project. Then read the decision again by slug and regenerate structured labels from the existing definition and model. Never remove files or replace a decision automatically after a validation error.

## Writing labels for people who do not read code

Pass an object like this as `labels`, with the values in the requested language. It belongs to a decision over items that compares the sales of two weeks (`recent`, `baseline`) with an adjustable growth threshold (`growth`) and has three outcomes.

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

- Always send all three objects, using {} for an empty section. Name every outcome, subject key, named value of the rule, metric and value an outcome carries (OUTCOME.name). State what happened or the agreed action. Distinguish no data, incomplete history and no alert. Avoid jargon and vague categories. Do not hardcode adjustable values in names.
- Explain every condition by ordered branch ID (1, 2, else; nested 1.1, 1.2, 1.else; always for unconditional). Preserve first-match priority. Summarize combinations as "any two of these three", "exactly one" or "all" only when equivalent. Write sentences, never identifiers, boolean code or SQL. Use {parameter_name} for adjustable numbers; the UI supplies the value and unit. Do not append % or units to a placeholder.
- Each parameter needs a short label including the baseline/window where relevant. The UI appends the comparison and input. Use gt for strictly above, gte for at least, lt for strictly below, lte for at most, eq or ne for equality or inequality. Describe the quantity users edit: where the rule compares a value with a baseline reduced by a fraction, users edit the decline, so the comparison is gt, not lt. For multiple incompatible comparisons, omit comparison and explain each use in rules.
- Check the equality case for every threshold against the definition, the parameter comparison and every rule sentence. For a strict comparison use "more than {value}" or "less than {value}". Reserve "at least" and "at most" for inclusive comparisons. In Chinese use 超过 / 低于 for strict comparisons and 至少 / 至多 for inclusive ones. Never use 以上 or 以下 for a strict threshold. Keep the field label a noun phrase, without comparison words or units repeated by the form.
- Use format "percent" only for fractions displayed as percentages (0.10 becomes 10%). For plain numbers, multiples and values already expressed in percent points, use format "number" and an optional localized unit such as "days" or "%". Set advanced to true for history coverage and rarely changed settings. Example: {"label":"Recorded nights in the previous 7 days","comparison":"gte","unit":"days","advanced":true}. Do not change units or meaning between languages.
