---
name: dosi-decision
description: Write or revise a static Dosi decision definition from an agreed Decision Analysis contract and submit it for validation.
user_invocable: false
allowed_agents:
  - decision_analysis
---

# Author a decision in Studio

Before drafting or revising the rule, use `read_file` to open [the decision language reference](references/decision-language.md) under the `skill_location` returned by `load_skill`. It includes a complete definition and shows how metric grain, time windows and missing values affect its branches.

1. Resolve the subject key and metric names with `list_metrics` and `get_metric`. Use `query_metrics` if the distribution or a proposed threshold still needs checking. Reuse the confirmed contract and ask only about remaining choices.
2. Draft one self-contained decision. In its source, use the model's **metric names**. In `bindings.model_uid` and `bindings.metric_uids`, use the **UIDs** of that frozen model and the metrics the rule actually reads. Use the selected task metrics for the review measures. If a needed metric is missing, identify the gap.
3. Submit the source as `code` to `generate_decision`. Match `contract.subject`, outcome keys, parameter defaults and expect expressions to the source. Keep identifiers stable and provide a label for each outcome in the conversation language. For a revision, pass the version being revised as `base_version_id`.
4. On success, show the returned decision tree and version. For validation diagnostics, correct the indicated rule or binding. For a version conflict, establish which version to revise. For an unavailable engine, report that the draft could not be published.

Studio saves validated versions. Keep future success and guardrail measures in the review contract. External Python programs, separate check files, preview and formal execution are outside this authoring tool.
