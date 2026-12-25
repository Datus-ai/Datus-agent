# Writing a static Dosi decision

## A complete definition

In this example the project model has an `items` dataset keyed by `id` and a numeric metric named `stock`. The rule flags items below the confirmed inventory floor. It also declares the maximum acceptable share of flagged items.

```decision
decision stock_check for items
  param floor = 10
  if stock() < floor then LOW
  else OK
  expect LOW.share <= 0.25
```

This example assumes stock is known. If missing stock requires investigation, add an explicit missing-data outcome before the threshold branch and include it in the contract.

## Definition order and outcomes

Start with `decision <name> for <subject>`. Use the exact name of a dataset with a declared primary key in the selected model. Project previews accept up to 100 keys for a single key field, or one object containing all fields of a composite key. For an ontology concept, first identify its underlying dataset and confirm the grain. Project decisions do not support a concept as the subject. A `where` clause on the header selects the subject population. It can refer to subject fields, `:as_of` and parameter placeholders such as `:region`.

For an unconditional outcome, put the outcome name alone on the indented line.

```decision
decision stock_check for items
  OK
```

Declare adjustable defaults with `param` (for example, `param share = 0.20 range 0..1`). Then name intermediate expressions with `let`. Write ordered `if … then`, `elif … then` and `else` branches, followed by the run's `expect` expressions. A branch may contain an indented decision chain. Each subject receives the outcome of the first true branch, or the fallback. Attach named arguments to a leaf when the action needs them, for example `REPLENISH(owner: items.manager, remaining: units)` if the model supplies the field and the rule defines `units`.

## Metric reads and time

A read uses a metric name followed by parentheses. Supply named arguments inside the parentheses, including any parameters required by that metric. `where: "…"` filters the metric read. The decision header's `where` determines which subjects receive outcomes.

| Business meaning | Read argument |
| --- | --- |
| Trailing seven days including the as-of day | `time_range: last 7 days` |
| Previous completed Monday–Sunday week | `time_range: last week` |
| Current calendar month through the as-of day | `time_range: this month` |
| Shift a window earlier for comparison | `offset: 1 week` alongside its `time_range` |

The number after `last` must be a positive integer literal. A parameter name or a colon placeholder there will fail validation. Parameterize business thresholds separately. If the user needs adjustable window lengths, explain this limitation before choosing fixed windows. Avoid warehouse-specific date arithmetic in `where` as a workaround.

For each item, `units_sold` sums daily sales over the requested window. Compare the latest seven-day total with the preceding seven-day total. The windows have equal lengths, so compare totals directly. If the metric already returns a daily average, compare those averages directly too. This example treats missing sales as zero and keeps the growth threshold adjustable.

```decision
decision growth_check for items
  param growth = 0.30
  let recent = coalesce(units_sold(time_range: last 7 days), 0)
  let baseline = coalesce(units_sold(time_range: last 7 days, offset: 1 week), 0)
  if baseline = 0 then REVIEW(baseline: baseline)
  elif recent > baseline * (1 + growth) then PROMOTE(recent: recent, baseline: baseline, growth: growth)
  else KEEP(recent: recent, baseline: baseline, growth: growth)
```

For unequal windows such as `last 7 days` and `last 30 days`, convert totals to daily rates before comparing them.

An omitted time range includes data through the as-of day. Choose the time range to match the user's baseline and the latest ready data.

## Grain, expressions and missing data

A read at subject grain returns a scalar per subject. `group_by: []` returns a common value across subjects. Grouping by a parent gives the parent group's value. Grouping by the subject and a time bucket yields an ordered series (for example, `group_by: [items, metric_time:week]`). Grouping by the subject and a category yields a keyed map. Reduce a series with `avg` or `sum`, or use `argmax` on a map to identify the category driving a result. For cross-subject ranking, put a window expression such as `rank() over (order by units desc)` in a `let`.

Use `=`, `!=`, `and`, `or` and `is null` in conditions. A null comparison falls through to the next branch. Division by zero produces null. Use `coalesce` only when the business meaning of missing data supports the replacement. Use a value-level `if … then … else …` to guard an expression whose inputs may be invalid.

## Population expectations

`LOW.count` counts subjects assigned to LOW. `LOW.share` gives their fraction of the population. `LOW.avg(units)` averages a value over that outcome and `all.rate(units > 0)` measures a fraction over all subjects. A decision's `expect` can check these statistics as of the decision day.
