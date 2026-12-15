const fs = require('node:fs');
const path = require('node:path');
const { buildNightlyFeishuMessage, readNightlyManifest } = require('./format-nightly-feishu-report');

const DETAILS_FILE = 'nightly-case-report.md';
const PREVIEW_FILE = 'nightly-report-preview.json';
const UNKNOWN = 'Unavailable';

function readJson(file) {
  if (!fs.existsSync(file)) return null;
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch (err) {
    if (!(err instanceof SyntaxError)) throw err;
    console.warn(`Skipping incomplete report file ${path.basename(file)}`);
    return null;
  }
}

function traceCounts() {
  return { expected: new Set(), captured: new Set(), ids: new Set(), observed: new Set() };
}

function countTrace(counts, row) {
  const id = typeof row.trace_id === 'string' ? row.trace_id.trim() : '';
  if (row.trace_expected === true) {
    const key = JSON.stringify([row.suite, row.nodeid]);
    counts.expected.add(key);
    if (id) counts.captured.add(key);
  }
  if (!id) return;
  counts.ids.add(id);
  // Older summaries predate trace_observed. A successful fetch alone can be empty.
  const observed = row.trace_observed ?? (row.trace_fetch_status === 'fetched' && row.observation_count > 0);
  if (observed === true) counts.observed.add(id);
}

function percentage(n, total) {
  return total ? `${Number(((100 * n) / total).toFixed(1))}%` : 'N/A';
}

function ratio(n, total, unit = '') {
  return total ? `${percentage(n, total)} (${n}/${total}${unit})` : 'N/A';
}

function tracingReport(total, suites, partial) {
  if (!suites.size) return { headline: '**Tracing:** Unavailable', lines: [] };
  const headline = [
    `**Trace coverage:** ${ratio(total.captured.size, total.expected.size, ' cases')}`,
    `**Missing cases:** ${total.expected.size - total.captured.size}`,
    `**Langfuse success:** ${ratio(total.observed.size, total.ids.size, ' traces')}`,
  ].join(' · ') + (partial ? ' (partial)' : '');
  const lines = [
    '',
    'Coverage counts expected cases with a trace ID across all attempts. Langfuse success counts distinct trace IDs with observations, including optional traces. Only groups with trace records are listed.',
    '',
    '| Group | Expected cases | Captured cases | Missing cases | Coverage | Langfuse success |',
    '| --- | ---: | ---: | ---: | ---: | ---: |',
  ];
  for (const [name, counts] of suites) {
    const expected = counts.expected.size;
    const captured = counts.captured.size;
    const coverage = percentage(captured, expected);
    const langfuse = ratio(counts.observed.size, counts.ids.size);
    lines.push(`| ${tableCell(name)} | ${expected} | ${captured} | ${expected - captured} | ${coverage} | ${langfuse} |`);
  }
  return { headline, lines };
}

function caseTraces(workspace) {
  const traces = new Map();
  const total = traceCounts();
  const suites = new Map();
  let partial = false;
  const file = path.join(workspace, 'nightly-trace-summary.jsonl');
  const contents = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
  for (const line of contents.split('\n')) {
    if (!line.trim()) continue;
    let row;
    try {
      row = JSON.parse(line);
    } catch {
      console.warn('Skipping incomplete nightly trace record');
      partial = true;
      continue;
    }
    if (!row?.nodeid || !row.suite) {
      partial = true;
      continue;
    }
    // Count attempts before choosing the best token measurement for each ID.
    if (!suites.has(row.suite)) suites.set(row.suite, traceCounts());
    countTrace(total, row);
    countTrace(suites.get(row.suite), row);
    if (!traces.has(row.suite)) traces.set(row.suite, new Map());
    const suite = traces.get(row.suite);
    if (!suite.has(row.nodeid)) suite.set(row.nodeid, new Map());
    const byTrace = suite.get(row.nodeid);
    const key = row.trace_id || '';
    const previous = byTrace.get(key);
    if (previous && Number.isFinite(recordedTokens(previous)) && !Number.isFinite(recordedTokens(row))) continue;
    byTrace.set(key, row);
  }
  return { traces, tracing: tracingReport(total, suites, partial) };
}

function recordedTokens(row) {
  if ('recorded_tokens' in row) return row.recorded_tokens;
  // Older traces only contain aggregate usage. Never add aliases for the same metric.
  const usage = row.token_usage || {};
  const total = usage.total ?? usage.total_tokens;
  if (Number.isFinite(total)) return total;
  const input = usage.input ?? usage.input_tokens;
  const output = usage.output ?? usage.output_tokens;
  return Number.isFinite(input) && Number.isFinite(output) ? input + output : null;
}

function duration(value) {
  return Number.isFinite(value) && value >= 0 ? `${Number(value.toFixed(3))}s` : UNKNOWN;
}

function displayStatus(value) {
  if (['success', 'passed'].includes(value)) return 'SUCCESS';
  if (['failure', 'failed'].includes(value)) return 'FAILED';
  return value ? value.toUpperCase() : 'NO RESULT';
}

function tableCell(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('|', '&#124;')
    .replaceAll('\n', ' ')
    .replaceAll('\r', ' ')
    .replace(/([\\`*_[\]~])/g, '\\$1');
}

function suiteReport(suite, traces = new Map()) {
  const execution = suite.execution || {};
  const outcomes = execution.outcomes || {};
  const details = execution.case_details || {};
  const collected = execution.collected || suite.collection?.nodeids;
  const nodeids = new Set([
    ...(collected || []),
    ...(suite.collection?.nodeids || []),
    ...Object.keys(outcomes),
    ...Object.keys(details),
    ...traces.keys(),
  ]);
  const groupTraces = new Map();
  const cases = [];
  let measured = 0;
  let partial = false;
  for (const nodeid of nodeids) {
    const refs = [...(traces.get(nodeid)?.values() || [])];
    const amounts = refs.map(recordedTokens);
    for (const row of refs) {
      const amount = recordedTokens(row);
      if (row.trace_id && Number.isFinite(amount)) groupTraces.set(row.trace_id, amount);
    }
    const known = amounts.filter(Number.isFinite);
    const missing = known.length < amounts.length || refs.some((row) => row.token_usage_partial);
    if (known.length) measured++;
    partial ||= missing;
    const tokens = known.length ? known.reduce((a, b) => a + b, 0) + (missing ? ' (partial)' : '') : UNKNOWN;
    const detail = details[nodeid] || {};
    const status = displayStatus(outcomes[nodeid] || refs[0]?.outcome);
    let reason = '—';
    if (status === 'FAILED') reason = detail.failure_reason || 'Failure reason unavailable';
    else if (status === 'SKIPPED' || status === 'XFAILED') reason = detail.skip_reason || 'Reason unavailable';
    else if (status === 'NO RESULT') reason = 'No pytest outcome recorded';
    cases.push({
      nodeid,
      status,
      tokens,
      reason,
      duration: duration(detail.duration_seconds ?? refs[0]?.pytest_duration_seconds),
    });
  }
  const elapsed = (Date.parse(suite.ended_at) - Date.parse(suite.started_at)) / 1000;
  const total = [...groupTraces.values()].filter(Number.isFinite).reduce((a, b) => a + b, 0);
  const coverage = measured < cases.length || partial ? ` (partial, ${measured}/${cases.length} cases measured)` : '';
  return {
    name: suite.name + (suite.mode === 'warn-only' ? ' (warn-only)' : ''),
    status: displayStatus(suite.status || (execution.completed === false ? 'interrupted' : null)),
    duration: duration(Number.isFinite(elapsed) ? elapsed : execution.duration_seconds),
    tokens: measured ? total + coverage : UNKNOWN,
    count: cases.length || (Array.isArray(collected) ? 0 : UNKNOWN),
    cases,
  };
}

function prepareReport({ workspace = '.', warehouseOnly, warehouseSelected, warehouseResult, nightlyOutcome }) {
  let suites = warehouseOnly ? [] : readNightlyManifest(workspace)?.suites || [];
  const { traces, tracing } = warehouseOnly ? { traces: new Map() } : caseTraces(workspace);
  if (!warehouseOnly && !suites.length) suites = [{ name: 'Nightly tests', status: nightlyOutcome }];
  // On interruption a checkpoint can exist before the runner attaches it to the manifest.
  const dirs = [path.join(workspace, 'nightly-manifest.json.execution')];
  if (fs.existsSync(path.join(workspace, 'ci'))) {
    dirs.push(
      ...fs
        .readdirSync(path.join(workspace, 'ci'))
        .filter((name) => name.startsWith('product-execution.'))
        .map((name) => path.join(workspace, 'ci', name)),
    );
  }
  for (const suite of suites) {
    if (!suite.execution && suite.status !== 'skipped') {
      const file = suite.name.replace(/[^A-Za-z0-9_-]/g, '_') + '.json';
      for (const dir of dirs) {
        suite.execution = readJson(path.join(dir, file));
        if (suite.execution) break;
      }
    }
  }
  if (warehouseSelected) {
    suites.push({
      name: 'Databricks SQL Warehouse',
      status: warehouseResult,
      execution: readJson(path.join(workspace, 'test-results/databricks/agent.json')),
    });
  }
  const groups = suites.map((suite) => suiteReport(suite, traces.get(suite.name)));
  const cadence = warehouseOnly ? 'Weekly' : 'Nightly';
  const heading = `Datus-agent ${cadence}`;
  const lines = [
    ...(tracing ? ['## Tracing', '', tracing.headline, ...tracing.lines, ''] : []),
    '## Groups',
    '',
    '| Group | Status | Duration | Recorded tokens | Cases |',
    '| --- | --- | ---: | ---: | ---: |',
    ...groups.map((g) => `| ${tableCell(g.name)} | ${g.status} | ${g.duration} | ${g.tokens} | ${g.count} |`),
    '',
    '## Cases',
    '',
    'Case duration sums reported pytest phases and retries. Older traces may record only the call phase. Tokens come from available traces. Unavailable means no measurement was recorded.',
    '',
  ];
  const rows = groups.flatMap((g) => g.cases.map((c) => ({ group: g.name, ...c })));
  // Keep failures and interrupted cases visible when the Actions summary is truncated.
  const priority = (status) => ({ FAILED: 0, 'NO RESULT': 1, SKIPPED: 2 })[status] ?? 3;
  rows.sort((a, b) => priority(a.status) - priority(b.status));
  if (rows.length)
    lines.push(
      '| Group | Case | Status | Duration | Recorded tokens | Failure or skip reason |',
      '| --- | --- | --- | ---: | ---: | --- |',
    );
  else lines.push('No per-case results were recorded.');
  const intro = lines.join('\n') + '\n';
  const details = [intro];
  const preview = [intro];
  let remaining = 850_000 - Buffer.byteLength(intro);
  let shown = 0;
  for (const c of rows) {
    const line = `| ${tableCell(c.group)} | ${tableCell(c.nodeid)} | ${c.status} | ${c.duration} | ${c.tokens} | ${tableCell(c.reason)} |\n`;
    details.push(line);
    remaining -= Buffer.byteLength(line);
    if (remaining >= 0) {
      preview.push(line);
      shown++;
    }
  }
  if (shown < rows.length)
    preview.push(`\nShowing ${shown} of ${rows.length} cases. The full report is in ${DETAILS_FILE}.\n`);
  const diagnostics = warehouseOnly ? '' : buildNightlyFeishuMessage({ workspace, diagnosticsOnly: true, logContent: '' });
  if (diagnostics) {
    // Legacy log lines can contain unmasked credentials. Raw runner logs already
    // ship in the existing artifact; include only structured diagnostics here.
    details.push('\n## Diagnostics\n\n', diagnostics, '\n');
  }
  fs.writeFileSync(path.join(workspace, DETAILS_FILE), `# ${heading} case report\n\n` + details.join(''));
  fs.writeFileSync(
    path.join(workspace, PREVIEW_FILE),
    JSON.stringify({
      markdown: preview.join(''),
      traceHeadline: tracing?.headline,
      groups: groups.map(({ name, status, duration, tokens, count }) => ({ name, status, duration, tokens, count })),
    }),
  );
}

function publishReport({ workspace = '.', status, warehouseOnly, runUrl, artifactUrl, policyResult, cleanupOutcome }) {
  const preview = readJson(path.join(workspace, PREVIEW_FILE));
  const success = status === 'PASSED';
  const title = `Datus-agent ${warehouseOnly ? 'Weekly' : 'Nightly'}: ${success ? 'SUCCESS' : 'FAILED'}`;
  const groups = preview?.groups || [];
  // Leave space inside the webhook payload limit for the header, status and link.
  const lines = [];
  const traceHeadline = warehouseOnly ? null : preview?.traceHeadline;
  let remaining = 12_000 - Buffer.byteLength(JSON.stringify(traceHeadline || ''));
  const ordered = [...groups].sort((a, b) => Number(b.status === 'FAILED') - Number(a.status === 'FAILED'));
  for (const g of ordered) {
    const line = `**${g.name}** · ${g.status} · Cases: ${g.count} · Duration: ${g.duration} · Tokens: ${g.tokens}`;
    remaining -= Buffer.byteLength(JSON.stringify(line)) + 2;
    if (remaining < 0) break;
    lines.push(line);
  }
  if (lines.length < groups.length) lines.push(`See details for ${groups.length - lines.length} additional groups.`);
  if (!lines.length) lines.push('Group results unavailable.');
  if (traceHeadline) lines.unshift(traceHeadline);
  const workflowSteps = `SQL policy release: ${displayStatus(policyResult)} · Cleanup: ${displayStatus(cleanupOutcome)}`;
  const githubSummary = [
    `# ${title}`,
    '',
    workflowSteps,
    '',
    artifactUrl ? `[Download the full case report and logs](${artifactUrl})` : 'Full report artifact unavailable.',
    '',
    preview?.markdown || 'Case results unavailable.',
    '',
  ].join('\n');
  return {
    githubSummary,
    payload: {
      msg_type: 'interactive',
      card: {
        header: { template: success ? 'green' : 'red', title: { tag: 'plain_text', content: title } },
        elements: [
          { tag: 'div', text: { tag: 'lark_md', content: lines.join('\n') } },
          { tag: 'div', text: { tag: 'lark_md', content: workflowSteps } },
          {
            tag: 'action',
            actions: [
              {
                tag: 'button',
                text: { tag: 'plain_text', content: 'View detailed report' },
                url: runUrl,
                type: 'primary',
              },
            ],
          },
        ],
      },
    },
  };
}

module.exports = { prepareReport, publishReport };
