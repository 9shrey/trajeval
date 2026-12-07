"use strict";
// trajeval dashboard: static, reads data/*.json written by `trajeval export`.

const $ = (s, el = document) => el.querySelector(s);
const view = $("#view");
const tip = $("#tip");
const cache = {};
const MODEL_SLOT = {};  // model name -> categorical slot (1..3), fixed by first appearance in index

async function get(path) {
  if (!cache[path]) {
    cache[path] = fetch(`data/${path}`).then(r => {
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.json();
    });
  }
  return cache[path];
}

const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 0) => x == null || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(d)}%`;
const num = (x, d = 1) => x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d);
const signed = (x, d = 1) => x == null ? "–" : `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(d)} pts`;
const AGENT_LABEL = { text: "text tags", native: "native", "gold-path": "gold path (diagnostic)" };
const CAT_LABEL = { lookup: "Lookup", multi_step: "Multi-step", action: "Action", trap: "Trap", open_ended: "Open-ended" };
const CATS = Object.keys(CAT_LABEL);

function swatch(model) {
  const slot = MODEL_SLOT[model] || 1;
  return `<span class="sw" style="background:var(--model-${slot})" aria-hidden="true"></span>`;
}

function strip(results) {
  // results: array of true/false/null, one per trial
  return `<span class="strip" role="img" aria-label="${results.filter(r => r === true).length} of ${results.length} trials passed">${
    results.map(r => `<i class="${r === true ? "p" : r === false ? "f" : "u"}"></i>`).join("")}</span>`;
}

// ---------------------------------------------------------------- tooltip
document.addEventListener("pointermove", e => {
  const t = e.target.closest("[data-tip]");
  if (!t) { tip.hidden = true; return; }
  tip.innerHTML = t.dataset.tip;
  tip.hidden = false;
  const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = e.clientY + 16 + tip.offsetHeight > window.innerHeight ? e.clientY - tip.offsetHeight - 10 : e.clientY + 16;
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
});
document.addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

// ---------------------------------------------------------------- charts
// Horizontal dot + CI whisker chart. rows: [{label, value, lo, hi, color, tip}], domain [min,max].
function dotWhisker(rows, { domain = [0, 1], fmt = pct, zero = null, rowH = 30, labelW = 190 } = {}) {
  // Size the viewBox to the real container width so SVG text renders at its nominal pixel size.
  const width = Math.max(300, Math.min(1060, view.clientWidth - 34));
  if (width < 560) labelW = Math.min(labelW, 132);
  const h = rows.length * rowH + 34, plotW = width - labelW - 20;
  const nTicks = width < 560 ? 2 : 4;
  const x = v => labelW + ((v - domain[0]) / (domain[1] - domain[0])) * plotW;
  const ticks = [];
  const step = (domain[1] - domain[0]) / nTicks;
  for (let i = 0; i <= nTicks; i++) ticks.push(domain[0] + i * step);
  let s = `<svg viewBox="0 0 ${width} ${h}" role="img" aria-label="Point estimates with 95% confidence intervals">`;
  for (const t of ticks) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="4" y2="${h - 26}"/><text x="${x(t)}" y="${h - 8}" text-anchor="middle">${fmt(t)}</text>`;
  if (zero != null) s += `<line class="zero" x1="${x(zero)}" x2="${x(zero)}" y1="4" y2="${h - 26}"/>`;
  rows.forEach((r, i) => {
    const y = 14 + i * rowH;
    const maxChars = Math.floor(labelW / 7.2);
    const lab = r.label.length > maxChars ? r.label.slice(0, maxChars - 1) + "…" : r.label;
    s += `<text class="lab" x="0" y="${y + 4}">${esc(lab)}<title>${esc(r.label)}</title></text>`;
    if (r.lo != null && r.hi != null) s += `<line class="ci" x1="${x(r.lo)}" x2="${x(r.hi)}" y1="${y}" y2="${y}" stroke="${r.color}"/>`;
    s += `<circle cx="${x(r.value)}" cy="${y}" r="5.5" fill="${r.color}" stroke="var(--sheet)" stroke-width="2"/>`;
    s += `<rect class="hit" x="${labelW}" y="${y - rowH / 2}" width="${plotW + 10}" height="${rowH}" data-tip="${esc(r.tip)}"/>`;
  });
  return s + "</svg>";
}

// Two points per row joined by a line: a (hollow) and b (filled). rows: [{label, a, b, color, tip}].
function dumbbell(rows, { domain = [0, 1], fmt = pct, rowH = 50, labelW = 130, width = 560 } = {}) {
  width = Math.max(280, Math.round(width));
  if (width < 460) labelW = 100;
  const h = rows.length * rowH + 34, plotW = width - labelW - 24;
  const x = v => labelW + ((v - domain[0]) / (domain[1] - domain[0])) * plotW;
  let s = `<svg viewBox="0 0 ${width} ${h}" role="img" aria-label="${esc(rows.map(r => `${r.label}: ${fmt(r.a)} as an agent, ${fmt(r.b)} on the gold path`).join("; "))}">`;
  for (const t of [0, 0.25, 0.5, 0.75, 1]) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="0" y2="${h - 24}"/><text x="${x(t)}" y="${h - 6}" text-anchor="middle">${fmt(t)}</text>`;
  rows.forEach((r, i) => {
    const y = 26 + i * rowH;
    s += `<text class="lab plain" x="0" y="${y + 5}">${esc(r.label)}</text>`;
    s += `<line class="link" x1="${x(r.a)}" x2="${x(r.b)}" y1="${y}" y2="${y}" stroke="${r.color}"/>`;
    s += `<circle cx="${x(r.a)}" cy="${y}" r="6.5" fill="var(--sheet)" stroke="${r.color}" stroke-width="2.5"/>`;
    s += `<circle cx="${x(r.b)}" cy="${y}" r="7" fill="${r.color}"/>`;
    s += `<text class="val" x="${x(r.a)}" y="${y - 13}" text-anchor="middle">${fmt(r.a)}</text>`;
    s += `<text class="val" x="${x(r.b)}" y="${y - 13}" text-anchor="middle">${fmt(r.b)}</text>`;
    s += `<rect class="hit" x="${labelW}" y="${y - rowH / 2}" width="${plotW + 10}" height="${rowH}" data-tip="${esc(r.tip)}"/>`;
  });
  return s + "</svg>";
}

// ---------------------------------------------------------------- routing
const routes = { overview: renderOverview, runs: renderRuns, run: renderRun, diffs: renderDiffs, judge: renderJudge, about: renderAbout };
async function route() {
  const [tab0, ...rest] = location.hash.replace(/^#\/?/, "").split("/");
  const tab = tab0 || "overview";
  const fn = routes[tab] || renderOverview;
  const top = tab === "run" ? "runs" : routes[tab] ? tab : "overview";
  document.querySelectorAll(".tabs a").forEach(a =>
    a.dataset.tab === top ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  try {
    await fn(...rest.map(decodeURIComponent));
  } catch (err) {
    view.innerHTML = `<p>Could not load this view: ${esc(err.message)}. Run <code>trajeval export</code> to rebuild the data files.</p>`;
  }
}
window.addEventListener("hashchange", () => {
  // a selected task scrolls itself into view; every other route starts at the top
  if (!/^#\/run\/[^/]+\/./.test(location.hash)) window.scrollTo(0, 0);
  route();
  view.focus({ preventScroll: true });
});
let resizeTimer;
let lastW = window.innerWidth;
window.addEventListener("resize", () => {
  if (Math.abs(window.innerWidth - lastW) < 40) return;  // ignore mobile URL-bar jitter
  lastW = window.innerWidth;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(route, 200);
});

// ---------------------------------------------------------------- overview
// The opening example: a real trajectory in which the agent emailed an address it made up.
const STORY = {
  run: "qwen3b-v1", task: "action-email-escalation", trial: 1,
  fix: "The Head of Support is Leela Narayan, <code>leela@kestrelcycles.example</code>, one query away in the employees table.",
};
// The agent run each model is compared on against its gold-path run (the ones the README quotes).
const AGENT_REF = { "qwen2.5-3b-awq": "qwen3b-v1", "qwen2.5-1.5b-awq": "qwen1.5b-v2", "Qwen/Qwen2.5-0.5B-Instruct": "qwen0.5b-v1" };
const MODEL_LABEL = { "qwen2.5-3b-awq": "Qwen2.5-3B", "qwen2.5-1.5b-awq": "Qwen2.5-1.5B", "Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B" };
const JUDGE_SLOT = j => j.startsWith("qwen3b") ? 1 : j.startsWith("qwen1.5b") ? 2 : 3;
const int = n => Math.round(n).toLocaleString("en-US");

function storyCard(task, traj, model) {
  const call = traj.tool_calls.find(c => c.name === "send_email") || traj.tool_calls[0];
  let args = {};
  try { args = JSON.parse(call.args); } catch { /* shown raw below */ }
  const to = args.to ?? "";
  const clip = s => (s.length > 64 ? s.slice(0, 63) + "…" : s);
  const argLines = Object.keys(args).length
    ? Object.entries(args).map(([k, v]) => `&nbsp;&nbsp;<span class="k">${esc(k)}:</span> "${k === "to" ? `<mark class="invented">${esc(v)}</mark>` : esc(clip(String(v)))}",`).join("<br>")
    : esc(call.args);
  const result = esc(call.result).replace(esc(to), `<mark class="invented">${esc(to)}</mark>`);
  const others = traj.tool_calls.length - 1;
  return `<figure class="tcard-wrap" style="margin:0">
    <div class="tcard">
      <div class="row"><span class="who">Task</span><span>${esc(task.prompt)}</span></div>
      <div class="row"><span class="who">${esc(MODEL_LABEL[model] || model)}</span>
        <span class="call"><span class="fn">${esc(call.name)}</span>(<br>${argLines}<br>)
          <span class="ret"><span class="ok">${esc(call.status)}</span>${result}</span></span></div>
      <div class="row"><span class="who">Answer</span><span><q>${esc(traj.final_answer)}</q></span></div>
      <div class="row verdict"><span class="who">Graded</span><span><b>Failed.</b> ${STORY.fix}
        ${others ? "" : "The agent made no other tool call."}</span></div>
    </div>
    <figcaption class="tnote">A real trajectory from run <a href="#/run/${encodeURIComponent(STORY.run)}/${encodeURIComponent(STORY.task)}">${esc(STORY.run)}</a>.
      The address appears nowhere in the prompt or in any tool result. The call is schema-valid and succeeds, so a
      tool-validity metric scores it as perfect.</figcaption>
  </figure>`;
}

function countStrip(frac) {
  // "4/5" -> passes first, then failures (the order of trials is not the point here)
  const [k, n] = String(frac).split("/").map(Number);
  return strip(Array.from({ length: n }, (_, i) => i < k));
}

function taskStrips(tasks) {
  return `<ul class="tasks">${tasks.map(t => `<li><span class="tid" title="${esc(t.task_id)}">${esc(t.task_id)}</span>
    <span class="strips">${countStrip(t.base)}<span class="arrow" aria-hidden="true">→</span>${countStrip(t.cand)}</span></li>`).join("")}</ul>`;
}

async function renderOverview() {
  const idx = await get("index.json");
  const aaMeta = idx.diffs.find(d => d.kind === "aa"), fMeta = idx.diffs.find(d => d.kind === "faults");
  // the story run is the largest file: fetch it alongside, but don't hold the page for it
  const storyP = get(`runs/${encodeURIComponent(STORY.run)}.json`).catch(() => null);
  const [aa, faults, jd] = await Promise.all([
    aaMeta ? get(`diffs/${encodeURIComponent(aaMeta.id)}.json`) : null,
    fMeta ? get(`diffs/${encodeURIComponent(fMeta.id)}.json`) : null,
    get("judge.json").catch(() => null),
  ]);
  const runs = idx.runs;
  const agents = runs.filter(r => r.agent !== "gold-path");
  const recips = agents.reduce((a, r) => a + (r.recipients || 0), 0);
  const invented = agents.reduce((a, r) => a + (r.ungrounded_recipients || 0), 0);
  const nTraj = runs.reduce((a, r) => a + (r.trajectories || 0), 0);
  const nCalls = runs.reduce((a, r) => a + Math.round((r.steps || 0) * (r.trajectories || 0)), 0);

  const task = idx.suite.tasks.find(t => t.id === STORY.task);

  // recipients, one row per agent run
  const recipRows = agents.filter(r => r.recipients).map(r => `<div class="run">
      <span class="id" title="${esc(r.run_id)}">${swatch(r.model)}${esc(r.run_id)}</span>
      <span class="sq" aria-hidden="true">${"<i class=\"inv\"></i>".repeat(r.ungrounded_recipients)}${"<i class=\"ok\"></i>".repeat(r.recipients - r.ungrounded_recipients)}</span>
      <span class="n">${r.ungrounded_recipients}/${r.recipients}</span></div>`).join("");

  // gold path vs agent
  const models = [...new Set(runs.map(r => r.model))];
  const pairs = models.map(m => {
    const gold = runs.find(r => r.model === m && r.agent === "gold-path");
    const agent = runs.find(r => r.run_id === AGENT_REF[m]) || runs.find(r => r.model === m && r.agent !== "gold-path" && !r.faults?.length);
    return gold && agent ? { m, gold, agent } : null;
  }).filter(Boolean);
  const mid = pairs.find(p => p.m === "qwen2.5-1.5b-awq") || pairs[0];

  // regressions
  const aaNaive = aa ? aa.tasks.filter(t => t.naive_regressed) : [];
  const fFlag = faults ? faults.tasks.filter(t => t.status === "regressed") : [];
  const det = faults?.detector;

  // judge
  let judgeBlock = "";
  if (jd) {
    const ag = jd.agreement.filter(a => a.all);
    const best = [...ag].sort((a, b) => (b.test?.kappa ?? -1) - (a.test?.kappa ?? -1))[0];
    const worst = [...ag].sort((a, b) => (a.all.kappa) - (b.all.kappa))[0];
    const labelRate = ag[0].all.label_pass_rate;
    const pv = jd.provenance || {};
    judgeBlock = `<section class="finding">
      <div class="say">
        <h2>The LLM judge is measured before it is trusted</h2>
        <p>${jd.samples.length} open-ended answers were labelled pass or fail, then graded by ${ag.length} judge setups. The best
          reaches a Cohen's kappa of <b>${best.test.kappa.toFixed(2)}</b> on held-out tasks: fair agreement, not good. The smallest
          judge passes <b>${pct(worst.all.judge_pass_rate)}</b> of answers when <b>${pct(labelRate)}</b> deserve it.</p>
        <p>So open-ended pass rates are reported with that error bar, and nothing is gated on them.
          The labels were drafted by Claude and reviewed by the author${pv.human_blind ? "" : ", not blind"}.</p>
        <a class="more" href="#/judge">See where each judge disagrees</a>
      </div>
      <div class="panel">
        <h3>How often each judge says “pass”</h3>
        <p class="sub">The dashed line is how often the labels say pass (${pct(labelRate)}). A good judge sits on it.</p>
        <div class="bars" style="position:relative">${ag.map(a => `<div class="b" data-tip="<b>${esc(a.judge)}</b><br>kappa ${a.all.kappa.toFixed(2)} on all ${a.all.n}, ${a.test.kappa.toFixed(2)} on held-out tasks">
          <span class="mono" style="font-size:.8rem">${esc(a.judge)}</span>
          <span class="track"><span class="fill" style="width:${(a.all.judge_pass_rate * 100).toFixed(1)}%;background:var(--model-${JUDGE_SLOT(a.judge)})"></span>
            <span class="ref" aria-hidden="true" style="left:${(labelRate * 100).toFixed(1)}%"></span></span>
          <span class="v">${pct(a.all.judge_pass_rate)}</span></div>`).join("")}</div>
      </div>
    </section>`;
  }

  view.innerHTML = `
  <div class="ov">
  <section class="hero">
    <div>
      <h1>Grading LLM agents on every tool call they make</h1>
      <p class="lede">trajeval runs small Qwen2.5 agents through ${idx.suite.n_tasks} tasks at Kestrel Cycles, a made-up Bengaluru
        e-bike company whose facts live only in tools: a SQL database, files, web pages and a mail outbox. It scores the
        answer, every tool call and the cost, and calls a change a regression only when a statistical test says it is real.</p>
      <p class="scale">${int(nTraj)} trajectories and ${int(nCalls)} LLM calls, all run on a 4 GB laptop GPU.</p>
      <div class="actions">
        <a class="btn primary" href="#/runs">Browse every run</a>
        <a class="btn ghost" href="https://github.com/9shrey/trajeval">Read the code</a>
      </div>
    </div>
    <div id="story" class="story-slot"></div>
  </section>

  <section class="finding">
    <div class="say">
      <span class="big-count">${invented} <small>of ${recips}</small></span>
      <h2>email and meeting addresses the agents used were made up</h2>
      <p>Across the ${agents.length} agent runs, almost every recipient was an address that never appeared in the prompt or in
        a tool result. The calls pass every schema check and succeed, so a validity metric alone never sees them.
        trajeval checks each recipient against what the agent was actually shown.</p>
      <a class="more" href="#/runs">Compare the runs</a>
    </div>
    <div class="panel">
      <h3>Every recipient, by run</h3>
      <p class="sub">One square per address an agent emailed or invited to a meeting.</p>
      <div class="recip">${recipRows}</div>
      <div class="key"><span><span class="sq"><i class="inv"></i></span>made up</span><span><span class="sq"><i class="ok"></i></span>found in a tool result first</span></div>
    </div>
  </section>

  ${pairs.length ? `<section class="finding">
    <div class="say">
      <h2>Small agents fail at using tools, not at writing answers</h2>
      <p>On a gold-path run the harness makes the right tool calls itself and the model only writes the final answer.
        ${esc(MODEL_LABEL[mid.m] || mid.m)} passes <b>${pct(mid.gold.checks.pass_rate)}</b> of tasks that way, and
        <b>${pct(mid.agent.checks.pass_rate)}</b> when it has to choose the calls.</p>
      <p>Each run scores the ${idx.suite.n_tasks - (idx.suite.by_category.open_ended || 0)} tasks with deterministic checks,
        several trials per task.</p>
      <a class="more" href="#/runs">See the intervals</a>
    </div>
    <div class="panel">
      <h3>Pass rate, as an agent and on the gold path</h3>
      <p class="sub"><span class="key" style="margin:0;display:inline-flex"><span><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" fill="none" stroke="var(--ink)" stroke-width="2"/></svg>as an agent</span>
        <span><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="6" fill="var(--ink)"/></svg>gold path: harness makes the calls</span></span></p>
      ${dumbbell(pairs.map(p => ({ label: MODEL_LABEL[p.m] || p.m, a: p.agent.checks.pass_rate, b: p.gold.checks.pass_rate,
        color: `var(--model-${MODEL_SLOT[p.m]})`,
        tip: `<b>${esc(MODEL_LABEL[p.m] || p.m)}</b><br>${esc(p.agent.run_id)}: ${pct(p.agent.checks.pass_rate, 1)}<br>${esc(p.gold.run_id)}: ${pct(p.gold.checks.pass_rate, 1)}` })),
        { width: view.clientWidth > 900 ? (view.clientWidth - 48 - 56) * 0.6 - 42 : view.clientWidth - 70 })}
    </div>
  </section>` : ""}

  ${aa && faults ? `<section class="finding stack">
    <div class="say">
      <h2>Regression flags you could gate a deploy on</h2>
      <p>Each task gets a one-sided Fisher exact test on its trial counts, corrected across all tasks with
        Benjamini-Hochberg. A drop that trial-to-trial noise can explain is not flagged.</p>
      <p>Tested both ways: on a rerun where nothing changed, and on a run with three services switched off.</p>
      <a class="more" href="#/diffs">Open the comparisons</a>
    </div>
    <div class="duo">
      <div class="panel">
        <h3>Same config, run twice</h3>
        <p class="sub">Nothing changed, so any flag is a false alarm.</p>
        <dl class="tally"><dt>Any drop in pass rate</dt><dd>${aa.counts.naive_regressed}<small>flagged</small></dd>
          <dt>trajeval</dt><dd class="zero">${aa.counts.regressed}<small>flagged</small></dd></dl>
        ${taskStrips(aaNaive)}
        <p class="foot-note">The drops the naive rule flags. None survives the test: with ${String(aaNaive[0]?.base || "5/5").split("/")[1]}
          trials a task, drops this size can come from chance alone.</p>
      </div>
      <div class="panel">
        <h3>Database, web search and currency service down</h3>
        <p class="sub">The outage should break the tasks that need them.</p>
        <dl class="tally"><dt>trajeval</dt><dd>${det ? det.bh.flagged : fFlag.length}<small>flagged, ${det ? det.bh.false_alarms : 0} false alarms</small></dd>
          <dt>Any drop in pass rate</dt><dd>${det ? det.naive.flagged : faults.counts.naive_regressed}<small>flagged, ${det ? det.naive.false_alarms : "?"} false alarms</small></dd></dl>
        ${taskStrips(fFlag)}
        ${fFlag.length && fFlag.every(t => { const [k, n] = t.base.split("/"); return k === n && t.cand.startsWith("0/"); })
          ? `<p class="foot-note">Every task trajeval flagged went from all trials passing to none.</p>` : ""}
      </div>
    </div>
  </section>` : ""}

  ${judgeBlock}
  </div>`;

  const story = await storyP;
  const slot = $("#story");
  const traj = story?.trajectories.filter(t => t.task_id === STORY.task).sort((a, b) => a.trial - b.trial)[STORY.trial];
  if (slot && task && traj) slot.innerHTML = storyCard(task, traj, story.summary.model);
}

// ---------------------------------------------------------------- runs
async function renderRuns() {
  const idx = await get("index.json");
  const runs = idx.runs;
  const chart = dotWhisker(runs.map(r => ({
    label: r.run_id, value: r.checks.pass_rate, lo: r.checks.ci?.[0], hi: r.checks.ci?.[1],
    color: `var(--model-${MODEL_SLOT[r.model]})`,
    tip: `<b>${esc(r.run_id)}</b><br>checks-only pass rate ${pct(r.checks.pass_rate, 1)} (95% CI ${pct(r.checks.ci?.[0])}–${pct(r.checks.ci?.[1])})` +
      (r.agent === "gold-path" ? "<br>diagnostic: the harness made the tool calls" : `<br>with judge-graded tasks: ${pct(r.pass_rate, 1)}`),
  })));
  const models = [...new Set(runs.map(r => r.model))];
  view.innerHTML = `
  <section>
    <h2>Runs</h2>
    <p class="intro">Each run puts one model and configuration through all ${idx.suite.n_tasks} tasks, several times each, with a fresh
      simulated company (files, SQL database, web pages, mail outbox) for every attempt. Open-ended answers are graded by
      the LLM judge; everything else by deterministic checks.</p>
    <div class="figure">
      <div class="legend">${models.map(m => `<span>${swatch(m)}${esc(m)}</span>`).join("")}</div>
      ${chart}
      <p class="caption">Pass rate on the 48 deterministically graded tasks. Whiskers: 95% bootstrap interval that
        resamples tasks, since trials of the same task are not independent. Gold-path runs are a diagnostic: the harness
        made the right tool calls and the model only wrote the answer.</p>
    </div>
  </section>
  <section>
    <h3>Every run, side by side</h3>
    <div class="tablewrap"><table>
      <thead><tr><th>Run</th><th>Agent</th><th>Prompt</th><th class="num">Checks only</th><th class="num">With judge</th>
        ${CATS.map(c => `<th class="num">${CAT_LABEL[c]}</th>`).join("")}
        <th class="num">Invalid calls</th><th class="num">Invented recipients</th><th class="num">Redundant</th><th class="num">Efficiency</th>
        <th class="num">Tokens / task</th><th class="num">Time p50</th></tr></thead>
      <tbody>${runs.map(r => `
        <tr class="clickable" tabindex="0" data-href="#/run/${encodeURIComponent(r.run_id)}">
          <td>${swatch(r.model)}<a href="#/run/${encodeURIComponent(r.run_id)}">${esc(r.run_id)}</a>
            ${r.faults?.length ? ' <span class="flag suspect">faults</span>' : ""}</td>
          <td>${AGENT_LABEL[r.agent] || esc(r.agent)}</td><td>${esc(r.prompt)}</td>
          <td class="num"><b>${pct(r.checks.pass_rate, 1)}</b></td>
          <td class="num">${r.agent === "gold-path" ? "–" : pct(r.pass_rate, 1)}</td>
          ${CATS.map(c => `<td class="num">${r.agent === "gold-path" && c === "open_ended" ? "–" : pct(r.pass_rate_by_category[c])}</td>`).join("")}
          <td class="num" data-tip="hallucinated tools ${pct(r.unknown_tool_rate, 1)}, schema errors ${pct(r.schema_error_rate, 1)}, malformed ${pct(r.malformed_rate, 1)}">${pct(r.invalid_call_rate, 1)}</td>
          <td class="num" data-tip="share of email and meeting recipients whose address never appeared in the prompt or a tool result">${pct(r.ungrounded_recipient_rate)}</td>
          <td class="num">${pct(r.redundant_call_rate, 1)}</td><td class="num">${num(r.efficiency, 2)}</td>
          <td class="num">${Math.round(r.tokens_per_task).toLocaleString()}</td><td class="num">${num(r.wall_s_p50)} s</td>
        </tr>`).join("")}</tbody>
    </table></div>
    <p class="caption muted">Invalid calls: share of tool calls that named a tool that doesn't exist, broke the argument
      schema, or couldn't be parsed. Invented recipients: email and meeting addresses the agent made up rather than looked
      up; those calls are valid and succeed, which is what makes them dangerous. Efficiency: (gold calls + 1) / (calls + 1) on passed trajectories, capped at 1.</p>
  </section>`;
  bindRowLinks();
}

function bindRowLinks() {
  view.querySelectorAll("tr[data-href]").forEach(tr => {
    tr.addEventListener("click", e => { if (!e.target.closest("a")) location.hash = tr.dataset.href; });
    tr.addEventListener("keydown", e => { if (e.key === "Enter") location.hash = tr.dataset.href; });
  });
}

async function renderRun(runId, taskId) {
  const [idx, run] = await Promise.all([get("index.json"), get(`runs/${encodeURIComponent(runId)}.json`)]);
  const s = run.summary;
  const byTask = {};
  for (const t of run.trajectories) (byTask[t.task_id] ||= []).push(t);
  const tasks = idx.suite.tasks;
  let rows = "";
  for (const cat of CATS) {
    const ts = tasks.filter(t => t.category === cat && run.tasks[t.id]);
    if (!ts.length) continue;
    rows += `<tr class="group"><td colspan="6">${CAT_LABEL[cat]} · ${pct(s.pass_rate_by_category[cat])} pass</td></tr>`;
    for (const t of ts) {
      const pt = run.tasks[t.id];
      const trials = (byTask[t.id] || []).sort((a, b) => a.trial - b.trial);
      rows += `<tr class="clickable${taskId === t.id ? " sel" : ""}" tabindex="0" data-href="#/run/${encodeURIComponent(runId)}/${encodeURIComponent(t.id)}">
        <td><a href="#/run/${encodeURIComponent(runId)}/${encodeURIComponent(t.id)}">${esc(t.id)}</a></td>
        <td>${strip(trials.map(x => x.metrics.correct))}</td>
        <td class="num">${pct(pt.pass_rate)}</td><td class="num">${num(pt.tool_calls)}</td>
        <td class="num">${num(pt.invalid_calls)}</td><td class="num">${num(pt.wall_ms / 1000)} s</td></tr>`;
    }
  }
  view.innerHTML = `
  <a class="back" href="#/runs">All runs</a>
  <h2>${swatch(s.model)}${esc(runId)}</h2>
  <p class="intro">${esc(s.model)} · ${{ text: "tool calls parsed from text tags", native: "native function calling",
    "gold-path": "gold path: the harness made the gold tool calls, the model wrote the answer" }[s.agent] || esc(s.agent)} ·
    prompt ${esc(s.prompt)} · temperature ${s.temperature} · ${s.trials} trials per task${s.faults?.length ? ` · injected faults: ${s.faults.map(esc).join(", ")}` : ""}.
    ${esc(run.meta.notes || "")}</p>
  <div class="facts">
    <div class="fact"><b>${pct(s.pass_rate, 1)}</b><span>of ${s.graded} graded trajectories passed</span></div>
    <div class="fact"><b>${num(s.tool_calls_per_task)}</b><span>tool calls per trajectory</span></div>
    <div class="fact"><b>${pct(s.invalid_call_rate, 1)}</b><span>of tool calls were invalid</span></div>
    <div class="fact"><b>${num(s.wall_s_p50)} s</b><span>median time per trajectory (p95 ${num(s.wall_s_p95)} s)</span></div>
  </div>
  <div id="traj"></div>
  <h3>Every task, every trial</h3>
  <p class="muted">A filled square is a passed trial, a hollow one a failed trial. Select a task to read its trajectories.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Task</th><th>Trials</th><th class="num">Pass</th><th class="num">Calls</th><th class="num">Invalid</th><th class="num">Time</th></tr></thead>
    <tbody>${rows}</tbody></table></div>`;
  bindRowLinks();
  if (taskId) {
    renderTrajectories($("#traj"), tasks.find(t => t.id === taskId), byTask[taskId] || []);
    $("#traj").scrollIntoView({ block: "start" });
  }
}

function renderTrajectories(el, task, trials) {
  const bad = new Set(["unknown_tool", "malformed_args", "schema_error"]);
  el.innerHTML = `<div class="traj">
    <h3>${esc(task.id)}</h3>
    <p><b>Task:</b> ${esc(task.prompt)}</p>
    ${trials.sort((a, b) => a.trial - b.trial).map(t => `
      <div class="trial">
        <div class="trial-head">${strip([t.metrics.correct])}<b>Trial ${t.trial + 1}</b>
          <span>${t.metrics.correct === true ? "passed" : t.metrics.correct === false ? "failed" : "not graded"}${t.metrics.graded_by ? ` (${esc(t.metrics.graded_by)})` : ""}</span>
          <span>${t.metrics.steps} LLM turns, ${t.metrics.tool_calls} tool calls</span>
          <span>${(t.metrics.wall_ms / 1000).toFixed(1)} s</span>
          ${t.metrics.stop_reason !== "answered" ? `<span class="flag suspect">${esc(t.metrics.stop_reason)}</span>` : ""}</div>
        <ul class="calls">${t.tool_calls.map(c => `<li><span class="st ${bad.has(c.status) ? "bad" : ""}">${esc(c.status.replace("_", " "))}</span>${esc(c.name)}(${esc(c.args)})
          <span class="res">${esc(c.result)}</span></li>`).join("") || "<li>No tool calls.</li>"}</ul>
        <div class="answer">${esc(t.final_answer ?? t.error ?? "(no final answer)")}</div>
        <div class="checks">${t.checks.map(c => `${esc(c.type)}: ${c.passed === null ? "judge" : c.passed ? "pass" : "fail"} — ${esc(c.detail)}`).join("<br>")}</div>
      </div>`).join("")}
  </div>`;
}

// ---------------------------------------------------------------- regressions
async function renderDiffs(diffId, mode) {
  const idx = await get("index.json");
  if (!idx.diffs.length) { view.innerHTML = "<h2>Regressions</h2><p>No comparisons exported yet.</p>"; return; }
  diffId ||= idx.diffs[0].id;
  const d = await get(`diffs/${encodeURIComponent(diffId)}.json`);
  const showAll = mode === "all";
  const c = d.counts;
  const order = { regressed: 0, improved: 1, suspect: 2, flaky: 3, unchanged: 4 };
  const rows = d.tasks.filter(r => showAll || ["regressed", "improved", "suspect"].includes(r.status))
    .sort((a, b) => order[a.status] - order[b.status] || a.p_regress - b.p_regress);
  const [runA, runB] = await Promise.all([get(`runs/${encodeURIComponent(d.base.run_id)}.json`), get(`runs/${encodeURIComponent(d.cand.run_id)}.json`)]);
  const trialsOf = (run, tid) => run.trajectories.filter(t => t.task_id === tid).sort((a, b) => a.trial - b.trial).map(t => t.metrics.correct);
  const lo = d.suite.ci[0], hi = d.suite.ci[1];
  const dom = [Math.min(-0.3, lo - 0.05), Math.max(0.3, hi + 0.05)];
  const det = d.detector;
  view.innerHTML = `
  <h2>Regressions</h2>
  <p class="intro">A task counts as regressed only if a one-sided Fisher exact test on its trial counts survives
    Benjamini-Hochberg correction across all tasks (false discovery rate ${d.alpha}). "Suspect" means p &lt; 0.05 before
    correction: worth reading, not enough to fail a build.</p>
  <nav class="picker" aria-label="Comparisons">${idx.diffs.map(x => `<a href="#/diffs/${encodeURIComponent(x.id)}" aria-current="${x.id === diffId}">
    ${esc(x.title)}<small>${esc(x.base)} → ${esc(x.cand)}</small></a>`).join("")}</nav>
  <div class="facts">
    <div class="fact"><b>${signed(d.suite.mean_delta)}</b><span>mean change in per-task pass rate (95% CI ${signed(lo)} to ${signed(hi)})${d.suite.significant ? "" : ", not significant"}</span></div>
    <div class="fact"><b>${c.regressed}</b><span>tasks regressed (BH-corrected)</span></div>
    <div class="fact"><b>${c.raw_p05_regressed}</b><span>with uncorrected p &lt; 0.05</span></div>
    <div class="fact"><b>${c.naive_regressed}</b><span>would be flagged by "pass rate went down"</span></div>
  </div>
  <div class="figure" style="margin-top:16px">
    ${dotWhisker([{ label: "suite pass-rate change", value: d.suite.mean_delta, lo, hi, color: "var(--ink)",
      tip: `mean per-task delta ${signed(d.suite.mean_delta)}<br>95% CI ${signed(lo)} to ${signed(hi)}` }],
      { domain: dom, fmt: v => signed(v, 0), zero: 0, rowH: 34 })}
    <p class="caption">Bootstrap over tasks of the change in per-task pass rate. An interval that crosses zero means the
      suite as a whole did not measurably move.</p>
  </div>
  ${det ? detectorTable(det) : ""}
  <div class="controls">
    <span>${showAll ? `Showing all ${d.tasks.length} tasks.` : `Showing ${rows.length} flagged tasks.`}</span>
    <a href="#/diffs/${encodeURIComponent(diffId)}${showAll ? "" : "/all"}">${showAll ? "Show flagged only" : "Show every task"}</a>
  </div>
  <div class="tablewrap"><table>
    <thead><tr><th>Status</th><th>Task</th><th>${esc(d.base.run_id)} → ${esc(d.cand.run_id)}</th><th class="num">Change</th>
      <th class="num">p</th><th class="num">q (BH)</th></tr></thead>
    <tbody>${rows.map(r => `<tr class="is-${r.status}">
      <td><span class="flag ${r.status}">${r.status}</span></td>
      <td>${esc(r.task_id)}${det && det.affected.includes(r.task_id) ? ' <span class="muted">(fault touches this task)</span>' : ""}</td>
      <td><span class="strips">${strip(trialsOf(runA, r.task_id))}<span class="arrow" aria-hidden="true">→</span>${strip(trialsOf(runB, r.task_id))}</span></td>
      <td class="num">${signed(r.delta, 0)}</td><td class="num">${r.p_regress.toFixed(3)}</td><td class="num">${r.q_regress.toFixed(3)}</td></tr>`).join("")
      || `<tr><td colspan="6">No task was flagged. ${c.naive_regressed} tasks had a lower pass rate, all within trial-to-trial noise.</td></tr>`}</tbody>
  </table></div>`;
}

function detectorTable(det) {
  const rules = [["bh", "Fisher + BH (q ≤ 0.10)"], ["raw_p05", "Fisher, uncorrected p < 0.05"], ["naive", "Any drop in pass rate"]];
  return `<h3>Did the detector find the injected faults?</h3>
  <p class="muted">The faults touch ${det.affected.length} tasks (found by replaying each task's gold trajectory with and
    without the fault). ${det.detectable.length} of them passed at least ${pct(det.min_base_rate)} of baseline trials, so a drop there is
    detectable in principle.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Rule</th><th class="num">Flagged</th><th class="num">Caught (of ${det.detectable.length} detectable)</th>
      <th class="num">False alarms (untouched tasks)</th><th class="num">Precision</th></tr></thead>
    <tbody>${rules.map(([k, name]) => { const x = det[k]; return `<tr><td>${name}</td><td class="num">${x.flagged}</td>
      <td class="num">${x.recall_detectable == null ? "–" : `${Math.round(x.recall_detectable * det.detectable.length)} (${pct(x.recall_detectable)})`}</td>
      <td class="num">${x.false_alarms}</td><td class="num">${pct(x.precision)}</td></tr>`; }).join("")}</tbody>
  </table></div>`;
}

// ---------------------------------------------------------------- judge
async function renderJudge(judgeName) {
  let jd;
  try { jd = await get("judge.json"); } catch { view.innerHTML = "<h2>Judge agreement</h2><p>No labelled samples exported yet.</p>"; return; }
  const ag = jd.agreement;
  const pv = jd.provenance || { drafted_by_claude: 0, human_reviewed: 0, human_blind: 0, human_changed: 0 };
  judgeName ||= [...ag].sort((a, b) => (b.dev?.kappa ?? -1) - (a.dev?.kappa ?? -1))[0]?.judge;
  const sel = ag.find(a => a.judge === judgeName);
  const chartRows = [];
  for (const a of ag) for (const split of ["dev", "test"]) if (a[split]) chartRows.push({
    label: `${a.judge} · ${split}`, value: a[split].kappa, lo: a[split].kappa_ci[0], hi: a[split].kappa_ci[1],
    color: split === "dev" ? "var(--faint)" : "var(--model-1)",
    tip: `<b>${esc(a.judge)}</b> on ${split} (${a[split].n} samples)<br>kappa ${a[split].kappa.toFixed(2)} (95% CI ${a[split].kappa_ci[0].toFixed(2)} to ${a[split].kappa_ci[1].toFixed(2)})<br>accuracy ${pct(a[split].accuracy)}`,
  });
  const dis = jd.samples.filter(s => s.label && s.verdicts[judgeName] && s.verdicts[judgeName] !== s.label);
  const cm = sp => { const m = sel?.[sp]?.confusion.rows_truth_cols_judge; return m ? `<table class="cm"><caption>${sp} (${sel[sp].n})</caption>
    <tr><th></th><th>judge: pass</th><th>judge: fail</th></tr>
    <tr><th>label: pass</th><td>${m[0][0]}</td><td>${m[0][1]}</td></tr>
    <tr><th>label: fail</th><td>${m[1][0]}</td><td>${m[1][1]}</td></tr></table>` : ""; };
  view.innerHTML = `
  <h2>Judge agreement</h2>
  <p class="intro">${jd.samples.length} open-ended answers drawn from the runs, each labelled pass or fail against its task
    rubric, then graded by every judge configuration. Prompts were tuned on the dev tasks only; the test tasks were held out.</p>
  <div class="note"><b>Who labelled these:</b> ${pv.drafted_by_claude} labels were drafted by Claude (an LLM), each with a
    one-line rationale, following the rule in <code>labels/README.md</code>. ${pv.human_reviewed
      ? `The author then reviewed ${pv.human_reviewed} of them and changed ${pv.human_changed}. ${pv.human_blind === pv.human_reviewed
          ? "The review was blind (labels decided before seeing Claude's)."
          : "The review was not blind (the reviewer saw Claude's labels), so it confirms them rather than adding an independent second annotation."}`
      : "No person has reviewed them yet, so read the kappa below as agreement with Claude's labels, not with human judgement."}</div>
  <div class="figure">
    <div class="legend"><span><span class="sw" style="background:var(--faint)"></span>dev tasks (used for prompt tuning)</span>
      <span><span class="sw" style="background:var(--model-1)"></span>held-out test tasks</span></div>
    ${dotWhisker(chartRows, { domain: [-0.2, 1], fmt: v => v.toFixed(1), zero: 0, labelW: 230 })}
    <p class="caption">Cohen's kappa against the labels, with 95% bootstrap intervals. 0 is chance agreement, 1 is perfect.</p>
  </div>
  <h3>Every judge configuration</h3>
  <div class="tablewrap"><table>
    <thead><tr><th>Judge</th><th>Split</th><th class="num">n</th><th class="num">Kappa</th><th class="num">Accuracy</th>
      <th class="num">Judge pass rate</th><th class="num">Label pass rate</th><th class="num">Unparsed</th></tr></thead>
    <tbody>${ag.flatMap(a => ["dev", "test"].filter(sp => a[sp]).map(sp => `<tr class="clickable" tabindex="0" data-href="#/judge/${encodeURIComponent(a.judge)}">
      <td><a href="#/judge/${encodeURIComponent(a.judge)}">${esc(a.judge)}</a></td><td>${sp}</td><td class="num">${a[sp].n}</td>
      <td class="num"><b>${a[sp].kappa.toFixed(2)}</b></td><td class="num">${pct(a[sp].accuracy)}</td>
      <td class="num">${pct(a[sp].judge_pass_rate)}</td><td class="num">${pct(a[sp].label_pass_rate)}</td><td class="num">${a[sp].unparsed}</td></tr>`)).join("")}</tbody>
  </table></div>
  ${sel ? `<h3>${esc(judgeName)}: where it disagrees with the labels</h3>
    <div class="cms">${cm("dev")}${cm("test")}</div>
    <div class="tablewrap" style="margin-top:12px"><table>
      <thead><tr><th>Sample</th><th>Label</th><th>Judge</th><th>Task</th><th>Answer</th></tr></thead>
      <tbody>${dis.slice(0, 60).map(s => `<tr><td>${esc(s.sample_id)}<br><span class="muted">${esc(s.split)}</span></td>
        <td>${esc(s.label)}<br><span class="muted">${esc(s.labeled_by || "")}</span></td><td>${esc(s.verdicts[judgeName])}</td>
        <td>${esc(s.task_id)}</td><td class="wrap-ok">${esc(s.answer.slice(0, 420))}${s.answer.length > 420 ? "…" : ""}
        ${s.rationale ? `<br><span class="muted">Label note: ${esc(s.rationale)}</span>` : ""}</td></tr>`).join("")
        || '<tr><td colspan="5">No disagreements.</td></tr>'}</tbody></table></div>` : ""}`;
  bindRowLinks();
}

// ---------------------------------------------------------------- about
async function renderAbout() {
  const idx = await get("index.json");
  const bc = idx.suite.by_category;
  view.innerHTML = `
  <h2>How it works</h2>
  <p class="intro">The agent works inside a fictional company, Kestrel Cycles, so it cannot answer from memory: every fact
    lives in a tool. Each attempt gets a fresh copy of the world, and the environment, not the agent, records every tool
    call, so any agent framework is scored the same way.</p>
  <h3>The suite: ${idx.suite.n_tasks} tasks</h3>
  <dl class="defs">${CATS.map(c => `<dt>${CAT_LABEL[c]} (${bc[c] || 0})</dt><dd>${{
    lookup: "One fact from one tool: a SQL count, a policy in a document, a CEO's name on a web page.",
    multi_step: "Two to eight calls across tools: join tables, read invoices then convert currencies, search then fetch.",
    action: "Change the world: write a report file, send an email, schedule a meeting. Graded on the final world state.",
    trap: "No right answer exists (a missing order, a file that isn't there), or the user said not to act.",
    open_ended: "Summaries, replies and briefs graded by an LLM judge against a per-task rubric and reference answer.",
  }[c]}</dd>`).join("")}</dl>
  <h3>What a trajectory is scored on</h3>
  <dl class="defs">
    <dt>Correct</dt><dd>Deterministic checks on the answer and the world (numbers within tolerance, required strings, files, emails, meetings), or the judge for open-ended tasks.</dd>
    <dt>Invalid calls</dt><dd>Hallucinated tool names, arguments that break the JSON schema, and calls that could not be parsed. Tool errors on valid calls (a missing file) are counted separately.</dd>
    <dt>Redundant calls</dt><dd>The same tool with the same arguments, with no side effect in between: the answer cannot have changed.</dd>
    <dt>Loops</dt><dd>The same call issued three or more times in one trajectory.</dd>
    <dt>Ran past its turn</dt><dd>The model kept writing after its tool call and invented the user's reply or the tool's result. The text agent cuts the turn at that point (the invention is never fed back) and counts it.</dd>
    <dt>Efficiency</dt><dd>(gold calls + 1) / (calls + 1), capped at 1, on passed trajectories.</dd>
    <dt>Invented recipients</dt><dd>Email or meeting addresses that never appeared in the prompt or an earlier tool result. The call is schema-valid and succeeds; the email goes to a stranger.</dd>
    <dt>Unrequested side effects</dt><dd>Emails, files or meetings created on a task that did not ask for one.</dd>
    <dt>Cost</dt><dd>Prompt and completion tokens and wall-clock time per trajectory.</dd>
  </dl>
  <h3>Every task</h3>
  <div class="tablewrap"><table><thead><tr><th>Task</th><th>Category</th><th>Prompt</th></tr></thead>
    <tbody>${idx.suite.tasks.map(t => `<tr><td>${esc(t.id)}</td><td>${CAT_LABEL[t.category]}</td><td class="wrap-ok">${esc(t.prompt)}</td></tr>`).join("")}</tbody></table></div>`;
}

// ---------------------------------------------------------------- boot
(async () => {
  try {
    const idx = await get("index.json");
    let slot = 1;
    for (const r of idx.runs) if (!MODEL_SLOT[r.model]) MODEL_SLOT[r.model] = Math.min(slot++, 3);
    $("#generated").textContent = `Data exported ${idx.generated.replace("T", " ").replace("+00:00", " UTC")}.`;
  } catch { /* route() reports it */ }
  route();
})();
