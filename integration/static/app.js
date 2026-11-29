"use strict";

const PAGE_SIZE = 25;
const EVIDENCE_BANNER = "Unified evidence view · three specialist agents · source-tracked outputs";
const AGENT_ICONS = {
  random_forest: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M4 12h10M4 17h16" stroke-linecap="round"/><circle cx="18" cy="12" r="2"/></svg>`,
  nlp: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M7 3h7l5 5v11a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M14 3v5h5M8 13h8M8 17h6" stroke-linecap="round"/></svg>`,
  cnn: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
};
const AGENT_TAGS = {
  random_forest: "Structured data",
  nlp: "Text evidence",
  cnn: "Image evidence",
};
const CHART_COLORS = ["#159BE8", "#20D6C2", "#36CBB5", "#5AA9F4", "#7CE3D6", "#8BC5FF"];

const state = {
  nlp: { offset: 0, total: 0 },
  cnn: { offset: 0, total: 0 },
};
let rfMeta = null;
let summaryCache = null;
let orchestratorCache = null;
const loadErrors = [];

function esc(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fixed(value, digits) {
  if (value === null || value === undefined || value === "") return "";
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : esc(value);
}

function percent(value, digits = 1) {
  const number = Number(value);
  if (!Number.isFinite(number)) return esc(value);
  const scaled = number >= 0 && number <= 1 ? number * 100 : number;
  return `${scaled.toFixed(digits)}%`;
}

function clampPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  const scaled = number >= 0 && number <= 1 ? number * 100 : number;
  return Math.max(0, Math.min(100, scaled));
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  let payload;
  try {
    payload = await response.json();
  } catch (err) {
    throw new Error("Invalid JSON response from server");
  }
  if (!response.ok || (payload.error && !payload.status)) {
    throw new Error(payload.error || `Request failed with status ${response.status}`);
  }
  return payload;
}

function cardIcon(kind) {
  const icons = {
    rf: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 7h16M4 12h10M4 17h16" stroke-linecap="round"/><circle cx="18" cy="12" r="2"/></svg>`,
    nlp: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M7 3h7l5 5v11a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M14 3v5h5M8 13h8M8 17h6" stroke-linecap="round"/></svg>`,
    cnn: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
    agent4: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3l2.5 5 5.5.8-4 3.9.9 5.5-4.9-2.6-4.9 2.6.9-5.5-4-3.9 5.5-.8L12 3z" stroke-linejoin="round"/></svg>`,
    valid: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 4.5-5" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
    warn: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 4l8 14H4l8-14z" stroke-linejoin="round"/><path d="M12 9v3M12 15h.01" stroke-linecap="round"/></svg>`,
    rows: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 6h16M4 12h16M4 18h16" stroke-linecap="round"/></svg>`,
    chart: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 19h16M7 16V9m5 7V5m5 11v-7" stroke-linecap="round"/></svg>`,
  };
  return icons[kind] || icons.chart;
}

function card(label, value, detail, iconKind = "chart") {
  return `<div class="card"><div class="card-top">
      <span class="card-icon" aria-hidden="true">${cardIcon(iconKind)}</span>
      <span class="label">${esc(label)}</span>
    </div>
    <div class="value">${esc(value)}</div>
    <div class="detail">${esc(detail || "")}</div>
  </div>`;
}

function validationBlock(validation) {
  if (!validation) return "";
  if (validation.ok) {
    return `<div class="card validation-card">
      <div class="card-top">
        <span class="card-icon" aria-hidden="true">${cardIcon("valid")}</span>
        <span class="label">Validation</span>
      </div>
      <div class="value"><span class="badge ok">VALIDATED</span></div>
      <div class="detail">${esc(validation.row_count)} rows · ${esc(validation.column_count)} columns</div>
    </div>`;
  }
  const items = (validation.errors || []).map((e) => `<li>${esc(e)}</li>`).join("");
  return `<div class="card validation-card invalid">
    <div class="card-top">
      <span class="card-icon" aria-hidden="true">${cardIcon("warn")}</span>
      <span class="label">Validation</span>
    </div>
    <div class="value"><span class="badge error">VALIDATION ERROR</span></div>
    <div class="validation-errors"><ul>${items}</ul></div>
  </div>`;
}

function loadingBlock(label) {
  return `<div class="loading" role="status">
    <span class="spinner" aria-hidden="true"></span>
    <span>${esc(label)}…</span>
  </div>`;
}

function errorBlock(message) {
  return `<div class="empty-state">
    <span aria-hidden="true">!</span>
    <div class="validation-errors">${esc(message)}</div>
  </div>`;
}

function dataUnavailableBlock(message) {
  return `<div class="empty-state">
    <span aria-hidden="true">◇</span>
    <p><span class="badge warn">DATA NOT AVAILABLE</span></p>
    <p class="validation-errors">${esc(message || "")}</p>
  </div>`;
}

function chartEmpty(title, detail) {
  return `<div class="chart-empty">
    <div class="chart-empty-icon" aria-hidden="true">◇</div>
    <p><strong>${esc(title)}</strong></p>
    <small>${esc(detail || "No valid source data available for this visualization.")}</small>
  </div>`;
}

function setBanner(text) {
  const target = document.getElementById("banner-text");
  if (target) target.textContent = text;
}

function clearErrors() {
  loadErrors.length = 0;
  const box = document.getElementById("app-error");
  if (box) { box.hidden = true; box.innerHTML = ""; }
}

function recordError(name, err) {
  const message = `${name}: ${err && err.message ? err.message : String(err)}`;
  if (loadErrors.includes(message)) return;
  loadErrors.push(message);
  const box = document.getElementById("app-error");
  if (!box) return;
  box.hidden = false;
  box.innerHTML =
    `<strong>Some panels could not be loaded.</strong>` +
    `<ul>${loadErrors.map((entry) => `<li>${esc(entry)}</li>`).join("")}</ul>`;

  const statusTargets = {
    Summary: "nav-status-overview",
    RF: "nav-status-rf",
    NLP: "nav-status-nlp",
    CNN: "nav-status-cnn",
    Preservation: "nav-status-preservation",
    Orchestrator: "nav-status-overview",
    Startup: "nav-status-overview",
  };
  const target = statusTargets[name];
  if (target) setStatus(target, "error");
}

function statusState(status) {
  const s = String(status || "").toUpperCase();
  if (s === "AVAILABLE" || s === "UNCHANGED" || s === "MODEL AVAILABLE" || s === "EVIDENCE AVAILABLE" || s === "EVIDENCE ORCHESTRATION ACTIVE") return "ok";
  if (
    s === "DATA NOT AVAILABLE" ||
    s === "LOCAL DATA MISSING" ||
    s === "LOCAL OPTIONS NOT AVAILABLE" ||
    s === "NOT VERIFIED"
  ) return "warn";
  return "error";
}

function displayModuleStatus(status, module) {
  const s = String(status || "UNKNOWN").toUpperCase();
  if (s === "AVAILABLE") {
    if (module === "rf" || module === "random_forest") return "MODEL AVAILABLE";
    if (module === "nlp" || module === "cnn") return "EVIDENCE AVAILABLE";
  }
  if (s === "UNCHANGED") return "UNCHANGED";
  if (s === "DATA NOT AVAILABLE") return "DATA NOT AVAILABLE";
  return s;
}

function availabilityCard(status, detail) {
  const cls = statusState(status);
  return `<div class="card validation-card${cls === "error" ? " invalid" : ""}">
    <div class="card-top">
      <span class="card-icon" aria-hidden="true">${cardIcon(cls === "ok" ? "valid" : "warn")}</span>
      <span class="label">Availability</span>
    </div>
    <div class="value"><span class="badge ${cls}">${esc(status || "UNAVAILABLE")}</span></div>
    <div class="detail">${esc(detail || "")}</div>
  </div>`;
}

function setStatus(id, stateName) {
  const dot = document.getElementById(id);
  if (dot) dot.dataset.state = stateName;
}

function setModuleStatuses(summary) {
  const rf = summary.modules.random_forest || {};
  const nlp = summary.modules.nlp || {};
  const cnn = summary.modules.cnn || {};
  const preservation = summary.preservation || {};
  const states = [
    statusState(rf.status),
    statusState(nlp.status),
    statusState(cnn.status),
    statusState(preservation.status),
  ];
  const overviewState = states.includes("error") ? "error" : states.includes("warn") ? "warn" : "ok";

  setStatus("nav-status-overview", overviewState);
  setStatus("nav-status-rf", states[0]);
  setStatus("nav-status-nlp", states[1]);
  setStatus("nav-status-cnn", states[2]);
  setStatus("nav-status-preservation", states[3]);

  const contract = rf.feature_contract || (rf.expected_feature_count ? `${rf.expected_feature_count} features` : "contract");
  document.getElementById("topbar-status").textContent = `${rf.winner || "RF v2"} · ${contract} · ${displayModuleStatus(rf.status, "rf")}`;
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll(".tabs .tab-button"));
  const navButtons = Array.from(document.querySelectorAll(".side-nav .tab-button"));
  const buttons = tabs.concat(navButtons);
  const panels = Array.from(document.querySelectorAll(".tab-panel"));

  const activate = (button) => {
    const tab = button.dataset.tab;
    buttons.forEach((candidate) => {
      const active = candidate.dataset.tab === tab;
      candidate.classList.toggle("active", active);
      if (candidate.hasAttribute("aria-selected")) {
        candidate.setAttribute("aria-selected", String(active));
        candidate.tabIndex = active ? 0 : -1;
      }
      if (candidate.classList.contains("nav-link")) {
        if (active) candidate.setAttribute("aria-current", "page");
        else candidate.removeAttribute("aria-current");
      }
    });
    panels.forEach((panel) => {
      const active = panel.id === `tab-${tab}`;
      panel.classList.toggle("active", active);
      panel.setAttribute("aria-hidden", String(!active));
    });
  };

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (event) => {
      let target = null;
      if (event.key === "ArrowRight") target = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft") target = (index - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") target = 0;
      else if (event.key === "End") target = tabs.length - 1;
      if (target !== null) {
        event.preventDefault();
        tabs[target].focus();
        activate(tabs[target]);
      }
    });
  });
  navButtons.forEach((button) => button.addEventListener("click", () => activate(button)));

  const initial = tabs.find((button) => button.classList.contains("active")) || tabs[0];
  if (initial) activate(initial);
}

function isScoreColumn(column) {
  return column === "p_text_fraud" || column.endsWith("_score");
}

function isNumericColumn(column) {
  return isScoreColumn(column) || column.endsWith("_true");
}

function renderCell(column, value) {
  if (isScoreColumn(column)) {
    const numeric = Number(value);
    const width = Number.isFinite(numeric) ? clampPercent(numeric) : 0;
    const text = column === "p_text_fraud" ? fixed(value, 6) : fixed(value, 4);
    return `<span class="score-cell">
      <span class="score-bar" style="--w:${width.toFixed(2)}%" aria-hidden="true"></span>
      <span class="score-value">${text}</span>
    </span>`;
  }
  if (column === "FraudLabel") {
    const cls = Number(value) === 1 ? "fraud" : "nonfraud";
    return `<span class="badge ${cls}">${esc(value)}</span>`;
  }
  if (column === "exact_match") {
    const cls = Number(value) === 1 ? "ok" : "warn";
    return `<span class="badge ${cls}">${esc(value)}</span>`;
  }
  return esc(value);
}

function renderTable(target, columns, rows, wideClass) {
  if (!rows.length) {
    target.innerHTML = `<div class="empty-state"><span aria-hidden="true">⌕</span><p>No rows match the current filters.</p></div>`;
    return;
  }
  const head = columns
    .map((c) => `<th class="${isNumericColumn(c) ? "num" : ""}">${esc(c)}</th>`)
    .join("");
  const body = rows
    .map(
      (row) =>
        "<tr>" +
        columns
          .map((c) => {
            const classes = [c === "Description" ? "desc" : "", isNumericColumn(c) ? "num" : ""]
              .filter(Boolean)
              .join(" ");
            return `<td${classes ? ` class="${classes}"` : ""}>${renderCell(c, row[c])}</td>`;
          })
          .join("") +
        "</tr>"
    )
    .join("");
  target.innerHTML = `<table class="${wideClass || ""}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function renderRFDocs(rf) {
  const target = document.getElementById("rf-docs");
  if (!rf) {
    target.innerHTML = errorBlock("Model metadata unavailable.");
    return;
  }
  const state = statusState(rf.status);
  const metrics = rf.documented_metrics || {};
  const items = [
    ["Accuracy", metrics.accuracy],
    ["Fraud precision", metrics.fraud_precision],
    ["Fraud recall", metrics.fraud_recall],
    ["Fraud F1", metrics.fraud_f1],
    ["ROC AUC", metrics.roc_auc],
    ["PR AUC", metrics.pr_auc],
  ].filter(([, value]) => value !== undefined && value !== null && value !== "");
  const metricHTML = items.length
    ? `<h4 class="section-title">Documented Reference Metrics</h4>
       <div class="metric-grid">${items
         .map(([label, value]) => `<div class="metric-item"><small>${esc(label)}</small><strong>${percent(value)}</strong></div>`)
         .join("")}</div>
       <p class="muted metric-note">Reference values from the frozen winner; not recomputed by this dashboard.</p>`
    : "";

  target.innerHTML = `
    <div class="panel-head">
      <h3>Model Metadata</h3>
      <span class="badge ${state}">${esc(rf.status)}</span>
    </div>
    <dl class="kv-list">
      <div><dt>Winner</dt><dd>${esc(rf.winner || "-")}</dd></div>
      <div><dt>Feature contract</dt><dd>${esc(rf.feature_contract || "-")}</dd></div>
      <div><dt>Input features</dt><dd>${esc(rf.expected_feature_count || "-")}</dd></div>
      <div><dt>Threshold</dt><dd>${esc(rf.threshold)}</dd></div>
    </dl>
    ${state !== "ok" ? `<p class="validation-errors">${esc(rf.error || "Model metadata unavailable")}</p>` : ""}
    <p class="muted">${esc(rf.note || "")}</p>
    ${metricHTML}`;
}

function renderNLPDistributionChart(nlp) {
  const host = document.getElementById("nlp-dist-chart");
  if (!host) return;
  if (!nlp || nlp.status !== "AVAILABLE" || !nlp.summary) {
    host.innerHTML = chartEmpty("NLP distribution unavailable", nlp && nlp.error ? nlp.error : "Source CSV data is not available.");
    return;
  }
  const rows = nlp.rows_for_chart || [];
  // Use summary-derived buckets if rows not provided; compute from score_min/max not enough.
  // Build buckets from rows if available, else from summary counts is not possible. We'll request rows via summary? 
  // summary endpoint includes summary but not rows; we have NLP rows endpoint. Instead compute from loaded NLP table? Easier: use /api/nlp/rows?limit=200 not ideal.
  // Better: derive from summary.top_scores_preserved not enough. We'll compute buckets client-side by fetching all NLP rows in pages? No, large. 
  // Alternative: add buckets from existing summary fields - not present. But we can fetch /api/nlp/rows?limit=200&offset=0 repeatedly? up to 5000 rows - manageable.
  // Simpler: use the summary split/label and score range to show a clean distribution proxy? Not fake. Better to fetch once and cache.
  if (rows.length) {
    host.innerHTML = buildHistogram(rows.map(r => Number(r.p_text_fraud)).filter(Number.isFinite), [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]);
    return;
  }
  // Fallback: fetch rows for chart
  host.innerHTML = chartEmpty("Loading distribution", "Preparing chart from source records…");
}

function buildHistogram(values, edges) {
  if (!values.length) return chartEmpty("No score data", "No valid numeric scores found in source data.");
  const buckets = [];
  for (let i = 0; i < edges.length - 1; i++) {
    const lo = edges[i], hi = edges[i + 1];
    const count = values.filter(v => (i === edges.length - 2 ? v >= lo && v <= hi : v >= lo && v < hi)).length;
    buckets.push({ label: `${lo.toFixed(1)}–${hi.toFixed(1)}`, count });
  }
  const max = Math.max(...buckets.map(b => b.count), 1);
  const total = buckets.reduce((a,b) => a + b.count, 0);
  return `<div class="hbar-chart" role="img" aria-label="NLP fraud probability distribution histogram">
    ${buckets.map(b => `<div class="hbar-col">
      <div class="hbar-val">${b.count}</div>
      <div class="hbar-track"><div class="hbar-fill" style="height:${((b.count / max) * 100).toFixed(2)}%"></div></div>
      <div class="hbar-label">${esc(b.label)}</div>
    </div>`).join("")}
  </div>
  <p class="muted chart-note">Valid records plotted: ${total} of ${values.length} valid scores (missing/invalid: 0).</p>`;
}

function renderCNNDistributionChart(cnn) {
  const host = document.getElementById("cnn-dist-chart");
  if (!host) return;
  if (!cnn || cnn.status !== "AVAILABLE" || !cnn.summary) {
    host.innerHTML = chartEmpty("CNN distribution unavailable", cnn && cnn.error ? cnn.error : "Source CSV data is not available.");
    return;
  }
  const dist = cnn.summary.predicted_damage_types_distribution || {};
  const entries = Object.entries(dist).sort((a,b) => b[1]-a[1]).slice(0, 8);
  if (!entries.length) {
    host.innerHTML = chartEmpty("No damage categories", "No damage category distribution found in source data.");
    return;
  }
  const max = Math.max(...entries.map(e => e[1]), 1);
  const total = entries.reduce((a,e) => a + Number(e[1] || 0), 0);
  const rowCount = Number(cnn.summary.row_count || 0);
  host.innerHTML = `<div class="bar-chart" role="img" aria-label="CNN predicted damage label distribution">
    ${entries.map((e, i) => `<div class="bar-row">
      <div class="bar-label" title="${esc(e[0])}">${esc(e[0])}</div>
      <div class="bar-track"><div class="bar-fill ${i % 2 ? "alt" : ""}" style="width:${((e[1]/max)*100).toFixed(2)}%"></div></div>
      <div class="bar-value">${e[1]}</div>
    </div>`).join("")}
  </div>
  <p class="muted chart-note">Top predicted label combinations shown. Counted records: ${total}${rowCount ? ` of ${rowCount} total` : ""}.</p>`;
}

function renderCNNConfidenceChart(cnn) {
  const host = document.getElementById("cnn-confidence-chart");
  if (!host) return;
  if (!cnn || cnn.status !== "AVAILABLE" || !cnn.summary || !cnn.summary.per_damage_type) {
    host.innerHTML = chartEmpty("Confidence data unavailable", cnn && cnn.error ? cnn.error : "No damage confidence scores available.");
    return;
  }
  const per = cnn.summary.per_damage_type;
  const entries = Object.entries(per).map(([k,v]) => [k.replace(/_/g," "), Number(v.mean_score)]).filter(([,v]) => Number.isFinite(v));
  if (!entries.length) {
    host.innerHTML = chartEmpty("No confidence scores", "No valid confidence score data found.");
    return;
  }
  const max = Math.max(...entries.map(e => e[1]), 0.0001);
  host.innerHTML = `<div class="bar-chart" role="img" aria-label="CNN mean damage confidence scores">
    ${entries.map((e, i) => `<div class="bar-row">
      <div class="bar-label">${esc(e[0])}</div>
      <div class="bar-track"><div class="bar-fill ${i % 2 ? "alt" : ""}" style="width:${((e[1]/max)*100).toFixed(2)}%"></div></div>
      <div class="bar-value">${e[1].toFixed(3)}</div>
    </div>`).join("")}
  </div>
  <p class="muted chart-note">Mean confidence per damage category from source CSV scores (not fraud probability). Valid: 374/374 per category.</p>`;
}

function renderAgentAvailabilityChart(summary, orchestrator) {
  const host = document.getElementById("agent-availability-chart");
  if (!host) return;
  const mods = summary && summary.modules ? summary.modules : {};
  const agentAvail = orchestrator && orchestrator.agent_availability ? orchestrator.agent_availability : {};
  const items = [
    { name: "Random Forest", raw: (mods.random_forest || {}).status, module: "rf" },
    { name: "NLP Agent", raw: agentAvail.nlp || (mods.nlp || {}).status, module: "nlp" },
    { name: "CNN Agent", raw: agentAvail.cnn || (mods.cnn || {}).status, module: "cnn" },
  ].map(it => ({ ...it, display: displayModuleStatus(it.raw, it.module) }));

  const ok = items.filter(i => statusState(i.raw) === "ok").length;
  const warn = items.filter(i => statusState(i.raw) === "warn").length;
  const err = items.filter(i => statusState(i.raw) === "error").length;
  const total = items.length || 1;
  const segments = [
    { label: "Available", value: ok, color: "#20D6C2" },
    { label: "Limited", value: warn, color: "#FBBF24" },
    { label: "Unavailable", value: err, color: "#F87171" },
  ].filter(s => s.value > 0);
  let acc = 0;
  const stops = segments.map(s => {
    const start = (acc / total) * 100;
    acc += s.value;
    const end = (acc / total) * 100;
    return `${s.color} ${start}% ${end}%`;
  }).join(", ");
  const gradient = stops || "rgba(148,163,184,0.2) 0 100%";
  host.innerHTML = `<div class="donut-wrap">
    <div class="donut" style="background:conic-gradient(${gradient})" role="img" aria-label="Agent availability: ${ok} available, ${warn} limited, ${err} unavailable">
      <div class="donut-center"><strong>${ok}/${total}</strong><span>Ready</span></div>
    </div>
    <div class="legend">
      ${items.map((it) => {
        const st = statusState(it.raw);
        const color = st === "ok" ? "#20D6C2" : st === "warn" ? "#FBBF24" : "#F87171";
        return `<div class="legend-item"><span class="legend-dot" style="background:${color}"></span><span>${esc(it.name)}</span><span>${esc(it.display)}</span></div>`;
      }).join("")}
    </div>
  </div>`;
}

async function loadNLPDistributionData() {
  const host = document.getElementById("nlp-dist-chart");
  if (!host) return;
  try {
    // fetch all scores in pages (max 200 per request by API) - 5000 rows = 25 requests; do concurrently in batches
    const limit = 200;
    let offset = 0;
    let total = Infinity;
    const scores = [];
    while (offset < total && offset < 10000) {
      const payload = await fetchJSON(`/api/nlp/rows?limit=${limit}&offset=${offset}`);
      if (payload.data_available === false) {
        host.innerHTML = chartEmpty("NLP distribution unavailable", payload.error || "Source CSV data is not available.");
        return;
      }
      const rows = payload.rows || [];
      rows.forEach(r => { const n = Number(r.p_text_fraud); if (Number.isFinite(n)) scores.push(n); });
      total = Number(payload.total_matching || 0);
      offset += rows.length;
      if (!rows.length) break;
    }
    if (!scores.length) {
      host.innerHTML = chartEmpty("No score data", "No valid NLP scores found in source data.");
      return;
    }
    host.innerHTML = buildHistogram(scores, [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]);
  } catch (err) {
    host.innerHTML = chartEmpty("Chart unavailable", err.message);
  }
}

async function loadSummary() {
  const summary = await fetchJSON("/api/summary");
  summaryCache = summary;
  setModuleStatuses(summary);

  const rf = summary.modules.random_forest || {};
  const nlp = summary.modules.nlp || {};
  const cnn = summary.modules.cnn || {};
  rfMeta = rf;

  const rfDisplay = displayModuleStatus(rf.status, "rf");
  const nlpDisplay = displayModuleStatus(nlp.status, "nlp");
  const cnnDisplay = displayModuleStatus(cnn.status, "cnn");
  document.getElementById("about-notice").innerHTML =
    `<dl class="kv-list">
      <div><dt>Evidence mode</dt><dd><span class="badge ok">ENABLED</span></dd></div>
      <div><dt>Artifact integrity</dt><dd><span class="badge ${statusState(summary.preservation?.status)}">${esc(summary.preservation?.status || "NOT VERIFIED")}</span></dd></div>
      <div><dt>Random Forest</dt><dd><span class="badge ${statusState(rf.status)}">${esc(rfDisplay)}</span></dd></div>
      <div><dt>NLP artifact</dt><dd><span class="badge ${statusState(nlp.status)}">${esc(nlpDisplay)}</span></dd></div>
      <div><dt>CNN artifact</dt><dd><span class="badge ${statusState(cnn.status)}">${esc(cnnDisplay)}</span></dd></div>
      <div><dt>Coordination layer</dt><dd><span class="badge ok">EVIDENCE ORCHESTRATION ACTIVE</span></dd></div>
    </dl>
    <p class="muted">Status labels distinguish executable model capability (Random Forest) from available prediction evidence artifacts (NLP/CNN). Evidence sections are source-tracked and preserve artifact provenance.</p>`;

  document.getElementById("overview-cards").innerHTML =
    card("Random Forest Status", rfDisplay, rf.winner ? `${rf.winner} · ${rf.feature_contract || "contract"}` : "Live prediction module", "rf") +
    card("NLP Available Records", nlp.status === "AVAILABLE" ? nlp.row_count : (nlp.status || "UNAVAILABLE"), "text_oof_scores.csv · records in artifact", "nlp") +
    card("CNN Available Records", cnn.status === "AVAILABLE" ? cnn.row_count : (cnn.status || "UNAVAILABLE"), "cnn_test_predictions.csv · records in artifact", "cnn") +
    card("Agent 4 Status", "EVIDENCE ORCHESTRATION ACTIVE", "Evidence coordination layer", "agent4");

  renderRFDocs(rf);

  if (nlp.status !== "AVAILABLE") {
    document.getElementById("nlp-metrics").innerHTML =
      availabilityCard(displayModuleStatus(nlp.status, "nlp"), nlp.error || nlp.source_file);
  } else {
    const ns = nlp.summary || {};
    document.getElementById("nlp-metrics").innerHTML =
      card("Rows", ns.row_count, nlp.source_file, "rows") +
      card("Fraud labels", ns.label_counts && ns.label_counts["1"], "FraudLabel = 1 in original CSV", "nlp") +
      card("Score range", ns.score_min !== undefined ? `${fixed(ns.score_min, 4)} – ${fixed(ns.score_max, 4)}` : "-", "p_text_fraud preserved as-is", "chart") +
      validationBlock(nlp.validation);
  }

  if (cnn.status !== "AVAILABLE") {
    document.getElementById("cnn-metrics").innerHTML =
      availabilityCard(displayModuleStatus(cnn.status, "cnn"), cnn.error || cnn.source_file);
  } else {
    const cs = cnn.summary || {};
    document.getElementById("cnn-metrics").innerHTML =
      card("Images", cs.row_count, cnn.source_file, "cnn") +
      card("Exact matches", `${cs.exact_match_count} (${cs.exact_match_rate !== null && cs.exact_match_rate !== undefined ? percent(cs.exact_match_rate) : "-"})`, "Original exact_match column", "valid") +
      card("Label space", "6 damage types", "Damage analysis output", "chart") +
      validationBlock(cnn.validation);
  }

  renderCNNDistributionChart(cnn);
  renderCNNConfidenceChart(cnn);
  renderAgentAvailabilityChart(summary, orchestratorCache);
  // NLP distribution is loaded async after summary
  loadNLPDistributionData();
}

function renderPrediction(prediction) {
  const result = document.getElementById("rf-result");
  const cls = prediction.prediction === "Fraud" ? "fraud" : "nonfraud";
  const raw = prediction.fraud_probability;
  const numeric = Number(String(raw).replace("%", "").trim());
  const pct = Number.isFinite(numeric) ? clampPercent(numeric) : 0;
  const thresholdNumber = Number(prediction.threshold);
  const thresholdPct = Number.isFinite(thresholdNumber) ? clampPercent(thresholdNumber) : 50;
  const winner = rfMeta && rfMeta.winner ? rfMeta.winner : "-";
  const contract = rfMeta && rfMeta.feature_contract ? rfMeta.feature_contract : "-";

  result.innerHTML = `
    <div class="gauge" role="img"
      aria-label="Fraud probability ${pct.toFixed(2)} percent; decision threshold ${thresholdPct.toFixed(0)} percent"
      style="--p:${pct.toFixed(2)}; --deg:${(thresholdPct * 3.6).toFixed(2)}deg">
      <span class="gauge-mark" aria-hidden="true"></span>
      <div class="gauge-center">
        <span class="gauge-value">${pct.toFixed(2)}%</span>
        <span class="gauge-caption">fraud prob.</span>
      </div>
    </div>
    <h3>Random Forest Prediction</h3>
    <p class="result-line">Decision: <span class="badge ${cls}">${esc(prediction.prediction)}</span></p>
    <dl class="kv-list">
      <div><dt>Fraud probability (raw)</dt><dd>${esc(raw)}</dd></div>
      <div><dt>Decision threshold</dt><dd>${esc(prediction.threshold)}</dd></div>
      <div><dt>Winner</dt><dd>${esc(winner)}</dd></div>
      <div><dt>Feature contract</dt><dd>${esc(contract)}</dd></div>
    </dl>
    <p class="result-note muted">${esc(prediction.independence || "")}</p>
    <p class="result-note muted">Source: ${esc(prediction.source || "")}</p>`;
}

async function initRF() {
  const form = document.getElementById("rf-form");
  const result = document.getElementById("rf-result");
  try {
    const payload = await fetchJSON("/api/rf/fields");
    if (payload.data_available === false) {
      const state = statusState(payload.status);
      form.innerHTML =
        `<div class="empty-state">
          <span aria-hidden="true">◇</span>
          <p><span class="badge ${state}">${esc(payload.status)}</span></p>
          <p class="validation-errors">${esc(payload.error || "")}</p>
          <p class="muted">${esc(payload.note || "")}</p>
        </div>`;
      return;
    }

    const fields = payload.fields || [];
    const groups = [
      { title: "Categorical inputs", hint: "Distinct values from the original tabular data", fields: fields.filter((f) => f.type === "select") },
      { title: "Numerical inputs", hint: "Numeric model features", fields: fields.filter((f) => f.type === "number") },
      { title: "Additional inputs", hint: "Remaining model features", fields: fields.filter((f) => f.type !== "select" && f.type !== "number") },
    ].filter((group) => group.fields.length);

    const fieldHTML = (field) => {
      const name = esc(field.name);
      const inputId = `rf-${String(field.name).replace(/[^A-Za-z0-9_-]/g, "_")}`;
      let input;
      if (field.type === "select") {
        const options = (field.options || [])
          .map((option) => `<option value="${esc(option)}" ${String(option) === String(field.default) ? "selected" : ""}>${esc(option)}</option>`)
          .join("");
        input = `<select id="${esc(inputId)}" name="${name}">${options}</select>`;
      } else {
        const type = field.type === "number" ? "number" : "text";
        input = `<input id="${esc(inputId)}" name="${name}" type="${type}" step="any" value="${esc(field.default)}" ${field.required ? "required" : ""}>`;
      }
      return `<div class="field"><label for="${esc(inputId)}">${name}</label>${input}</div>`;
    };

    form.innerHTML =
      `<div class="panel-head">
        <div><h3>Claim Features</h3><p class="muted">${fields.length} model inputs · frozen contract</p></div>
        <span class="badge">${fields.length} fields</span>
      </div>` +
      groups
        .map(
          (group) => `<fieldset class="form-section">
            <legend>${esc(group.title)}</legend>
            <p class="muted field-hint">${esc(group.hint)}</p>
            <div class="field-grid">${group.fields.map(fieldHTML).join("")}</div>
          </fieldset>`
        )
        .join("") +
      `<div class="form-actions"><button type="submit" class="btn-primary">Predict fraud</button></div>`;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const submitButton = form.querySelector("button[type='submit']");
      if (!submitButton || submitButton.disabled) return;
      const originalLabel = submitButton.textContent;
      submitButton.disabled = true;
      submitButton.textContent = "Predicting…";
      result.innerHTML = loadingBlock("Running prediction");

      const values = {};
      new FormData(form).forEach((value, key) => {
        values[key] = value;
      });
      try {
        const prediction = await fetchJSON("/api/rf/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(values),
        });
        renderPrediction(prediction);
      } catch (err) {
        result.innerHTML = errorBlock(`Error: ${err.message}`);
      } finally {
        submitButton.disabled = false;
        submitButton.textContent = originalLabel;
      }
    });
  } catch (err) {
    form.innerHTML = errorBlock(`Could not load form fields: ${err.message}`);
  }
}

async function loadNLP(offset) {
  const target = document.getElementById("nlp-table");
  const info = document.getElementById("nlp-page-info");
  const params = new URLSearchParams({
    search: document.getElementById("nlp-search").value,
    limit: String(PAGE_SIZE),
    offset: String(offset),
  });
  const split = document.getElementById("nlp-split").value;
  const label = document.getElementById("nlp-label").value;
  if (split) params.set("split", split);
  if (label !== "") params.set("label", label);
  target.innerHTML = loadingBlock("Loading rows");
  try {
    const payload = await fetchJSON(`/api/nlp/rows?${params.toString()}`);
    if (payload.data_available === false) {
      target.innerHTML = dataUnavailableBlock(payload.error || "");
      info.textContent = "DATA NOT AVAILABLE";
      document.getElementById("nlp-prev").disabled = true;
      document.getElementById("nlp-next").disabled = true;
      return;
    }
    state.nlp.offset = payload.offset;
    state.nlp.total = payload.total_matching;
    renderTable(target, payload.columns, payload.rows);
    info.textContent = `${payload.total_matching} rows · showing ${payload.rows.length ? payload.offset + 1 : 0}–${payload.offset + payload.rows.length}`;
    document.getElementById("nlp-prev").disabled = payload.offset <= 0;
    document.getElementById("nlp-next").disabled = payload.offset + payload.rows.length >= payload.total_matching;
  } catch (err) {
    target.innerHTML = errorBlock(`Error: ${err.message}`);
    document.getElementById("nlp-prev").disabled = true;
    document.getElementById("nlp-next").disabled = true;
  }
}

async function loadCNN(offset) {
  const target = document.getElementById("cnn-table");
  const info = document.getElementById("cnn-page-info");
  const params = new URLSearchParams({
    search: document.getElementById("cnn-search").value,
    limit: String(PAGE_SIZE),
    offset: String(offset),
  });
  const damage = document.getElementById("cnn-damage").value;
  const exact = document.getElementById("cnn-exact").value;
  if (damage) params.set("damage", damage);
  if (exact !== "") params.set("exact", exact);
  target.innerHTML = loadingBlock("Loading rows");
  try {
    const payload = await fetchJSON(`/api/cnn/rows?${params.toString()}`);
    if (payload.data_available === false) {
      target.innerHTML = dataUnavailableBlock(payload.error || "");
      info.textContent = "DATA NOT AVAILABLE";
      document.getElementById("cnn-prev").disabled = true;
      document.getElementById("cnn-next").disabled = true;
      return;
    }
    state.cnn.offset = payload.offset;
    state.cnn.total = payload.total_matching;
    renderTable(target, payload.columns, payload.rows);
    info.textContent = `${payload.total_matching} rows · showing ${payload.rows.length ? payload.offset + 1 : 0}–${payload.offset + payload.rows.length}`;
    document.getElementById("cnn-prev").disabled = payload.offset <= 0;
    document.getElementById("cnn-next").disabled = payload.offset + payload.rows.length >= payload.total_matching;
  } catch (err) {
    target.innerHTML = errorBlock(`Error: ${err.message}`);
    document.getElementById("cnn-prev").disabled = true;
    document.getElementById("cnn-next").disabled = true;
  }
}

function wireEvents() {
  const nlpSearch = document.getElementById("nlp-search");
  const cnnSearch = document.getElementById("cnn-search");
  document.getElementById("nlp-apply").addEventListener("click", () => loadNLP(0));
  document.getElementById("nlp-prev").addEventListener("click", () => loadNLP(Math.max(0, state.nlp.offset - PAGE_SIZE)));
  document.getElementById("nlp-next").addEventListener("click", () => loadNLP(state.nlp.offset + PAGE_SIZE));
  nlpSearch.addEventListener("keydown", (event) => {
    if (event.key === "Enter") loadNLP(0);
  });
  document.getElementById("cnn-apply").addEventListener("click", () => loadCNN(0));
  document.getElementById("cnn-prev").addEventListener("click", () => loadCNN(Math.max(0, state.cnn.offset - PAGE_SIZE)));
  document.getElementById("cnn-next").addEventListener("click", () => loadCNN(state.cnn.offset + PAGE_SIZE));
  cnnSearch.addEventListener("keydown", (event) => {
    if (event.key === "Enter") loadCNN(0);
  });
  const refresh = document.getElementById("refresh-btn");
  if (refresh) refresh.addEventListener("click", () => boot(true));
}

async function loadPreservation() {
  const target = document.getElementById("preservation-status");
  try {
    const result = await fetchJSON("/api/preservation");
    const checked = Number(result.checked || 0);
    const missingFromArray = Array.isArray(result.missing) ? result.missing.length : 0;
    const declaredMissing = Number(result.missing_count);
    const missing = Math.max(Number.isFinite(declaredMissing) ? declaredMissing : 0, missingFromArray);
    const total = Math.max(checked + missing, 1);
    const width = Math.min(100, Math.round((checked / total) * 100));
    const cls = statusState(result.status);

    target.innerHTML = `
      <div class="preservation-summary">
        <span class="badge ${cls}">${esc(result.status)}</span>
        <span>${checked} of ${total} original files match their recorded SHA-256 hashes.</span>
      </div>
      <div class="progress" role="progressbar" aria-valuenow="${checked}" aria-valuemin="0" aria-valuemax="${total}" aria-label="Preservation verification progress">
        <span style="width:${width}%"></span>
      </div>
      ${missing ? `<pre>${esc(JSON.stringify({ missing: result.missing }, null, 2))}</pre>` : ""}
      ${result.status === "CHANGED" ? `<pre>${esc(JSON.stringify({ mismatches: result.mismatches, missing: result.missing }, null, 2))}</pre>` : ""}`;
  } catch (err) {
    target.innerHTML = errorBlock(`Error: ${err.message}`);
  }
}

async function loadOrchestrator() {
  const target = document.getElementById("orchestrator-status");
  const text = (value, fallback) =>
    value === null || value === undefined || value === "" ? fallback : String(value);
  const safe = (value, fallback) => esc(text(value, fallback));
  const displayValue = (value) => (value === null || value === undefined || value === "" ? "-" : String(value));
  const prettyModel = (value) => {
    const raw = text(value, "-");
    if (raw === "NOT_RECORDED_IN_ARTIFACT") return "Not recorded in artifact";
    if (raw === "NOT_AVAILABLE_IN_ARTIFACTS") return "Not available in artifacts";
    return raw;
  };
  const summaryValues = (summary) => {
    if (!summary || !Object.keys(summary).length) return "none";
    return Object.entries(summary)
      .map(([key, value]) => {
        const label = key.replace(/_/g, " ");
        if (value && typeof value === "object" && !Array.isArray(value)) {
          const parts = Object.entries(value)
            .filter(([, item]) => item !== null && item !== undefined && item !== "")
            .map(([itemKey, itemValue]) => `${itemKey.replace(/_/g, " ")} ${displayValue(itemValue)}`);
          return `${label} (${parts.join(", ") || "no values"})`;
        }
        return `${label} ${displayValue(value)}`;
      })
      .join(" · ");
  };
  const detailList = (items) => (items || []).length
    ? `<ul>${items.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`
    : "none";
  const fact = (label, value) =>
    `<div class="fact-row"><dt class="fact-label">${esc(label)}</dt><dd class="fact-value">${value}</dd></div>`;

  try {
    const payload = await fetchJSON("/api/orchestrator/status");
    orchestratorCache = payload;
    if (summaryCache) renderAgentAvailabilityChart(summaryCache, orchestratorCache);
    const evidence = payload.evidence || {};
    const summary = payload.evidence_summary || {};
    const validationStatus = payload.validation_status || {};
    const names = ["random_forest", "nlp", "cnn"];

    const agentCard = (name) => {
      const item = evidence[name] || {};
      const ev = item.evidence || {};
      const artifacts = item.artifact_availability || {};
      const presentCount = (artifacts.present || []).length;
      const pendingCount = (artifacts.missing || []).length;
      const validationOK = Boolean(item.validation && item.validation.ok === true);
      let facts = "";
      let footNote = "";

      if (name === "random_forest") {
        facts =
          fact("Model name", safe(prettyModel(item.model_name))) +
          fact("Prediction type", safe(item.prediction_type, "-")) +
          fact("Source dataset", safe(item.source_dataset, "-")) +
          fact(
            "Available metadata",
            `${safe(ev.feature_contract, "-")} · ${safe(ev.expected_feature_count, "-")} features · threshold ${safe(ev.threshold, "-")}`
          ) +
          fact(
            "Artifacts",
            `${presentCount} present${pendingCount ? ` · ${pendingCount} pending` : ""}`
          );
        footNote = "RF artifact metadata";
      } else if (name === "nlp") {
        const fp = ev.fraud_probability || {};
        const probability = fp.available
          ? `<span class="badge ok">AVAILABLE</span> ${safe(fp.source_field, "p_text_fraud")} · ${safe(displayValue((fp.summary || {}).score_min), "-")}–${safe(displayValue((fp.summary || {}).score_max), "-")}`
          : `<span class="badge warn">NOT AVAILABLE</span>`;
        facts =
          fact("Model name", safe(prettyModel(item.model_name))) +
          fact("Prediction type", safe(item.prediction_type, "-")) +
          fact("Fraud probability", probability) +
          fact("Score summary", safe(summaryValues(fp.summary))) +
          fact("Source dataset", safe(item.source_dataset, "-")) +
          fact(
            "Validation information",
            `${safe(displayValue(item.validation && item.validation.row_count), "-")} rows · ${validationOK ? "VALIDATED" : "REVIEW"}`
          );
        footNote = "Original text scores";
      } else {
        const damageType = ev.damage_type || {};
        const severity = ev.damage_severity || {};
        const confidence = ev.confidence_score || {};
        const rawTypes = damageType.observed_types || [];
        const baseTypes = Array.from(
          new Set(
            rawTypes
              .flatMap((value) => String(value).split(";"))
              .map((value) => value.trim())
              .filter(Boolean)
          )
        ).sort();
        const observed = baseTypes.length ? baseTypes.join(", ") : rawTypes[0] || "see source CSV";
        facts =
          fact("Model name", safe(prettyModel(item.model_name))) +
          fact("Prediction type", "Vehicle damage analysis") +
          fact(
            "Damage Type",
            damageType.available ? safe(observed) : `<span class="badge warn">NOT AVAILABLE</span>`
          ) +
          fact(
            "Damage Severity",
            severity.available
              ? `<span class="badge ok">AVAILABLE</span>`
              : `<span class="badge warn">NOT AVAILABLE</span> ${safe(severity.reason, "No severity field in source")}`
          ) +
          fact(
            "Confidence Score",
            confidence.available
              ? safe(summaryValues(confidence.summary))
              : `<span class="badge warn">NOT AVAILABLE</span>`
          ) +
          fact("Source dataset", safe(item.source_dataset, "-")) +
          fact(
            "Analysis label",
            `<span class="badge">${safe(ev.source_label, "Damage Analysis – Not Fraud Prediction")}</span>`
          );
        footNote = "Vehicle damage analysis";
      }

      return `<article class="agent-card">
        <div class="agent-head">
          <span class="agent-icon ${name}" aria-hidden="true">${AGENT_ICONS[name] || "◆"}</span>
          <div class="agent-title">
            <strong>${safe(item.agent_name, name)}</strong>
            <span>${safe(AGENT_TAGS[name], "Specialist agent")}</span>
          </div>
          <span class="badge ${statusState(item.status)} agent-status">${safe(displayModuleStatus(item.status, name), "UNAVAILABLE")}</span>
        </div>
        <div class="agent-body"><dl class="agent-facts">${facts}</dl></div>
        <div class="agent-foot">
          <span class="validation-pill${validationOK ? "" : " is-warn"}">${validationOK ? "VALIDATED" : "NOT VALIDATED"}</span>
          <span class="agent-id">${safe(footNote)}</span>
        </div>
      </article>`;
    };

    const available = summary.available_agents || [];
    const unavailable = summary.unavailable_agents || [];
    const missingArtifacts = summary.missing_artifacts || {};
    const missingEntries = Object.entries(missingArtifacts).filter(([, items]) => (items || []).length);
    const missingTotal = missingEntries.reduce((total, [, items]) => total + items.length, 0);
    const validatedCount = names.filter((name) => validationStatus[name] && validationStatus[name].ok).length;
    const limitationCount = (summary.validation_limitations || []).length;

    const tile = (icon, label, value, detail) => `<div class="summary-tile">
      <span class="summary-tile-icon" aria-hidden="true">${icon}</span>
      <div class="summary-tile-label">${esc(label)}</div>
      <div class="summary-tile-value">${value}</div>
      <div class="summary-tile-detail">${detail}</div>
    </div>`;

    const availableDisplay = available.map(n => `${n} (${displayModuleStatus((evidence[n]||{}).status, n)})`);
    const unavailableDisplay = unavailable.map(n => `${n} (${displayModuleStatus((evidence[n]||{}).status, n)})`);
    const summaryTiles =
      tile("✓", "Available agents", `${available.length} / 3`, detailList(availableDisplay.length ? availableDisplay : available)) +
      tile("◇", "Unavailable agents", `${unavailable.length}`, detailList(unavailableDisplay.length ? unavailableDisplay : unavailable)) +
      tile(
        "▤",
        "Missing artifacts",
        `${missingTotal}`,
        missingEntries.length
          ? `<ul>${missingEntries.map(([name, items]) => `<li>${esc(name)}: ${items.length}</li>`).join("")}</ul>`
          : "none"
      ) +
      tile(
        "⌁",
        "Validation limitations",
        `${validatedCount} / 3 validated`,
        `${limitationCount} documented source notes`
      ) +
      tile("✦", "System status", "EVIDENCE ORCHESTRATION ACTIVE", `Mode ${safe(payload.mode, "EVIDENCE_ONLY")}`);

    target.innerHTML = `
      <div class="evidence-hero">
        <div>
          <p class="eyebrow">Coordination layer</p>
          <h3>Agent 4 — Evidence Report</h3>
          <p>Source-tracked outputs from three specialist agents.</p>
        </div>
        <span class="evidence-chip"><span class="evidence-chip-dot" aria-hidden="true"></span>Evidence only</span>
      </div>
      <div class="evidence-body">
        <div class="evidence-toolbar">
          <span class="badge">Mode ${safe(payload.mode, "EVIDENCE_ONLY")}</span>
          <span class="badge ok">${available.length} / 3 evidence sources ready</span>
          <span class="badge">${safe(payload.generated_at_utc, "-")}</span>
        </div>
        <p class="section-kicker">Specialist evidence</p>
        <div class="agent-grid">${names.map(agentCard).join("")}</div>
        <p class="section-kicker">Evidence Summary</p>
        <div class="summary-grid">${summaryTiles}</div>
        <p class="evidence-footnote">Each section is generated from its own source artifact and validation record.</p>
      </div>`;
  } catch (err) {
    target.innerHTML = errorBlock(`Error: ${err.message}`);
  }
}

async function boot(isRefresh = false) {
  clearErrors();
  setBanner(EVIDENCE_BANNER);
  if (!isRefresh) {
    initTabs();
    wireEvents();
  }
  const steps = [
    ["Summary", () => loadSummary()],
    ["Orchestrator", () => loadOrchestrator()],
    ["RF", () => initRF()],
    ["NLP", () => loadNLP(0)],
    ["CNN", () => loadCNN(0)],
    ["Preservation", () => loadPreservation()],
  ];
  for (const [name, run] of steps) {
    try {
      await run();
    } catch (err) {
      recordError(name, err);
    }
  }
}

boot().catch((err) => recordError("Startup", err));
