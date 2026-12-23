const HF_BASE = "https://huggingface.co/datasets/tahadhiab/mcp-eval-results/resolve/main";
const MODELS = [
  "ara-reason-qwen3-1.7b-grpo",
  "qwen3-1.7b-base",
  "qwen2.5-3b-instruct",
];

let currentSuite = "core_bilingual_v1";
let sortKey = "pass_at_1";
let sortDir = "desc";
let cache = {};

const fmtPct = (v) => (v === null || v === undefined ? "N/A" : `${(Number(v) * 100).toFixed(1)}%`);
const fmtNum = (v, digits = 1) => (v === null || v === undefined ? "—" : Number(v).toFixed(digits));

function extractRow(model, data) {
  const m = data.metrics || data;
  const byLang = m.by_language || data.by_language || {};
  const ar = m.ar_success_rate ?? byLang.ar?.task_success_rate ?? byLang.ar?.pass_at_1 ?? null;
  const en = m.en_success_rate ?? byLang.en?.task_success_rate ?? byLang.en?.pass_at_1 ?? null;
  const passAtK = m.pass_at_k || {};
  const passAt1 = passAtK["1"] ?? passAtK[1] ?? m.task_success_rate ?? null;
  const gap = m.ar_en_gap_pp?.value ?? m.ar_en_gap_pp ?? null;
  const failures = m.failure_counts || data.failure_counts || m.failure_taxonomy || {};
  return {
    model,
    pass_at_1: passAt1,
    ar,
    en,
    ar_en_gap_pp: gap,
    schema_valid_rate: m.schema_valid_rate ?? null,
    abstention_f1: m.abstention_f1 ?? null,
    recovery_success_rate: m.recovery_success_rate ?? null,
    end_to_end_latency_ms: m.end_to_end_latency_ms?.mean ?? m.end_to_end_latency_ms ?? null,
    failures,
  };
}

async function fetchSuite(suite) {
  if (cache[suite]) return cache[suite];
  const rows = [];
  for (const model of MODELS) {
    const url = `${HF_BASE}/${model}/${suite}/summary.json`;
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${model}/${suite}/summary.json`);
    }
    const data = await resp.json();
    rows.push(extractRow(model, data));
  }
  cache[suite] = rows;
  return rows;
}

function renderTable(rows) {
  const sorted = [...rows].sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    if (av === null && bv === null) return 0;
    if (av === null) return 1;
    if (bv === null) return -1;
    const cmp = typeof av === "string" ? av.localeCompare(bv) : av - bv;
    return sortDir === "asc" ? cmp : -cmp;
  });

  const tbody = document.getElementById("leaderboard-body");
  tbody.innerHTML = sorted
    .map(
      (r) => `
      <tr>
        <td class="model-name">${r.model}</td>
        <td class="num">${fmtPct(r.pass_at_1)}</td>
        <td class="num">${fmtPct(r.ar)}</td>
        <td class="num">${fmtPct(r.en)}</td>
        <td class="num">${fmtNum(r.ar_en_gap_pp, 1)}</td>
        <td class="num">${fmtPct(r.schema_valid_rate)}</td>
        <td class="num">${fmtPct(r.abstention_f1)}</td>
        <td class="num">${fmtPct(r.recovery_success_rate)}</td>
        <td class="num">${fmtNum(r.end_to_end_latency_ms, 0)}</td>
      </tr>`
    )
    .join("");
}

function renderTaxonomy(rows) {
  const grid = document.getElementById("taxonomy-grid");
  grid.innerHTML = rows
    .map((r) => {
      const entries = Object.entries(r.failures || {}).sort((a, b) => b[1] - a[1]);
      const body = entries.length
        ? entries
            .map(
              ([code, count]) =>
                `<div class="tax-row"><span class="tax-code">${code}</span><span>${count}</span></div>`
            )
            .join("")
        : `<div class="muted">No failures recorded.</div>`;
      return `<div class="tax-card"><h3>${r.model}</h3>${body}</div>`;
    })
    .join("");
}

async function loadSuite(suite) {
  currentSuite = suite;
  const status = document.getElementById("load-status");
  status.textContent = `Loading verified results for ${suite}…`;
  try {
    const rows = await fetchSuite(suite);
    renderTable(rows);
    renderTaxonomy(rows);
    status.textContent = `Loaded ${rows.length} verified models from tahadhiab/mcp-eval-results`;
  } catch (err) {
    document.getElementById("leaderboard-body").innerHTML = "";
    document.getElementById("taxonomy-grid").innerHTML = "";
    status.textContent = `Error: ${err.message}`;
  }
}

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    loadSuite(btn.dataset.suite);
  });
});

document.querySelectorAll("th.sortable").forEach((th) => {
  th.addEventListener("click", () => {
    const key = th.dataset.sort;
    if (sortKey === key) {
      sortDir = sortDir === "desc" ? "asc" : "desc";
    } else {
      sortKey = key;
      sortDir = key === "end_to_end_latency_ms" ? "asc" : "desc";
    }
    if (cache[currentSuite]) renderTable(cache[currentSuite]);
  });
});

loadSuite(currentSuite);
