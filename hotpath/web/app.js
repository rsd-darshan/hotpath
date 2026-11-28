let _lastTraces = [];
let _traceFilter = "all";
let _lastAuditData = null;
let _lastAuditHtml = "";
let _lastAuditName = "hotpath_shadow_audit.html";
let _tourIdx = 0;
let _activeSnip = "openai";

const TOUR_STEPS = [
  {
    target: "sec-hero",
    title: "1. What Hotpath Does (In Plain English)",
    body: "Think of GPT-4o or Claude like a $500/hr master chef. Companies waste 75-85% of their AI bill asking that master chef to repeat boring sorting and routing chores 50,000 times a day. Hotpath plugs in with 1 line (base_url) and automatically compiles repetitive steps into tiny 1ms specialist mini-brains.",
    tip: "Zero SDK rewrite: works with OpenAI (/v1/chat/completions + SSE), Anthropic (/v1/messages), and exports Prometheus /metrics.",
    actionLabel: "Load 3 Live Workloads",
    actionFn: () => document.getElementById("btn-demo").click(),
  },
  {
    target: "sec-kpis",
    title: "2. Live Cost Savings & Speedup",
    body: "Once Hotpath verifies a specialist cartridge on unseen holdout traces (>=96% confident parity), live routine traffic shifts automatically from ~800ms Frontier calls down to <2ms CPU mini-brains — cutting spend 70-85% while logging real outputs.",
    tip: "Look at Live Post-Compile Savings & Safe Escalations right above.",
  },
  {
    target: "sec-playground",
    title: "3. Try the Smart Bouncer (Routine vs. Weird Edge Cases)",
    body: "Routine requests hit an isolated mini-brain in ~2ms (even returning validated JSON!). Whenever a weird input or pinned high-risk label shows up, Hotpath's Smart Bouncer refuses to guess and hands it straight back to GPT/Claude.",
    tip: "Try clicking 'Freight: Detention claim' (JSON mode) then 'Tricky OOD: Maritime law'!",
    actionLabel: "Test OOD Escalation Now",
    actionFn: () => {
      closeTour();
      document.getElementById("sec-playground").scrollIntoView({ behavior: "smooth", block: "center" });
      document.getElementById("pg-input").value = "My dog ate the physical paper contract and I need maritime admiralty legal representation in Panama.";
      runPlayground();
    },
  },
  {
    target: "sec-skills",
    title: "4. Per-Skill Guardrails, Drift Protection & 1-Click Rollback",
    body: "Each cartridge has its own confidence slider, optional 'Always-Escalate' high-risk label pin, Confusion Matrix inspector, prompt-hash drift auto-invalidation, and instant version rollback (v2 -> v1).",
    tip: "Click 'Simulate Prompt Drift' in the top bar anytime to watch the guard invalidate a stale cartridge live.",
    actionLabel: "Trigger Drift Guard Live",
    actionFn: () => {
      closeTour();
      document.getElementById("btn-drift").click();
    },
  },
  {
    target: "sec-audit",
    title: "5. Test Your Own Logs + Live Pareto Threshold Slider",
    body: "Want proof on YOUR own data? Drop an anonymized JSONL/CSV file right into the Shadow Audit Studio, drag the Confidence Pareto Slider (0.50 -> 0.98) to see Offload % vs. Accuracy vs. Monthly $ Saved in real time, and download a standalone executive HTML report.",
    tip: "Runs strictly offline on a 75/25 holdout split without touching live users.",
    actionLabel: "Load Sample Freight Audit",
    actionFn: async () => {
      closeTour();
      document.getElementById("sec-audit").scrollIntoView({ behavior: "smooth", block: "center" });
      await loadAuditSample("freight_router");
      await runBrowserAudit();
    },
  },
  {
    target: "sec-roi",
    title: "6. Estimate Your Annual Dollar Savings",
    body: "Drag the sliders in the ROI Calculator to match your monthly agent call volume and current frontier model. Every number includes fallback traffic so the math stays conservative and real.",
    tip: "Reopen this guide anytime by clicking 'Interactive Tour' in the top bar.",
  },
];

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = "none"; }, 3800);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function getHeroSnippet(kind) {
  const base = window.location.origin;
  if (kind === "anthropic") {
    return `import anthropic

client = anthropic.Anthropic(
  base_url="${base}",
  api_key="your-anthropic-key"
)
# Drop-in /v1/messages with automatic mini-brain offload`;
  }
  if (kind === "curl") {
    return `curl ${base}/v1/chat/completions \\
  -H "Authorization: Bearer $OPENAI_API_KEY" \\
  -H "X-Hotpath-Workflow: freight_router" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Signed POD attached for load #55123"}]}'`;
  }
  return `from openai import OpenAI

client = OpenAI(
  base_url="${base}/v1",
  api_key="your-openai-key"
)
# Supports stream=True SSE, JSON mode & X-Hotpath-* headers`;
}

function renderHeroSnippet() {
  document.getElementById("hero-code").textContent = getHeroSnippet(_activeSnip);
  document.querySelectorAll(".snip-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.snip === _activeSnip);
  });
}

function clearTourHighlights() {
  document.querySelectorAll(".tour-highlight").forEach((el) => el.classList.remove("tour-highlight"));
}

function renderTourStep() {
  clearTourHighlights();
  const step = TOUR_STEPS[_tourIdx];
  document.getElementById("tour-step-pill").textContent = `Step ${_tourIdx + 1} of ${TOUR_STEPS.length}`;
  document.getElementById("tour-title").textContent = step.title;
  document.getElementById("tour-body").textContent = step.body;
  document.getElementById("tour-tip").textContent = step.tip;
  document.getElementById("tour-prev").disabled = _tourIdx === 0;
  document.getElementById("tour-next").textContent = _tourIdx === TOUR_STEPS.length - 1 ? "Finish Tour" : "Next Step";

  const actBtn = document.getElementById("tour-action");
  if (step.actionLabel && step.actionFn) {
    actBtn.style.display = "inline-block";
    actBtn.textContent = step.actionLabel;
    actBtn.onclick = step.actionFn;
  } else {
    actBtn.style.display = "none";
  }

  const targetEl = document.getElementById(step.target);
  if (targetEl) {
    targetEl.classList.add("tour-highlight");
    targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function openTour(startIdx = 0) {
  _tourIdx = startIdx;
  document.getElementById("tour-backdrop").style.display = "flex";
  renderTourStep();
}

function closeTour() {
  clearTourHighlights();
  document.getElementById("tour-backdrop").style.display = "none";
  try { localStorage.setItem("hotpath_tour_seen_v4", "1"); } catch (_) {}
}

async function apiJson(url, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  try {
    const tok = sessionStorage.getItem("hotpath_admin_token");
    if (tok && !headers.Authorization) {
      headers.Authorization = `Bearer ${tok}`;
    }
  } catch (_) {}
  let res = await fetch(url, Object.assign({}, opts, { headers }));
  if (res.status === 401) {
    const entered = window.prompt("This Hotpath instance requires an Admin Token (HOTPATH_ADMIN_TOKEN):");
    if (entered && entered.trim()) {
      try { sessionStorage.setItem("hotpath_admin_token", entered.trim()); } catch (_) {}
      headers.Authorization = `Bearer ${entered.trim()}`;
      res = await fetch(url, Object.assign({}, opts, { headers }));
    }
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function fetchDashboard() {
  try {
    const data = await apiJson("/api/dashboard");
    _lastTraces = data.recent_traces || [];
    renderDrift(data.drift_events || [], data.skills || []);
    renderSummary(data.summary);
    renderCharts(data.summary, data.skills || []);
    renderWorkflowBreakdown(data.workflow_breakdown || []);
    renderHotpaths(data.hotpaths || [], data.skills || []);
    renderSkills(data.skills || []);
    renderTraces(_lastTraces);
  } catch (err) {
    showToast(`Dashboard error: ${err.message}`);
  }
}

function renderDrift(events, skills) {
  const banner = document.getElementById("drift-banner");
  const open = events.filter((e) => !e.resolved);
  if (!open.length) {
    banner.style.display = "none";
    return;
  }
  const latest = open[0];
  const sk = skills.find((s) => s.skill_id === latest.skill_id);
  const wfId = sk ? sk.workflow_id : "";
  banner.style.display = "flex";
  banner.innerHTML = `
    <div>
      <strong>Prompt/Schema Drift Guard Triggered:</strong>
      <code>${escapeHtml(sk ? sk.name : latest.skill_id)}</code> changed (<code>${escapeHtml(latest.reason)}</code>) —
      automatically invalidated to <strong>STALE</strong> and routed safely back to Frontier.
    </div>
    ${wfId ? `<button class="btn-sm btn-primary" data-action="recompile" data-wf="${escapeHtml(wfId)}" data-name="${escapeHtml(sk.name)}">Recompile Cartridge</button>` : ""}
  `;
}

function renderSummary(s) {
  const pct = s.live_total_calls > 0 ? s.live_savings_pct : s.savings_pct;
  const offload = s.live_total_calls > 0 ? s.live_offload_pct : s.offload_pct;
  document.getElementById("kpi-saved").textContent = `${(pct || 0).toFixed(1)}%`;
  document.getElementById("kpi-saved-usd").textContent = `$${(s.live_saved_usd || s.saved_usd || 0).toFixed(4)} saved (${s.live_total_calls || 0} live calls)`;
  document.getElementById("kpi-offload").textContent = `${(offload || 0).toFixed(1)}%`;
  document.getElementById("kpi-hits").textContent = `${s.specialist_hits || 0} served by mini-brains`;

  const specMs = s.specialist_avg_ms || 0;
  const frontMs = s.frontier_avg_ms || 0;
  document.getElementById("kpi-lat").textContent = specMs > 0 ? `${specMs.toFixed(2)} ms` : "—";
  if (specMs > 0 && frontMs > 0) {
    const x = Math.round(frontMs / specMs);
    document.getElementById("kpi-lat-hint").textContent = `vs ${frontMs.toFixed(0)} ms frontier (${x}x faster)`;
  } else {
    document.getElementById("kpi-lat-hint").textContent = "vs frontier baseline";
  }
  document.getElementById("kpi-esc").textContent = String(s.safe_escalations || 0);
}

function renderCharts(s, skills) {
  const latEl = document.getElementById("chart-latency");
  const splitEl = document.getElementById("chart-split");
  if (!skills.length) {
    latEl.innerHTML = `<div class="empty">Load the demo to view latency bars.</div>`;
    splitEl.innerHTML = `<div class="empty">Load the demo to view live routing split.</div>`;
    return;
  }

  const fMs = Math.max(s.frontier_avg_ms || 800, 1);
  const sMs = Math.max(s.specialist_avg_ms || 1.5, 0.1);
  const specBarW = Math.max(8, Math.round((sMs / fMs) * 320));
  const speedup = Math.round(fMs / sMs);

  latEl.innerHTML = `
    <svg width="100%" viewBox="0 0 360 92">
      <text x="0" y="14" fill="#94a3b8" font-size="11">Frontier API Avg (${fMs.toFixed(0)} ms)</text>
      <rect x="0" y="20" width="320" height="18" rx="5" fill="#ef4444" opacity="0.85" />
      <text x="0" y="58" fill="#94a3b8" font-size="11">Hotpath Mini-Brain Avg (${sMs.toFixed(2)} ms · ${speedup}x faster)</text>
      <rect x="0" y="64" width="${specBarW}" height="18" rx="5" fill="#22c55e" />
    </svg>
  `;

  const hits = Number(s.specialist_hits || 0);
  const esc = Number(s.safe_escalations || 0);
  const totalLive = Math.max(hits + esc, 1);
  const hitW = Math.round((hits / totalLive) * 320);
  const escW = Math.max(0, 320 - hitW);
  const hitPct = ((hits / totalLive) * 100).toFixed(1);
  const escPct = ((esc / totalLive) * 100).toFixed(1);

  splitEl.innerHTML = `
    <svg width="100%" viewBox="0 0 360 92">
      <text x="0" y="16" fill="#cbd5e1" font-size="11.5">Post-Compile Live Traffic (${hits + esc} requests)</text>
      <rect x="0" y="28" width="${hitW}" height="24" rx="5" fill="#22c55e" />
      <rect x="${hitW}" y="28" width="${escW}" height="24" rx="5" fill="#a855f7" />
      <text x="0" y="72" fill="#86efac" font-size="11">Mini-Brain Offload: ${hits} (${hitPct}%)</text>
      <text x="175" y="72" fill="#d8b4fe" font-size="11">Safe Escalation: ${esc} (${escPct}%)</text>
    </svg>
  `;
}

function renderWorkflowBreakdown(rows) {
  const tbody = document.getElementById("wf-breakdown-body");
  if (!tbody) return;
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty">Load the demo to view per-workflow savings breakdown.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map((r) => {
    const cls = r.status === "live" ? "badge-live" : r.status === "stale" ? "badge-stale" : "badge-shadow";
    return `
      <tr>
        <td style="font-weight:600;">${escapeHtml(r.workflow_name)}</td>
        <td><span class="badge ${cls}">${escapeHtml(r.status)}</span></td>
        <td class="mono">${r.live_calls}</td>
        <td class="mono" style="color:#38bdf8;">${Number(r.offload_pct).toFixed(1)}% (${r.specialist_hits})</td>
        <td class="mono" style="color:#d8b4fe;">${r.escalations}</td>
        <td class="mono">${r.spec_avg_ms > 0 ? Number(r.spec_avg_ms).toFixed(2) + " ms" : "—"}</td>
        <td class="mono" style="color:#4ade80;">-${Number(r.savings_pct).toFixed(1)}% ($${Number(r.saved_usd).toFixed(4)})</td>
      </tr>
    `;
  }).join("");
}

function renderHotpaths(hotpaths, skills) {
  const el = document.getElementById("hotpaths-list");
  if (!hotpaths.length) {
    el.innerHTML = `<div class="empty">No repetitive workflows detected yet. Load the demo or send proxy traffic.</div>`;
    return;
  }
  const compiledByWf = new Map(skills.map((s) => [s.workflow_id, s]));
  el.innerHTML = hotpaths.map((h) => {
    const sk = compiledByWf.get(h.workflow_id);
    const statusBadge = sk
      ? `<span class="badge badge-${sk.status === "live" ? "live" : sk.status === "stale" ? "stale" : "shadow"}">compiled (${escapeHtml(sk.status)})</span>`
      : (h.compilable
          ? `<span class="badge badge-frontier">ready to compile</span>`
          : `<span class="badge badge-paused">collecting traces</span>`);
    return `
      <div class="hp-card">
        <div class="skill-top">
          <div>
            <strong style="font-size:13.5px;">${escapeHtml(sk ? sk.name : h.suggested_name)}</strong>
            <div class="mono" style="color:var(--muted);font-size:11px;">${escapeHtml(h.workflow_id)} · ${h.total_calls} calls · ${h.distinct_outputs} classes</div>
          </div>
          ${statusBadge}
        </div>
        <div style="font-size:12px;color:var(--muted);">
          30-day projection: <strong style="color:#4ade80;">$${Math.round(h.projected_monthly_savings_usd || 0).toLocaleString()}/mo</strong>
          · @ 500k/mo: <strong style="color:#38bdf8;">$${Math.round(((h.total_frontier_cost_usd || 0) / Math.max(h.total_calls || 1, 1)) * 500000 * 0.82).toLocaleString()}/mo</strong>
        </div>
        <div style="display:flex;gap:8px;margin-top:auto;">
          <button class="btn-sm ${!sk ? "btn-primary" : ""}" data-action="recompile" data-wf="${escapeHtml(h.workflow_id)}" data-name="${escapeHtml(sk ? sk.name : h.suggested_name)}">
            ${sk ? "Compile New Version" : "Compile Cartridge"}
          </button>
        </div>
      </div>
    `;
  }).join("");
}

function renderSkills(skills) {
  const grid = document.getElementById("skills-grid");
  if (!skills.length) {
    grid.innerHTML = `<div class="empty">No compiled cartridges yet. Click <strong>Load 3-Workload Live Demo</strong> above.</div>`;
    return;
  }
  grid.innerHTML = skills.map((sk) => {
    const badgeCls = sk.status === "live" ? "badge-live"
      : sk.status === "shadow" ? "badge-shadow"
      : sk.status === "stale" ? "badge-stale"
      : "badge-paused";
    const speedup = sk.avg_specialist_ms > 0 ? Math.round(sk.avg_frontier_ms / sk.avg_specialist_ms) : 0;
    const toggleTarget = sk.status === "live" ? "paused" : "live";
    const toggleLabel = sk.status === "live" ? "Pause" : "Flip Live";
    const confThr = sk.confidence_threshold != null ? sk.confidence_threshold : 0.80;
    const canaryPct = sk.canary_pct != null ? Number(sk.canary_pct) : 100;
    const canaryChoices = Array.from(new Set([0, 10, 25, 50, 100, canaryPct])).sort((a, b) => a - b);
    const canaryOpts = canaryChoices
      .map((p) => `<option value="${p}" ${p === canaryPct ? "selected" : ""}>Canary: ${p}% live (${100 - p}% shadow control)</option>`)
      .join("");
    const pinned = (sk.always_escalate_labels || [])[0] || "";
    const labelOpts = `<option value="">None (offload all confident labels)</option>` +
      (sk.labels || []).map((l) => `<option value="${escapeHtml(l)}" ${l === pinned ? "selected" : ""}>Always escalate: ${escapeHtml(l)}</option>`).join("");

    return `
      <div class="skill-card">
        <div class="skill-top">
          <div>
            <h4>${escapeHtml(sk.name)} <span class="ver-tag">v${sk.version || 1}</span></h4>
            <div class="mono" style="color:var(--muted)">${escapeHtml(sk.skill_id)} · ${sk.artifact_size_kb} KB</div>
          </div>
          <span class="badge ${badgeCls}">${escapeHtml(sk.status)}</span>
        </div>
        <div class="stat-rows">
          <div><span>Confident Parity</span>${(sk.shadow_agreement * 100).toFixed(1)}% (${sk.shadow_confident_samples || sk.shadow_samples})</div>
          <div><span>Speed</span>${sk.avg_specialist_ms.toFixed(2)}ms (${speedup}x)</div>
          <div><span>Diversity Filter</span>${sk.train_samples_kept}/${sk.train_samples_raw} kept</div>
          <div><span>Prompt Hash</span>${escapeHtml((sk.prompt_hash || "—").slice(0, 8))}</div>
        </div>
        <div class="guardrail-box">
          <div class="guardrail-row">
            <span>Confidence Gate</span>
            <strong class="mono" id="thr-val-${escapeHtml(sk.skill_id)}">${Math.round(confThr * 100)}%</strong>
          </div>
          <input type="range" min="0.55" max="0.98" step="0.01" value="${confThr}" data-action="skill-thr" data-sid="${escapeHtml(sk.skill_id)}" />
          <div class="guardrail-row" style="margin-top:2px;">
            <span>Gradual Canary Rollout</span>
          </div>
          <select style="padding:5px 8px;font-size:11.5px;" data-action="skill-canary" data-sid="${escapeHtml(sk.skill_id)}">
            ${canaryOpts}
          </select>
          <div class="guardrail-row" style="margin-top:2px;">
            <span>High-Risk Pin</span>
          </div>
          <select style="padding:5px 8px;font-size:11.5px;" data-action="skill-pin" data-sid="${escapeHtml(sk.skill_id)}">
            ${labelOpts}
          </select>
        </div>
        <div class="skill-actions">
          ${sk.status === "stale"
            ? `<button class="btn-sm btn-primary" data-action="recompile" data-wf="${escapeHtml(sk.workflow_id)}" data-name="${escapeHtml(sk.name)}">Recompile</button>`
            : `<button class="btn-sm ${sk.status !== "live" ? "btn-primary" : ""}" data-action="status" data-sid="${escapeHtml(sk.skill_id)}" data-status="${toggleTarget}">${toggleLabel}</button>`}
          <button class="btn-sm" data-action="shadow" data-sid="${escapeHtml(sk.skill_id)}">Holdout Shadow</button>
          <button class="btn-sm" data-action="report" data-sid="${escapeHtml(sk.skill_id)}">Confusion Matrix</button>
          <button class="btn-sm" data-action="export" data-sid="${escapeHtml(sk.skill_id)}">Export .zip</button>
          ${(sk.versions_count || 1) > 1
            ? `<button class="btn-sm" data-action="rollback" data-sid="${escapeHtml(sk.skill_id)}">Rollback</button>`
            : ""}
        </div>
      </div>
    `;
  }).join("");
}

function renderTraces(traces) {
  const tbody = document.getElementById("traces-body");
  const filtered = traces
    .map((t, origIdx) => ({ t, origIdx }))
    .filter(({ t }) => {
      if (_traceFilter === "specialist") return t.served_by.startsWith("skill:");
      if (_traceFilter === "escalated") return t.served_by === "escalated_to_frontier";
      if (_traceFilter === "drift") return t.served_by === "drift_fallback";
      return true;
    });
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty">No matching traces for filter '${escapeHtml(_traceFilter)}'.</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.slice(0, 18).map(({ t, origIdx }) => {
    let badge = `<span class="badge badge-frontier">frontier</span>`;
    if (t.served_by.startsWith("skill:")) {
      badge = `<span class="badge badge-live">${escapeHtml(t.served_by)}</span>`;
    } else if (t.served_by === "drift_fallback") {
      badge = `<span class="badge badge-stale">drift fallback</span>`;
    } else if (t.served_by === "escalated_to_frontier") {
      badge = `<span class="badge badge-escalated">safe escalation</span>`;
    }
    const out = t.specialist_output || t.frontier_output || "—";
    const conf = t.confidence != null ? `${(t.confidence * 100).toFixed(1)}%` : "—";
    return `
      <tr data-action="inspect-trace" data-idx="${origIdx}">
        <td>${badge}</td>
        <td class="trunc" title="${escapeHtml(t.user_input)}">${escapeHtml(t.user_input)}</td>
        <td class="mono trunc" title="${escapeHtml(out)}">${escapeHtml(out)}</td>
        <td class="mono">${conf}</td>
        <td class="mono">${Number(t.latency_ms).toFixed(2)} ms</td>
      </tr>
    `;
  }).join("");
}

function inspectTrace(idx) {
  const t = _lastTraces[idx];
  if (!t) return;
  const saved = Math.max(0, (t.frontier_cost_usd || 0) - (t.actual_cost_usd || 0));
  const actualOut = t.specialist_output || t.frontier_output || "—";
  document.getElementById("trace-detail").innerHTML = `
    <div class="stat-rows" style="margin-bottom:10px;">
      <div><span>Served By</span>${escapeHtml(t.served_by)}</div>
      <div><span>Latency</span>${Number(t.latency_ms).toFixed(2)} ms</div>
      <div><span>Confidence</span>${t.confidence != null ? (t.confidence * 100).toFixed(1) + "%" : "—"}</div>
      <div><span>Saved This Call</span>$${saved.toFixed(6)}</div>
    </div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">System Prompt</div>
    <pre class="mono" style="white-space:pre-wrap;background:#080d18;padding:8px;border-radius:8px;margin-bottom:10px;color:#94a3b8;">${escapeHtml(t.system_prompt || "(none)")}</pre>
    <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">User Input</div>
    <pre class="mono" style="white-space:pre-wrap;background:#080d18;padding:8px;border-radius:8px;margin-bottom:10px;">${escapeHtml(t.user_input)}</pre>
    <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">Actual Returned Output</div>
    <pre class="mono" style="white-space:pre-wrap;background:#080d18;padding:8px;border-radius:8px;color:#86efac;">${escapeHtml(actualOut)}</pre>
  `;
  document.getElementById("trace-modal").style.display = "flex";
}

function renderConfusionMatrixHtml(rep) {
  const labels = rep.labels || [];
  const cm = rep.confusion_matrix || [];
  let cmHtml = "";
  if (labels.length && cm.length) {
    const header = `<tr><th>True \\ Pred</th>${labels.map((l) => `<th title="${escapeHtml(l)}">${escapeHtml(l.slice(0, 12))}</th>`).join("")}</tr>`;
    const rows = cm.map((row, i) => {
      const cells = row.map((val, j) => {
        const cls = val > 0 ? (i === j ? "cm-diag" : "cm-err") : "";
        return `<td class="${cls}">${val}</td>`;
      }).join("");
      return `<tr><th style="text-align:left;">${escapeHtml(labels[i])}</th>${cells}</tr>`;
    }).join("");
    cmHtml = `<div style="overflow-x:auto;"><table class="cm-table"><thead>${header}</thead><tbody>${rows}</tbody></table></div>`;
  }

  const perCls = (rep.per_class_metrics || []).map((m) => `
    <tr>
      <td class="mono">${escapeHtml(m.label)}</td>
      <td class="mono">${m.support}</td>
      <td class="mono">${(m.precision * 100).toFixed(1)}%</td>
      <td class="mono">${(m.recall * 100).toFixed(1)}%</td>
      <td class="mono">${(m.offload_rate * 100).toFixed(1)}%</td>
    </tr>
  `).join("");

  const disList = (rep.disagreements || []).length
    ? rep.disagreements.map((d) => `
        <div style="background:#080d18;border:1px solid #2b2238;border-radius:8px;padding:8px 10px;margin-top:6px;font-size:12px;">
          <div style="color:#e2e8f0;">${escapeHtml(d.input)}</div>
          <div class="mono" style="margin-top:4px;color:var(--muted);">
            Frontier: <strong style="color:#38bdf8;">${escapeHtml(d.frontier_output)}</strong> ·
            Specialist: <strong style="color:#fca5a5;">${escapeHtml(d.specialist_output)}</strong> ·
            Conf: ${(d.confidence * 100).toFixed(1)}% ·
            ${d.escalated ? `<span style="color:#86efac;">Safely Escalated</span>` : `<span style="color:#f87171;">Confident Mismatch</span>`}
          </div>
        </div>
      `).join("")
    : `<div style="color:#86efac;font-size:12.5px;margin-top:6px;">Zero disagreements on holdout evaluation!</div>`;

  return `
    <div style="font-size:16px;font-weight:700;margin-bottom:6px;">${escapeHtml(rep.skill_name)}</div>
    <div class="stat-rows" style="margin-bottom:10px;">
      <div><span>Confident Parity</span>${(rep.agreement_on_confident * 100).toFixed(1)}% (${rep.confident_samples}/${rep.samples_evaluated})</div>
      <div><span>Escalated to Frontier</span>${rep.escalated_samples} samples</div>
      <div><span>CPU p50 / p95</span>${rep.specialist_p50_ms}ms / ${rep.specialist_p95_ms}ms</div>
      <div><span>Gate Verdict</span>${rep.eligible_for_promotion ? "PASS" : "HELD"}</div>
    </div>
    <div style="font-size:12.5px;font-weight:700;margin-top:8px;">Confusion Matrix (Holdout)</div>
    ${cmHtml}
    ${perCls ? `<div style="font-size:12.5px;font-weight:700;margin-top:12px;">Per-Class Precision / Recall / Offload</div>
      <table class="cm-table"><thead><tr><th>Label</th><th>Support</th><th>Precision</th><th>Recall</th><th>Offload</th></tr></thead><tbody>${perCls}</tbody></table>` : ""}
    <div style="font-size:12.5px;font-weight:700;margin-top:12px;">Disagreement Inspector</div>
    ${disList}
  `;
}

async function openSkillReport(skillId) {
  try {
    const rep = await apiJson(`/api/skills/${skillId}/report`);
    document.getElementById("report-detail").innerHTML = renderConfusionMatrixHtml(rep);
    document.getElementById("report-modal").style.display = "flex";
  } catch (err) {
    showToast(`Report unavailable: ${err.message}`);
  }
}

async function runPlayground() {
  const input = document.getElementById("pg-input").value.trim();
  const jsonMode = document.getElementById("pg-json-mode").checked;
  if (!input) {
    showToast("Type or select a sample message first.");
    return;
  }
  try {
    const d = await apiJson("/api/playground", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_input: input, json_mode: jsonMode }),
    });
    const box = document.getElementById("pg-verdict");
    const isSpec = d.action === "serve_specialist";
    const badge = isSpec
      ? `<span class="badge badge-live">SERVED BY MINI-BRAIN (${d.latency_ms}ms · -98% cost)</span>`
      : `<span class="badge badge-escalated">ESCALATED SAFELY TO FRONTIER</span>`;

    const displayOut = isSpec
      ? (d.structured_json ? JSON.stringify(d.structured_json, null, 2) : d.output)
      : "Handed back to GPT/Claude — specialist refused to guess";

    const wireHdrs = d.wire_headers
      ? `<div class="mono" style="font-size:11px;color:#7dd3fc;background:#050911;padding:6px 8px;border-radius:6px;">${
          Object.entries(d.wire_headers).map(([k, v]) => `${escapeHtml(k)}: ${escapeHtml(v)}`).join("  ·  ")
        }</div>`
      : "";

    const speedupX = isSpec && d.latency_ms > 0 ? Math.max(1, Math.round(820 / d.latency_ms)) : 1;
    const raceHtml = isSpec
      ? `<div class="race-box">
          <div class="race-row">
            <div class="race-head"><span style="color:#86efac;">Hotpath Mini-Brain</span><span>${d.latency_ms} ms (${speedupX}x faster)</span></div>
            <div class="race-track"><div id="race-spec-bar" class="race-fill-spec"></div></div>
          </div>
          <div class="race-row">
            <div class="race-head"><span style="color:#fca5a5;">Frontier API Baseline</span><span>~820 ms</span></div>
            <div class="race-track"><div id="race-front-bar" class="race-fill-front"></div></div>
          </div>
        </div>`
      : "";

    const topPredsHtml = (d.top_predictions && d.top_predictions.length)
      ? `<div class="race-box" style="gap:5px;">
          <div style="font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:0.4px;">Calibrated Class Probabilities (Top ${d.top_predictions.length})</div>
          ${d.top_predictions.map((tp, idx) => {
            const pct = Math.round(Number(tp.probability) * 1000) / 10;
            const barColor = idx === 0 ? (isSpec ? "#22c55e" : "#a855f7") : "#475569";
            return `<div class="race-row">
              <div class="race-head"><span>${escapeHtml(tp.label)}</span><span>${pct.toFixed(1)}%</span></div>
              <div class="race-track" style="height:7px;"><div style="height:100%;width:${Math.max(2, pct)}%;background:${barColor};border-radius:999px;"></div></div>
            </div>`;
          }).join("")}
        </div>`
      : "";

    box.innerHTML = `
      <div>${badge}</div>
      ${raceHtml}
      <div style="margin-top:4px;">
        <div style="font-size:12px;color:var(--muted)">Routed Skill</div>
        <div style="font-size:16px;font-weight:700">${escapeHtml(d.skill_name || "None")}</div>
      </div>
      <div>
        <div style="font-size:12px;color:var(--muted)">${isSpec ? (jsonMode ? "Validated JSON Output" : "Specialist Output") : "Fallback Behavior"}</div>
        <pre class="mono" style="color:${isSpec ? "#4ade80" : "#d8b4fe"};font-size:12.5px;margin-top:4px;white-space:pre-wrap;background:#050911;padding:8px;border-radius:6px;">${escapeHtml(displayOut)}</pre>
      </div>
      ${topPredsHtml}
      <div class="stat-rows">
        <div><span>Confidence</span>${(d.specialist_confidence * 100).toFixed(1)}%</div>
        <div><span>OOD Cosine</span>${d.ood_cosine.toFixed(3)}</div>
        <div><span>Entropy</span>${d.normalized_entropy.toFixed(3)}</div>
        <div><span>Router Conf</span>${(d.router_confidence * 100).toFixed(1)}%</div>
      </div>
      ${wireHdrs}
      <div style="font-size:12px;color:var(--muted)">${escapeHtml(d.reason)}</div>
    `;
    if (isSpec) {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          const sb = document.getElementById("race-spec-bar");
          const fb = document.getElementById("race-front-bar");
          if (sb) sb.style.width = "100%";
          if (fb) fb.style.width = "100%";
        });
      });
    }
  } catch (err) {
    showToast(`Playground error: ${err.message}`);
  }
}

const PII_PATTERNS = [
  { name: "EMAIL", re: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, token: "[EMAIL]" },
  { name: "SSN", re: /\b\d{3}-\d{2}-\d{4}\b/g, token: "[SSN]" },
  { name: "CARD", re: /(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)/g, token: "[CARD]" },
  { name: "PHONE", re: /(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}\b/g, token: "[PHONE]" },
  { name: "API_KEY", re: /\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,})\b/g, token: "[API_KEY]" },
];

function scanAuditPII() {
  const txt = document.getElementById("audit-content").value || "";
  let total = 0;
  for (const p of PII_PATTERNS) {
    const m = txt.match(p.re);
    if (m) total += m.length;
  }
  const badge = document.getElementById("pii-badge");
  if (!badge) return total;
  if (total === 0) {
    badge.className = "badge badge-live";
    badge.textContent = "Client-Side Privacy: 0 PII detected";
  } else {
    badge.className = "badge badge-shadow";
    badge.textContent = `Privacy Check: ${total} PII match${total > 1 ? "es" : ""} — click Redact PII Locally`;
  }
  return total;
}

function redactAuditPIILocally() {
  const el = document.getElementById("audit-content");
  let txt = el.value || "";
  let count = 0;
  for (const p of PII_PATTERNS) {
    txt = txt.replace(p.re, () => {
      count += 1;
      return p.token;
    });
  }
  el.value = txt;
  scanAuditPII();
  showToast(count > 0 ? `Redacted ${count} PII item(s) locally in your browser before upload!` : "No PII found — logs are clean.");
}

async function loadAuditSample(key) {
  try {
    const data = await apiJson(`/api/audit/sample/${key}`);
    document.getElementById("audit-name").value = data.name;
    document.getElementById("audit-format").value = "jsonl";
    document.getElementById("audit-content").value = data.content;
    scanAuditPII();
    showToast(`Loaded ${data.rows} sample ${data.name} traces — click Run Instant Shadow Audit!`);
  } catch (err) {
    showToast(`Failed loading sample: ${err.message}`);
  }
}

function renderAuditResultAtThreshold(thrVal) {
  const d = _lastAuditData;
  if (!d) return;
  const curve = d.shadow.threshold_curve || [];
  let pt = curve[0] || {
    threshold: thrVal,
    offload_pct: d.offload_rate_pct,
    confident_parity_pct: d.shadow.agreement_on_confident * 100,
    confident_samples: d.shadow.confident_samples,
    escalated_samples: d.shadow.escalated_samples,
  };
  let bestDiff = 99;
  for (const c of curve) {
    const diff = Math.abs(c.threshold - thrVal);
    if (diff < bestDiff) { bestDiff = diff; pt = c; }
  }

  const offloadRate = pt.offload_pct / 100.0;
  const frontierMo = d.frontier_monthly_usd;
  const hotpathMo = frontierMo * (1 - offloadRate) + (frontierMo * offloadRate * 0.03);
  const saveMo = Math.max(0, frontierMo - hotpathMo);
  const savePct = frontierMo > 0 ? (saveMo / frontierMo) * 100 : 0;
  const pass = pt.confident_parity_pct >= 96.0 && pt.offload_pct >= 50.0;

  document.getElementById("audit-pareto-badge").className = `badge ${pass ? "badge-live" : "badge-shadow"}`;
  document.getElementById("audit-pareto-badge").textContent = pass ? "PASSED PROMOTION GATE" : "TUNING / SHADOW";
  document.getElementById("audit-thr-label").textContent = `${Math.round(pt.threshold * 100)}%`;
  document.getElementById("audit-p-parity").textContent = `${pt.confident_parity_pct.toFixed(1)}%`;
  document.getElementById("audit-p-offload").textContent = `${pt.offload_pct.toFixed(1)}% (${pt.confident_samples}/${d.shadow.samples_evaluated})`;
  document.getElementById("audit-p-save").textContent = `$${Math.round(saveMo).toLocaleString()}/mo (-${savePct.toFixed(1)}%)`;
  document.getElementById("audit-p-annual").textContent = `$${Math.round(saveMo * 12).toLocaleString()}/yr`;
}

async function runBrowserAudit() {
  const content = document.getElementById("audit-content").value.trim();
  if (!content) {
    showToast("Paste JSONL/CSV traces or load a sample dataset first.");
    return;
  }
  const btn = document.getElementById("btn-run-audit");
  btn.disabled = true;
  btn.textContent = "Compiling & Shadow-Testing...";
  try {
    const d = await apiJson("/api/audit/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("audit-name").value.trim() || "Custom Workflow",
        format: document.getElementById("audit-format").value,
        monthly_calls: Number(document.getElementById("audit-calls").value) || 500000,
        cost_per_100k: Number(document.getElementById("audit-cost100k").value) || 234,
        content,
      }),
    });
    _lastAuditData = d;
    _lastAuditHtml = d.html_report || "";
    _lastAuditName = `${d.workflow_name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_audit.html`;
    document.getElementById("btn-download-audit").style.display = "inline-block";

    document.getElementById("audit-result").innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <span id="audit-pareto-badge" class="badge badge-live">PASSED PROMOTION GATE</span>
        <button class="btn-sm" id="btn-audit-cm">Inspect Confusion Matrix</button>
      </div>
      <div style="margin-top:4px;font-size:16px;font-weight:700;">${escapeHtml(d.workflow_name)}</div>
      <div class="pareto-box">
        <div class="slider-label" style="margin-bottom:4px;">
          <span>Live Confidence Threshold Pareto Slider</span>
          <strong id="audit-thr-label" class="mono">80%</strong>
        </div>
        <input type="range" id="audit-pareto-slider" min="0.50" max="0.98" step="0.02" value="0.80" />
      </div>
      <div class="stat-rows">
        <div><span>Confident Parity</span><span id="audit-p-parity" style="display:inline;color:var(--text);"></span></div>
        <div><span>Auto-Offload</span><span id="audit-p-offload" style="display:inline;color:var(--text);"></span></div>
        <div><span>CPU p50 Speed</span>${d.shadow.specialist_p50_ms}ms (${d.shadow.speedup_x}x)</div>
        <div><span>Projected Savings</span><span id="audit-p-save" style="display:inline;color:#4ade80;"></span></div>
      </div>
      <div style="font-size:12px;color:var(--muted);">
        Format: <code style="color:#7dd3fc;">${escapeHtml(d.detected_format || "jsonl")}</code> · Parsed ${d.rows_parsed} rows · Diversity kept ${d.diversity.kept_count}/${d.diversity.raw_count} · Cartridge ${d.cartridge_size_kb} KB · Annual: <strong id="audit-p-annual" style="color:#4ade80;"></strong>
      </div>
    `;
    renderAuditResultAtThreshold(0.80);
    document.getElementById("audit-pareto-slider").addEventListener("input", (e) => {
      renderAuditResultAtThreshold(Number(e.target.value));
    });
    document.getElementById("btn-audit-cm").addEventListener("click", () => {
      document.getElementById("report-detail").innerHTML = renderConfusionMatrixHtml(d.shadow);
      document.getElementById("report-modal").style.display = "flex";
    });
    showToast("Shadow Audit complete! Drag the Pareto slider or download the HTML report.");
  } catch (err) {
    showToast(`Audit error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Instant Shadow Audit";
  }
}

function updateROI() {
  const calls = Number(document.getElementById("roi-calls").value);
  const pct = Number(document.getElementById("roi-pct").value) / 100.0;
  const costPer100k = Number(document.getElementById("roi-model").value) * 100;
  const currentMonthly = (calls / 100000) * costPer100k;
  const hotpathMonthly = currentMonthly * (1 - pct) + (currentMonthly * pct * 0.02);
  const annualSaved = Math.max(0, (currentMonthly - hotpathMonthly) * 12);

  document.getElementById("roi-calls-val").textContent = calls.toLocaleString();
  document.getElementById("roi-pct-val").textContent = `${Math.round(pct * 100)}%`;
  document.getElementById("roi-current").textContent = `$${Math.round(currentMonthly).toLocaleString()}/mo`;
  document.getElementById("roi-hotpath").textContent = `$${Math.round(hotpathMonthly).toLocaleString()}/mo`;
  document.getElementById("roi-annual").textContent = `$${Math.round(annualSaved).toLocaleString()}/yr`;
}

// Delegated event handling (zero inline onclick -> zero stored XSS surface)
document.addEventListener("click", async (e) => {
  const el = e.target.closest("[data-action]");
  if (!el) return;
  const act = el.dataset.action;
  try {
    if (act === "status") {
      await apiJson(`/api/skills/${el.dataset.sid}/status`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status: el.dataset.status }),
      });
      showToast(`Skill ${el.dataset.sid} set to ${el.dataset.status.toUpperCase()}`);
      await fetchDashboard();
    } else if (act === "recompile") {
      await apiJson(`/api/compile/${el.dataset.wf}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: el.dataset.name }),
      });
      showToast(`Compiled new version of ${el.dataset.name} (now in SHADOW)`);
      await fetchDashboard();
    } else if (act === "shadow") {
      const rep = await apiJson(`/api/skills/${el.dataset.sid}/shadow?auto_promote=true`, { method: "POST" });
      showToast(`Holdout Shadow: ${(rep.agreement_on_confident * 100).toFixed(1)}% parity (${rep.confident_samples}/${rep.samples_evaluated} confident)`);
      await fetchDashboard();
    } else if (act === "report") {
      await openSkillReport(el.dataset.sid);
    } else if (act === "export") {
      const headers = {};
      try {
        const tok = sessionStorage.getItem("hotpath_admin_token");
        if (tok) headers.Authorization = `Bearer ${tok}`;
      } catch (_) {}
      const resp = await fetch(`/api/skills/${el.dataset.sid}/export`, { headers });
      if (!resp.ok) throw new Error(`Export failed (${resp.status})`);
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${el.dataset.sid}.hotpath.zip`;
      a.click();
      URL.revokeObjectURL(url);
      showToast(`Exported portable SHA-256 verified cartridge bundle (${el.dataset.sid}.hotpath.zip)`);
    } else if (act === "rollback") {
      const res = await apiJson(`/api/skills/${el.dataset.sid}/rollback`, { method: "POST" });
      showToast(`Rolled back ${el.dataset.sid} to v${res.rolled_back_to_version}!`);
      await fetchDashboard();
    } else if (act === "inspect-trace") {
      inspectTrace(Number(el.dataset.idx));
    }
  } catch (err) {
    showToast(err.message);
  }
});

document.addEventListener("input", (e) => {
  const el = e.target;
  if (el.dataset && el.dataset.action === "skill-thr") {
    const lbl = document.getElementById(`thr-val-${el.dataset.sid}`);
    if (lbl) lbl.textContent = `${Math.round(Number(el.value) * 100)}%`;
  }
});

document.addEventListener("change", async (e) => {
  const el = e.target;
  if (!el.dataset) return;
  try {
    if (el.dataset.action === "skill-thr") {
      await apiJson(`/api/skills/${el.dataset.sid}/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confidence_threshold: Number(el.value) }),
      });
      showToast(`Updated confidence gate to ${Math.round(Number(el.value) * 100)}%`);
    } else if (el.dataset.action === "skill-canary") {
      const pct = Number(el.value);
      await apiJson(`/api/skills/${el.dataset.sid}/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ canary_pct: pct }),
      });
      showToast(`Canary rollout set to ${pct}% live (${100 - pct}% continuous shadow control)`);
    } else if (el.dataset.action === "skill-pin") {
      const val = el.value ? [el.value] : [];
      await apiJson(`/api/skills/${el.dataset.sid}/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ always_escalate_labels: val }),
      });
      showToast(val.length ? `Pinned '${val[0]}' to ALWAYS escalate to Frontier` : "Cleared high-risk escalation pin");
    }
  } catch (err) {
    showToast(err.message);
  }
});

document.querySelectorAll(".snip-tab").forEach((b) => {
  b.addEventListener("click", () => {
    _activeSnip = b.dataset.snip;
    renderHeroSnippet();
  });
});

document.getElementById("btn-copy-snip").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(getHeroSnippet(_activeSnip));
    showToast("Copied integration snippet!");
  } catch (_) {
    showToast("Select and copy the snippet above.");
  }
});

document.getElementById("btn-tour").addEventListener("click", () => openTour(0));
document.getElementById("tour-close").addEventListener("click", closeTour);
document.getElementById("tour-prev").addEventListener("click", () => { if (_tourIdx > 0) { _tourIdx--; renderTourStep(); } });
document.getElementById("tour-next").addEventListener("click", () => {
  if (_tourIdx < TOUR_STEPS.length - 1) { _tourIdx++; renderTourStep(); }
  else { closeTour(); }
});
document.getElementById("trace-close").addEventListener("click", () => {
  document.getElementById("trace-modal").style.display = "none";
});
document.getElementById("report-close").addEventListener("click", () => {
  document.getElementById("report-modal").style.display = "none";
});
document.getElementById("docs-close").addEventListener("click", () => {
  document.getElementById("docs-modal").style.display = "none";
});
document.getElementById("btn-api-docs").addEventListener("click", async () => {
  try {
    const spec = await apiJson("/api/openapi.json");
    const rows = Object.entries(spec.paths || {}).map(([path, methods]) => {
      const [m, meta] = Object.entries(methods)[0] || ["get", {}];
      return `<tr><td class="mono" style="color:#38bdf8;font-weight:700;">${escapeHtml(m.toUpperCase())}</td><td class="mono">${escapeHtml(path)}</td><td style="color:var(--muted);">${escapeHtml(meta.summary || "")}</td></tr>`;
    }).join("");
    document.getElementById("docs-detail").innerHTML = `
      <div style="font-size:12.5px;color:var(--muted);margin-bottom:8px;">${escapeHtml(spec.info.description || "")}</div>
      <div style="font-size:12.5px;font-weight:700;margin:8px 0 4px;">CLI Commands</div>
      <pre class="mono" style="background:#080d18;padding:10px;border-radius:8px;color:#86efac;white-space:pre-wrap;margin-bottom:12px;">hotpath serve --demo --port 8000     # Start OpenAI + Anthropic proxy &amp; dashboard
hotpath audit logs.jsonl --html-out report.html   # Offline 48-hour shadow audit
hotpath compile logs.jsonl --name "Router" --out skill.hotpath.zip  # GitOps CI compile
hotpath bench                        # 5s local CPU latency, parity &amp; OOD benchmark
hotpath doctor                       # Preflight WAL, weights_only &amp; auth check
hotpath verify-bundle skill.hotpath.zip  # Cryptographic SHA-256 bundle verify
hotpath prune --days 30              # Compact SQLite WAL &amp; enforce retention</pre>
      <div style="font-size:12.5px;font-weight:700;margin-bottom:4px;">HTTP Endpoints (${Object.keys(spec.paths || {}).length})</div>
      <table><thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead><tbody>${rows}</tbody></table>
    `;
    document.getElementById("docs-modal").style.display = "flex";
  } catch (err) {
    showToast(`Could not load OpenAPI spec: ${err.message}`);
  }
});

document.getElementById("btn-demo").addEventListener("click", async () => {
  const btn = document.getElementById("btn-demo");
  btn.disabled = true;
  btn.textContent = "Compiling 3 Mini-Brains...";
  try {
    await apiJson("/api/demo/bootstrap", { method: "POST" });
    showToast("Compiled 3 isolated specialist cartridges + streamed live traffic!");
    await fetchDashboard();
  } catch (err) {
    showToast(`Demo bootstrap failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Load 3-Workload Live Demo";
  }
});

document.getElementById("btn-stream-batch").addEventListener("click", async () => {
  const btn = document.getElementById("btn-stream-batch");
  btn.disabled = true;
  btn.textContent = "Streaming 20 Calls...";
  try {
    const res = await apiJson("/api/demo/stream-batch", { method: "POST" });
    showToast(`Streamed 20 live calls: ${res.specialist_hits} mini-brain hits, ${res.escalations} safe escalations!`);
    await fetchDashboard();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Simulate 20 Live Calls";
  }
});

document.getElementById("import-bundle-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const buf = await file.arrayBuffer();
    const res = await apiJson("/api/skills/import", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: buf,
    });
    showToast(`Imported ${res.skill.name} v${res.skill.version} (SHA-256 verified, loaded safely in SHADOW)`);
    await fetchDashboard();
  } catch (err) {
    showToast(`Import failed: ${err.message}`);
  } finally {
    e.target.value = "";
  }
});

document.getElementById("btn-drift").addEventListener("click", async () => {
  try {
    const data = await apiJson("/api/demo/drift", { method: "POST" });
    showToast(data.hotpath.reason || "Simulated prompt drift");
    await fetchDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("btn-reset").addEventListener("click", async () => {
  try {
    await apiJson("/api/demo/reset", { method: "POST" });
    showToast("Reset traces, drift alerts, and cartridges.");
    await fetchDashboard();
  } catch (err) {
    showToast(err.message);
  }
});

document.getElementById("btn-test-route").addEventListener("click", runPlayground);
document.getElementById("pg-json-mode").addEventListener("change", () => {
  if (document.getElementById("pg-input").value.trim()) runPlayground();
});
document.querySelectorAll(".preset-btn").forEach((b) => {
  b.addEventListener("click", () => {
    document.getElementById("pg-input").value = b.dataset.msg;
    runPlayground();
  });
});

document.getElementById("btn-load-sample-banking").addEventListener("click", () => loadAuditSample("banking77_real"));
document.getElementById("btn-load-sample-freight").addEventListener("click", () => loadAuditSample("freight_router"));
document.getElementById("btn-load-sample-voice").addEventListener("click", () => loadAuditSample("voice_receptionist"));
document.getElementById("btn-redact-pii").addEventListener("click", redactAuditPIILocally);
document.getElementById("audit-content").addEventListener("input", scanAuditPII);
document.getElementById("btn-run-audit").addEventListener("click", runBrowserAudit);
document.getElementById("btn-download-audit").addEventListener("click", () => {
  if (!_lastAuditHtml) return;
  const blob = new Blob([_lastAuditHtml], { type: "text/html" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = _lastAuditName;
  a.click();
  URL.revokeObjectURL(url);
});
document.getElementById("audit-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const txt = await file.text();
  document.getElementById("audit-content").value = txt;
  document.getElementById("audit-name").value = file.name.replace(/\.[^.]+$/, "");
  document.getElementById("audit-format").value = file.name.toLowerCase().endsWith(".csv") ? "csv" : "jsonl";
  scanAuditPII();
  showToast(`Loaded ${file.name} — click Run Instant Shadow Audit!`);
});

async function downloadTracesExport(fmt) {
  try {
    const headers = {};
    try {
      const tok = sessionStorage.getItem("hotpath_admin_token");
      if (tok) headers.Authorization = `Bearer ${tok}`;
    } catch (_) {}
    const res = await fetch(`/api/traces/export?format=${fmt}&limit=1000`, { headers });
    if (!res.ok) throw new Error(`Export failed (${res.status})`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `hotpath_traces.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported audit trail as hotpath_traces.${fmt}`);
  } catch (err) {
    showToast(err.message);
  }
}

document.querySelectorAll(".trace-filter").forEach((b) => {
  b.addEventListener("click", () => {
    _traceFilter = b.dataset.filter;
    document.querySelectorAll(".trace-filter").forEach((x) => x.classList.toggle("active", x === b));
    renderTraces(_lastTraces);
  });
});
document.getElementById("btn-export-jsonl").addEventListener("click", () => downloadTracesExport("jsonl"));
document.getElementById("btn-export-csv").addEventListener("click", () => downloadTracesExport("csv"));

["roi-calls", "roi-pct", "roi-model"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updateROI);
});

renderHeroSnippet();
updateROI();
fetchDashboard().then(() => {
  try {
    if (!localStorage.getItem("hotpath_tour_seen_v4")) {
      openTour(0);
    }
  } catch (_) {}
});
