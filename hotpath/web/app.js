let _lastTraces = [];
let _lastAuditHtml = "";
let _lastAuditName = "hotpath_shadow_audit.html";
let _tourIdx = 0;

const TOUR_STEPS = [
  {
    target: "sec-hero",
    title: "1. What Hotpath Does (In Plain English)",
    body: "Think of GPT-4o or Claude like a $500/hr master chef. Companies waste 75-85% of their AI bill asking that master chef to repeat boring sorting and routing chores 50,000 times a day. Hotpath plugs in with 1 line (base_url) and automatically compiles repetitive steps into tiny 1ms specialist mini-brains.",
    tip: "Zero SDK rewrite: works with OpenAI (/v1/chat/completions + SSE) AND Anthropic (/v1/messages).",
    actionLabel: "Load 3 Live Workloads",
    actionFn: () => document.getElementById("btn-demo").click(),
  },
  {
    target: "sec-kpis",
    title: "2. Live Cost Savings & Speedup",
    body: "Once Hotpath verifies a specialist cartridge in shadow mode (>=96% parity), live routine traffic shifts automatically from ~800ms Frontier calls down to <2ms CPU mini-brains — cutting spend 70-85% while logging every decision.",
    tip: "Look at Live Post-Compile Savings & Safe Escalations right above.",
  },
  {
    target: "sec-playground",
    title: "3. Try the Smart Bouncer (Routine vs. Weird Edge Cases)",
    body: "Routine requests hit an isolated mini-brain in ~2ms (even returning validated JSON!). Whenever a weird or out-of-distribution input shows up, Hotpath's Smart Bouncer refuses to guess and hands it straight back to GPT/Claude.",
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
    title: "4. Automatic Prompt Drift Protection",
    body: "What happens if an engineer edits a system prompt or JSON schema on Friday? Hotpath hashes every prompt/schema, instantly marks the old cartridge STALE, routes traffic safely back to GPT/Claude, and lets you recompile in 1 click.",
    tip: "Click 'Simulate Prompt Drift' in the top bar anytime to watch the guard fire live.",
    actionLabel: "Trigger Drift Guard Live",
    actionFn: () => {
      closeTour();
      document.getElementById("btn-drift").click();
    },
  },
  {
    target: "sec-audit",
    title: "5. Run a 48-Hour Shadow Audit in 3 Seconds",
    body: "Want proof on YOUR own data? Drop an anonymized JSONL or CSV file of (input, output) examples right into the Shadow Audit Studio — or load a sample Freight/Voice dataset — and download a standalone executive HTML report.",
    tip: "Zero production risk: runs strictly offline without touching live users.",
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
    tip: "You can reopen this guide anytime by clicking 'Interactive Tour' in the top bar.",
  },
];

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = "none"; }, 3600);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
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
  try { localStorage.setItem("hotpath_tour_seen_v3", "1"); } catch (_) {}
}

async function fetchDashboard() {
  const res = await fetch("/api/dashboard");
  const data = await res.json();
  _lastTraces = data.recent_traces || [];
  renderDrift(data.drift_events || [], data.skills || []);
  renderSummary(data.summary);
  renderCharts(data.summary, data.skills || []);
  renderSkills(data.skills || []);
  renderTraces(_lastTraces);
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
    ${wfId ? `<button class="btn-sm btn-primary" onclick="recompileWorkflow('${wfId}', '${escapeHtml(sk.name)}')">Recompile Cartridge</button>` : ""}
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
    const toggleLabel = sk.status === "live" ? "Pause Skill" : "Flip Live";
    return `
      <div class="skill-card">
        <div class="skill-top">
          <div>
            <h4>${escapeHtml(sk.name)}</h4>
            <div class="mono" style="color:var(--muted)">${escapeHtml(sk.skill_id)} · ${sk.artifact_size_kb} KB</div>
          </div>
          <span class="badge ${badgeCls}">${escapeHtml(sk.status)}</span>
        </div>
        <div class="stat-rows">
          <div><span>Shadow Parity</span>${(sk.shadow_agreement * 100).toFixed(1)}% (${sk.shadow_samples})</div>
          <div><span>Speed</span>${sk.avg_specialist_ms.toFixed(2)}ms (${speedup}x)</div>
          <div><span>Diversity Filter</span>${sk.train_samples_kept}/${sk.train_samples_raw} kept</div>
          <div><span>Prompt Hash</span>${escapeHtml((sk.prompt_hash || "—").slice(0, 8))}</div>
        </div>
        <div class="skill-actions">
          ${sk.status === "stale"
            ? `<button class="btn-sm btn-primary" onclick="recompileWorkflow('${sk.workflow_id}', '${escapeHtml(sk.name)}')">Recompile</button>`
            : `<button class="btn-sm ${sk.status !== "live" ? "btn-primary" : ""}" onclick="setSkillStatus('${sk.skill_id}', '${toggleTarget}')">${toggleLabel}</button>`}
          <button class="btn-sm" onclick="runShadow('${sk.skill_id}')">Shadow Test</button>
        </div>
      </div>
    `;
  }).join("");
}

function renderTraces(traces) {
  const tbody = document.getElementById("traces-body");
  if (!traces.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty">No traces recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = traces.slice(0, 18).map((t, idx) => {
    let badge = `<span class="badge badge-frontier">frontier</span>`;
    if (t.served_by.startsWith("skill:")) {
      badge = `<span class="badge badge-live">${escapeHtml(t.served_by)}</span>`;
    } else if (t.served_by === "drift_fallback") {
      badge = `<span class="badge badge-stale">drift fallback</span>`;
    } else if (t.served_by === "escalated_to_frontier") {
      badge = `<span class="badge badge-escalated">safe escalation</span>`;
    }
    const out = t.frontier_output || (t.served_by.startsWith("skill:") ? "(specialist served)" : "—");
    const conf = t.confidence != null ? `${(t.confidence * 100).toFixed(1)}%` : "—";
    return `
      <tr onclick="inspectTrace(${idx})">
        <td>${badge}</td>
        <td class="trunc" title="${escapeHtml(t.user_input)}">${escapeHtml(t.user_input)}</td>
        <td class="mono trunc">${escapeHtml(out)}</td>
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
    <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">Output</div>
    <pre class="mono" style="white-space:pre-wrap;background:#080d18;padding:8px;border-radius:8px;color:#86efac;">${escapeHtml(t.frontier_output || "(Served directly by isolated mini-brain)")}</pre>
  `;
  document.getElementById("trace-modal").style.display = "flex";
}

async function setSkillStatus(skillId, status) {
  await fetch(`/api/skills/${skillId}/status`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  showToast(`Skill ${skillId} set to ${status.toUpperCase()}`);
  await fetchDashboard();
}

async function recompileWorkflow(workflowId, name) {
  await fetch(`/api/compile/${workflowId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  showToast(`Recompiled ${name} with updated prompt hash (now in SHADOW)`);
  await fetchDashboard();
}

async function runShadow(skillId) {
  const res = await fetch(`/api/skills/${skillId}/shadow?auto_promote=true`, { method: "POST" });
  const rep = await res.json();
  showToast(`Shadow test: ${(rep.agreement_on_confident * 100).toFixed(1)}% agreement (${rep.specialist_p50_ms}ms)`);
  await fetchDashboard();
}

async function runPlayground() {
  const input = document.getElementById("pg-input").value.trim();
  const jsonMode = document.getElementById("pg-json-mode").checked;
  if (!input) {
    showToast("Type or select a sample message first.");
    return;
  }
  const res = await fetch("/api/playground", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_input: input, json_mode: jsonMode }),
  });
  const d = await res.json();
  const box = document.getElementById("pg-verdict");
  const isSpec = d.action === "serve_specialist";
  const badge = isSpec
    ? `<span class="badge badge-live">SERVED BY MINI-BRAIN (${d.latency_ms}ms · -98% cost)</span>`
    : `<span class="badge badge-escalated">ESCALATED SAFELY TO FRONTIER</span>`;

  const displayOut = isSpec
    ? (d.structured_json ? JSON.stringify(d.structured_json, null, 2) : d.output)
    : "Handed back to GPT/Claude — specialist refused to guess";

  box.innerHTML = `
    <div>${badge}</div>
    <div style="margin-top:8px;">
      <div style="font-size:12px;color:var(--muted)">Routed Skill</div>
      <div style="font-size:16px;font-weight:700">${escapeHtml(d.skill_name || "None")}</div>
    </div>
    <div>
      <div style="font-size:12px;color:var(--muted)">${isSpec ? (jsonMode ? "Validated JSON Output" : "Specialist Output") : "Fallback Behavior"}</div>
      <pre class="mono" style="color:${isSpec ? "#4ade80" : "#d8b4fe"};font-size:12.5px;margin-top:4px;white-space:pre-wrap;background:#050911;padding:8px;border-radius:6px;">${escapeHtml(displayOut)}</pre>
    </div>
    <div class="stat-rows">
      <div><span>Confidence</span>${(d.specialist_confidence * 100).toFixed(1)}%</div>
      <div><span>OOD Cosine</span>${d.ood_cosine.toFixed(3)}</div>
      <div><span>Entropy</span>${d.normalized_entropy.toFixed(3)}</div>
      <div><span>Router Conf</span>${(d.router_confidence * 100).toFixed(1)}%</div>
    </div>
    <div style="font-size:12px;color:var(--muted)">${escapeHtml(d.reason)}</div>
  `;
}

async function loadAuditSample(key) {
  const res = await fetch(`/api/audit/sample/${key}`);
  const data = await res.json();
  document.getElementById("audit-name").value = data.name;
  document.getElementById("audit-format").value = "jsonl";
  document.getElementById("audit-content").value = data.content;
  showToast(`Loaded ${data.rows} sample ${data.name} traces — click Run Instant Shadow Audit!`);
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
    const res = await fetch("/api/audit/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("audit-name").value.trim() || "Custom Workflow",
        format: document.getElementById("audit-format").value,
        monthly_calls: Number(document.getElementById("audit-calls").value) || 500000,
        content,
      }),
    });
    const d = await res.json();
    if (!res.ok) {
      showToast(d.detail || "Audit failed");
      return;
    }
    _lastAuditHtml = d.html_report || "";
    _lastAuditName = `${d.workflow_name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_audit.html`;
    document.getElementById("btn-download-audit").style.display = "inline-block";

    const pass = d.shadow.eligible_for_promotion;
    document.getElementById("audit-result").innerHTML = `
      <div><span class="badge ${pass ? "badge-live" : "badge-shadow"}">${pass ? "PASSED PROMOTION GATE" : "HELD IN SHADOW"}</span></div>
      <div style="margin-top:6px;font-size:16px;font-weight:700;">${escapeHtml(d.workflow_name)}</div>
      <div class="stat-rows">
        <div><span>Confident Parity</span>${(d.shadow.agreement_on_confident * 100).toFixed(1)}%</div>
        <div><span>Auto-Offload</span>${d.offload_rate_pct}%</div>
        <div><span>CPU p50 Speed</span>${d.shadow.specialist_p50_ms}ms (${d.shadow.speedup_x}x)</div>
        <div><span>Projected Savings</span>$${Math.round(d.monthly_savings_usd).toLocaleString()}/mo (-${d.savings_pct}%)</div>
      </div>
      <div style="font-size:12px;color:var(--muted);">
        Parsed ${d.rows_parsed} rows · Diversity kept ${d.diversity.kept_count}/${d.diversity.raw_count} (unique_ratio=${d.diversity.unique_ratio}) · Cartridge ${d.cartridge_size_kb} KB · Annual savings: <strong style="color:#4ade80;">$${Math.round(d.annual_savings_usd).toLocaleString()}/yr</strong>
      </div>
    `;
    showToast("Shadow Audit complete! You can download the standalone HTML report now.");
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

// Event listeners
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

document.getElementById("btn-demo").addEventListener("click", async () => {
  const btn = document.getElementById("btn-demo");
  btn.disabled = true;
  btn.textContent = "Compiling 3 Mini-Brains...";
  try {
    await fetch("/api/demo/bootstrap", { method: "POST" });
    showToast("Compiled 3 isolated specialist cartridges + streamed live traffic!");
    await fetchDashboard();
  } finally {
    btn.disabled = false;
    btn.textContent = "Load 3-Workload Live Demo";
  }
});

document.getElementById("btn-drift").addEventListener("click", async () => {
  const res = await fetch("/api/demo/drift", { method: "POST" });
  const data = await res.json();
  showToast(data.hotpath.reason || "Simulated prompt drift");
  await fetchDashboard();
});

document.getElementById("btn-reset").addEventListener("click", async () => {
  await fetch("/api/demo/reset", { method: "POST" });
  showToast("Reset traces, drift alerts, and cartridges.");
  await fetchDashboard();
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

document.getElementById("btn-load-sample-freight").addEventListener("click", () => loadAuditSample("freight_router"));
document.getElementById("btn-load-sample-voice").addEventListener("click", () => loadAuditSample("voice_receptionist"));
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
  showToast(`Loaded ${file.name} — click Run Instant Shadow Audit!`);
});

["roi-calls", "roi-pct", "roi-model"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updateROI);
});

updateROI();
fetchDashboard().then(() => {
  try {
    if (!localStorage.getItem("hotpath_tour_seen_v3")) {
      openTour(0);
    }
  } catch (_) {}
});
