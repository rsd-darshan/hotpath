function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = "none"; }, 3400);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function fetchDashboard() {
  const res = await fetch("/api/dashboard");
  const data = await res.json();
  renderDrift(data.drift_events || [], data.skills || []);
  renderSummary(data.summary);
  renderSkills(data.skills);
  renderTraces(data.recent_traces);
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

function renderSkills(skills) {
  const grid = document.getElementById("skills-grid");
  if (!skills || skills.length === 0) {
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
  if (!traces || traces.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty">No traces recorded yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = traces.slice(0, 18).map((t) => {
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
      <tr>
        <td>${badge}</td>
        <td class="trunc" title="${escapeHtml(t.user_input)}">${escapeHtml(t.user_input)}</td>
        <td class="mono trunc">${escapeHtml(out)}</td>
        <td class="mono">${conf}</td>
        <td class="mono">${Number(t.latency_ms).toFixed(2)} ms</td>
      </tr>
    `;
  }).join("");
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

["roi-calls", "roi-pct", "roi-model"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updateROI);
});

updateROI();
fetchDashboard();
