"""Comprehensive unit and integration test suite for Hotpath v0.2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotpath.audit_html import write_shadow_audit_html
from hotpath.compiler import CompiledSkill, SkillCompiler, build_peft_lora_config
from hotpath.config import HotpathConfig
from hotpath.diversity import DiversityFilter
from hotpath.drift import DriftDetector, hash_prompt, hash_schema
from hotpath.extractor import StructuredOutputAssembler, extract_entities
from hotpath.fisher import ClampedDecoupledFisher
from hotpath.lora_backend import HFLoRASpecialist
from hotpath.proxy import create_app
from hotpath.router import ContinualBouncer
from hotpath.shadow import ShadowEvaluator
from hotpath.store import compute_workflow_signature
from hotpath.workloads import OOD_EDGE_CASES, WORKLOADS, generate_dataset


def test_diversity_filter_strips_skewed_duplicates():
    xs, ys = generate_dataset("support_triage", n_per_class=15, seed=11, inject_duplicate_ratio=0.60)
    filt = DiversityFilter(near_dup_jaccard=0.88, min_unique_ratio=0.20)
    kx, ky, rep = filt.filter_pairs(xs, ys)
    assert rep.exact_dups_removed + rep.near_dups_removed > 50
    assert len(kx) == len(ky) == rep.kept_count
    assert rep.kept_count < rep.raw_count
    counts = list(rep.class_counts_kept.values())
    assert max(counts) <= min(counts) * 4 + 12


def test_clamped_decoupled_fisher_constrains_updates():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    x = torch.randn(32, 16)
    y = torch.randint(0, 3, (32,))

    fisher = ClampedDecoupledFisher(fisher_lambda=80.0, max_pull=0.9)
    assert fisher.consolidate(net, [(x, y)], param_prefix_filter=()) == 1

    snap_w = net[0].weight.detach().clone()
    with torch.no_grad():
        net[0].weight.add_(0.5)
    dist_before = (net[0].weight - snap_w).abs().mean().item()
    shift = fisher.post_step(net, lr=0.05)
    dist_after = (net[0].weight - snap_w).abs().mean().item()
    assert shift > 0.0
    assert dist_after < dist_before


def test_drift_detector_flags_prompt_and_schema_changes():
    det = DriftDetector()
    p1 = hash_prompt("Classify email into 6 queues.")
    s1 = hash_schema({"type": "json_object"})
    assert det.check("sk1", "freight", p1, s1, "Classify email into 6 queues.", {"type": "json_object"}) is None
    ev = det.check("sk1", "freight", p1, s1, "Classify email into 7 queues including CUSTOMS.", {"type": "json_object"})
    assert ev is not None
    assert "system_prompt_changed" in ev.reason


def test_structured_json_extractor_and_missing_required_fallback():
    text = "Driver waited 4.5 hours at Chicago dock on load #78312, requesting $225 detention pay."
    ent = extract_entities(text)
    assert ent["load_id"] == "78312"
    assert ent["hours"] == 4.5
    assert ent["amount_usd"] == 225.0
    assert ent["city"] == "Chicago"

    asm = StructuredOutputAssembler()
    ok = asm.assemble("DETENTION_CLAIM", 0.98, text, required_fields=["load_id", "hours"])
    assert ok.valid is True
    assert json.loads(ok.json_text)["queue"] == "DETENTION_CLAIM"

    # Missing required field `email` must trigger valid=False -> safe Frontier escalation
    fail = asm.assemble("DETENTION_CLAIM", 0.98, text, required_fields=["load_id", "email"])
    assert fail.valid is False
    assert "email" in fail.missing_required


def test_hf_peft_lora_backend_offline_train_save_reload(tmp_path: Path):
    spec = HFLoRASpecialist(base_model_name=None, rank=4, alpha=8)
    xs, ys = generate_dataset("freight_router", n_per_class=8, seed=7)
    adapter_dir = tmp_path / "lora_freight"
    metrics = spec.train_and_save(xs, ys, adapter_dir=adapter_dir, epochs=3, batch_size=8)
    assert metrics.adapter_size_kb > 0
    assert metrics.trainable_pct < 25.0
    assert (adapter_dir / "adapter_config.json").exists()

    reloaded = HFLoRASpecialist.reload_offline_adapter(adapter_dir)
    label, conf = reloaded.predict("Attached signed POD and Bill of Lading for load #99100.")
    assert label in metrics.labels
    assert 0.0 <= conf <= 1.0


def test_compiler_isolation_save_load_ood_and_html_audit(tmp_path: Path):
    cfg = HotpathConfig(data_dir=tmp_path)
    compiler = SkillCompiler(cfg)
    spec = WORKLOADS["freight_router"]
    wf_id = compute_workflow_signature(spec.system_prompt, "freight_router")

    tr_x, tr_y = generate_dataset("freight_router", n_per_class=24, seed=42, inject_duplicate_ratio=0.4, split="train")
    ev_x, ev_y = generate_dataset("freight_router", n_per_class=10, seed=99, split="eval")

    skill, rec, div = compiler.compile_from_pairs(wf_id, spec.name, tr_x, tr_y)
    assert Path(rec.artifact_path).exists()
    assert rec.val_accuracy >= 0.85

    reloaded = CompiledSkill.load(rec.artifact_path)
    evaluator = ShadowEvaluator(cfg)
    report = evaluator.evaluate_batch(reloaded, ev_x, ev_y, frontier_avg_ms=spec.frontier_avg_ms)
    assert report.agreement_on_confident >= 0.90
    assert report.specialist_p50_ms < 25.0

    # Verify HTML shadow audit export
    html_out = write_shadow_audit_html(
        tmp_path / "audit.html",
        workflow_name=spec.name,
        rec=rec,
        div=div,
        shadow=report,
        monthly_calls=500_000,
        frontier_monthly_usd=1170.0,
        hotpath_monthly_usd=250.0,
        frontier_ms=920.0,
    )
    html_text = html_out.read_text()
    assert "Hotpath" in html_text and spec.name in html_text
    assert "Holdout Confusion Matrix" in html_text
    assert "Confidence Threshold Tradeoff" in html_text

    # Verify OOD escalation
    bouncer = ContinualBouncer(cfg)
    bouncer.register_skill(reloaded, spec.system_prompt, tr_x[:40])
    ood_hits = sum(
        1 for p in OOD_EDGE_CASES[:6]
        if bouncer.route(spec.system_prompt, p).action != "serve_specialist"
    )
    assert ood_hits >= 5


def test_peft_lora_config_helper():
    res = build_peft_lora_config(rank=8)
    assert res["available"] is True
    assert res["config"].r == 8


def test_proxy_openai_anthropic_streaming_json_and_drift(tmp_path: Path):
    cfg = HotpathConfig(data_dir=tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.json()["status"] == "ok"
    assert r_health.headers["x-content-type-options"] == "nosniff"
    assert r_health.headers["x-frame-options"] == "DENY"
    r_oa = client.get("/api/openapi.json")
    assert r_oa.status_code == 200
    assert r_oa.json()["openapi"] == "3.1.0"
    assert "/v1/chat/completions" in r_oa.json()["paths"]

    boot_data = client.post("/api/demo/bootstrap").json()
    assert len(boot_data["skills"]) == 3
    assert boot_data["summary"]["specialist_hits"] > 0

    frt_spec = WORKLOADS["freight_router"]
    # 1. Standard OpenAI /v1/chat/completions
    r_live = client.post(
        "/v1/chat/completions",
        json={
            "model": "claude-sonnet",
            "messages": [
                {"role": "system", "content": frt_spec.system_prompt},
                {"role": "user", "content": "Attached signed POD and Bill of Lading for load #55123 delivered clean."},
            ],
            "hotpath_workflow": "freight_router",
        },
    )
    assert r_live.status_code == 200
    body = r_live.json()
    assert body["choices"][0]["message"]["content"] == "BOL_POD_UPLOAD"
    assert body["hotpath"]["served_by"].startswith("skill:")

    # 2. Structured JSON extraction mode via response_format
    r_json = client.post(
        "/v1/chat/completions",
        json={
            "model": "claude-sonnet",
            "messages": [
                {"role": "system", "content": frt_spec.system_prompt},
                {"role": "user", "content": "Driver waited 4.5 hours at Chicago dock on load #78312, requesting $225 detention pay."},
            ],
            "response_format": {"type": "json_object"},
            "hotpath_workflow": "freight_router",
            "hotpath_required_fields": ["load_id", "hours"],
        },
    )
    assert r_json.status_code == 200
    parsed = json.loads(r_json.json()["choices"][0]["message"]["content"])
    assert parsed["queue"] == "DETENTION_CLAIM"
    assert parsed["load_id"] == "78312"

    # 3. OpenAI SSE streaming (`stream=True`)
    r_stream = client.post(
        "/v1/chat/completions",
        json={
            "model": "claude-sonnet",
            "messages": [
                {"role": "system", "content": frt_spec.system_prompt},
                {"role": "user", "content": "Attached signed POD and Bill of Lading for load #55123 delivered clean."},
            ],
            "stream": True,
            "hotpath_workflow": "freight_router",
        },
    )
    assert r_stream.status_code == 200
    assert "text/event-stream" in r_stream.headers["content-type"]
    assert "BOL_POD_UPLOAD" in r_stream.text and "[DONE]" in r_stream.text

    # 4. Anthropic `/v1/messages` compatibility
    r_anth = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet",
            "system": frt_spec.system_prompt,
            "messages": [
                {"role": "user", "content": "Attached signed POD and Bill of Lading for load #55123 delivered clean."},
            ],
            "hotpath_workflow": "freight_router",
        },
    )
    assert r_anth.status_code == 200
    anth = r_anth.json()
    assert anth["type"] == "message"
    assert anth["content"][0]["text"] == "BOL_POD_UPLOAD"
    assert anth["hotpath"]["served_by"].startswith("skill:")

    # 5. Playground without system prompt (Freight + JSON + OOD)
    r_pg_frt = client.post(
        "/api/playground",
        json={
            "user_input": "Driver waited 4.5 hours past appointment at Chicago dock on load #78312, requesting detention pay.",
            "json_mode": True,
        },
    )
    pg_frt = r_pg_frt.json()
    assert pg_frt["action"] == "serve_specialist"
    assert pg_frt["structured_json"]["queue"] == "DETENTION_CLAIM"
    assert len(pg_frt["top_predictions"]) == 3
    assert pg_frt["top_predictions"][0]["label"] == "DETENTION_CLAIM"

    r_pg_ood = client.post("/api/playground", json={"user_input": OOD_EDGE_CASES[0]})
    assert r_pg_ood.json()["action"] == "escalate_to_frontier"

    # 6. Prompt Drift Auto-Invalidation!
    r_drift = client.post("/api/demo/drift")
    assert r_drift.status_code == 200
    assert r_drift.json()["hotpath"]["served_by"] == "drift_fallback"
    assert r_drift.json()["hotpath"]["drift_detected"] is True
    dash = client.get("/api/dashboard").json()
    assert dash["summary"]["open_drift_alerts"] >= 1
    assert any(s["status"] == "stale" for s in dash["skills"])

    # 7. Browser Shadow Audit Studio endpoints (Sample + JSONL + CSV)
    r_samp = client.get("/api/audit/sample/freight_router")
    assert r_samp.status_code == 200
    samp = r_samp.json()
    assert samp["rows"] >= 100

    r_aud = client.post(
        "/api/audit/run",
        json={"name": "Freight Browser Audit", "format": "jsonl", "content": samp["content"], "monthly_calls": 500000},
    )
    assert r_aud.status_code == 200
    aud = r_aud.json()
    assert aud["shadow"]["agreement_on_confident"] >= 0.90
    assert aud["monthly_savings_usd"] > 0
    assert "<!DOCTYPE html>" in aud["html_report"]
    assert len(aud["shadow"]["threshold_curve"]) >= 10
    assert len(aud["shadow"]["confusion_matrix"]) >= 2

    # 8. X-Hotpath-* headers + Real specialist_output stored in traces (never blank placeholder)
    assert r_live.headers["x-hotpath-served-by"].startswith("skill:")
    traces = client.get("/api/dashboard").json()["recent_traces"]
    spec_traces = [t for t in traces if t["served_by"].startswith("skill:")]
    assert spec_traces and all(t["specialist_output"] for t in spec_traces)

    # 9. Prometheus /metrics endpoint
    r_met = client.get("/metrics")
    assert r_met.status_code == 200
    assert "hotpath_requests_total" in r_met.text
    assert "hotpath_specialist_hits_total" in r_met.text

    # 10. Multimodal / tools pass-through to Frontier
    r_tools = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Attached POD"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}],
            "tools": [{"type": "function", "function": {"name": "lookup_load"}}],
            "hotpath_workflow": "freight_router",
        },
    )
    assert r_tools.status_code == 200
    assert r_tools.json()["hotpath"]["served_by"] == "escalated_to_frontier"


def test_v04_security_guardrails_masking_and_rollback(tmp_path: Path):
    # 1. Admin Bearer auth blocks unauthenticated control-plane, playground, and audit access
    cfg_auth = HotpathConfig(data_dir=tmp_path / "auth_db", admin_token="secret-cto-token")
    app_auth = create_app(cfg_auth)
    c_auth = TestClient(app_auth)
    assert c_auth.get("/api/dashboard").status_code == 401
    assert c_auth.get("/api/traces/export?format=jsonl").status_code == 401
    assert c_auth.post("/api/playground", json={"user_input": "hello"}).status_code == 401
    assert c_auth.post("/api/audit/run", json={"content": ""}).status_code == 401
    assert c_auth.get("/api/dashboard", headers={"Authorization": "Bearer secret-cto-token"}).status_code == 200

    # 2. Safe weights_only=True sidecar, high-risk label pin, masking safety, and 1-click rollback
    cfg = HotpathConfig(data_dir=tmp_path / "main_db")
    app = create_app(cfg)
    client = TestClient(app)
    boot = client.post("/api/demo/bootstrap").json()
    skills = client.get("/api/dashboard").json()["skills"]
    assert len(skills) == 3

    # Verify .meta.json sidecar exists alongside .pt for safe weights_only=True loading
    for sk in skills:
        pt_path = Path(sk["artifact_path"])
        assert pt_path.exists()
        assert pt_path.with_suffix(".meta.json").exists()

    voice_sk = next(s for s in skills if "Voice" in s["name"])
    frt_sk = next(s for s in skills if "Freight" in s["name"])

    # Pin EMERGENCY_TOOTHACHE to always escalate -> must escalate even with high confidence
    r_pin = client.post(
        f"/api/skills/{voice_sk['skill_id']}/config",
        json={"always_escalate_labels": ["EMERGENCY_TOOTHACHE"]},
    )
    assert r_pin.status_code == 200
    r_pg = client.post(
        "/api/playground",
        json={"user_input": "I broke my front tooth eating lunch and I am in severe pain, need an emergency dentist today."},
    )
    assert r_pg.json()["action"] == "escalate_to_frontier"
    assert "always-escalate" in r_pg.json()["reason"].lower()

    # Router masking safety: pause Freight & Voice -> freight input must NOT hijack Support at router_conf=1.0
    client.post(f"/api/skills/{frt_sk['skill_id']}/status", json={"status": "paused"})
    client.post(f"/api/skills/{voice_sk['skill_id']}/status", json={"status": "paused"})
    r_mask = client.post(
        "/api/playground",
        json={"user_input": "Driver waited 4.5 hours past appointment at Chicago dock on load #78312, requesting detention pay."},
    )
    assert r_mask.json()["action"] == "escalate_to_frontier"
    assert r_mask.json()["router_confidence"] < 0.70

    # Cartridge versioning & 1-click rollback: recompile v2 then rollback to v1
    r_v2 = client.post(f"/api/compile/{frt_sk['workflow_id']}", json={"name": frt_sk["name"]})
    assert r_v2.status_code == 200
    assert r_v2.json()["skill"]["version"] == 2

    r_vers = client.get(f"/api/skills/{frt_sk['skill_id']}/versions")
    assert len(r_vers.json()["versions"]) >= 2

    r_rb = client.post(f"/api/skills/{frt_sk['skill_id']}/rollback")
    assert r_rb.status_code == 200
    assert r_rb.json()["rolled_back_to_version"] == 1
    assert r_rb.json()["skill"]["status"] == "live"

    # Recompiling after rollback MUST increment to v3 (never overwrite v2!) and preserve high-risk pins
    client.post(f"/api/skills/{frt_sk['skill_id']}/config", json={"always_escalate_labels": ["INVOICE_AP_AUDIT"]})
    r_v3 = client.post(f"/api/compile/{frt_sk['workflow_id']}", json={"name": frt_sk["name"]})
    assert r_v3.status_code == 200
    assert r_v3.json()["skill"]["version"] == 3
    refreshed_frt = next(s for s in client.get("/api/dashboard").json()["skills"] if s["skill_id"] == frt_sk["skill_id"])
    assert "INVOICE_AP_AUDIT" in refreshed_frt["always_escalate_labels"]

    # Label-sorted + duplicate-heavy Browser Audit upload must deduplicate & stratify cleanly
    xs_s, ys_s = generate_dataset("support_triage", n_per_class=14, seed=21, inject_duplicate_ratio=0.50)
    sorted_pairs = sorted(zip(xs_s, ys_s), key=lambda p: p[1])
    sorted_jsonl = "\n".join(json.dumps({"input": x, "output": y}) for x, y in sorted_pairs)
    r_sorted_aud = client.post(
        "/api/audit/run",
        json={"name": "Sorted Support Upload", "format": "jsonl", "content": sorted_jsonl},
    )
    assert r_sorted_aud.status_code == 200
    assert r_sorted_aud.json()["labels_count"] >= 4
    assert r_sorted_aud.json()["shadow"]["samples_evaluated"] >= 6

    # Zero-leakage holdout shadow test + confusion matrix report
    r_sh = client.post(f"/api/skills/{frt_sk['skill_id']}/shadow")
    assert r_sh.status_code == 200
    assert r_sh.json()["samples_evaluated"] >= 6
    assert len(r_sh.json()["confusion_matrix"]) >= 2

    # Portable Cartridge Export & SHA-256 Verified Import into a fresh isolated Hotpath instance
    r_exp = client.get(f"/api/skills/{frt_sk['skill_id']}/export")
    assert r_exp.status_code == 200
    bundle_bytes = r_exp.content
    assert len(bundle_bytes) > 5000

    # Verify CLI `verify-bundle` cryptographically accepts exported bundle
    bundle_file = tmp_path / "exported.hotpath.zip"
    bundle_file.write_bytes(bundle_bytes)
    from hotpath.cli import cmd_verify_bundle
    import argparse
    cmd_verify_bundle(argparse.Namespace(bundle=str(bundle_file)))

    # Import into brand-new clean instance -> lands in safe SHADOW mode
    app_prod = create_app(HotpathConfig(data_dir=tmp_path / "prod_vpc"))
    c_prod = TestClient(app_prod)
    r_imp = c_prod.post("/api/skills/import", content=bundle_bytes, headers={"Content-Type": "application/zip"})
    assert r_imp.status_code == 200
    imp_data = r_imp.json()
    assert imp_data["sha256_verified"] is True
    assert imp_data["skill"]["status"] == "shadow"

    # Tampered zip & path-traversal skill_id must fail cleanly with 400
    assert c_prod.post("/api/skills/import", content=b"not-a-valid-zip").status_code == 400
    import hashlib, io, zipfile
    bad_buf = io.BytesIO()
    bad_pt = b"dummy"
    bad_meta = json.dumps({"skill_id": "../../evil", "workflow_id": "wf_x", "name": "Evil"}).encode("utf-8")
    bad_man = json.dumps({
        "bundle_format": "hotpath-cartridge-v1",
        "sha256_weights": hashlib.sha256(bad_pt).hexdigest(),
        "sha256_meta": hashlib.sha256(bad_meta).hexdigest(),
    }).encode("utf-8")
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("weights.pt", bad_pt)
        zf.writestr("weights.meta.json", bad_meta)
        zf.writestr("manifest.json", bad_man)
    assert c_prod.post("/api/skills/import", content=bad_buf.getvalue()).status_code == 400

    # Live Traffic Simulator batch endpoint
    before_reqs = client.get("/api/dashboard").json()["summary"]["total_requests"]
    r_batch = client.post("/api/demo/stream-batch")
    assert r_batch.status_code == 200
    assert r_batch.json()["calls_sent"] == 20
    after_reqs = client.get("/api/dashboard").json()["summary"]["total_requests"]
    assert after_reqs == before_reqs + 20

    # Gradual Canary Rollout (canary_pct=0 -> holds back to Frontier + runs continuous shadow sampling)
    sup_sk = next(s for s in skills if "Support" in s["name"])
    r_can = client.post(f"/api/skills/{sup_sk['skill_id']}/config", json={"canary_pct": 0})
    assert r_can.status_code == 200 and r_can.json()["canary_pct"] == 0
    sup_spec = WORKLOADS["support_triage"]
    r_hold = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": sup_spec.system_prompt},
                {"role": "user", "content": "Where is my package for order #99182?"},
            ],
            "hotpath_workflow": "support_triage",
            "hotpath_mock_frontier_output": "WISMO_TRACKING",
        },
    )
    assert r_hold.status_code == 200
    assert "canary holdback" in r_hold.json()["hotpath"]["reason"].lower()
    latest_trace = client.get("/api/dashboard").json()["recent_traces"][0]
    assert latest_trace["shadow_skill_id"] == sup_sk["skill_id"]

    # Bundled Real Human Banking77 Browser Audit Sample (zero synthetic templates)
    r_bank = client.get("/api/audit/sample/banking77_real")
    assert r_bank.status_code == 200
    assert r_bank.json()["rows"] >= 300
    r_bank_aud = client.post(
        "/api/audit/run",
        json={"name": "Real Banking77 Audit", "format": "jsonl", "content": r_bank.json()["content"]},
    )
    assert r_bank_aud.status_code == 200
    assert r_bank_aud.json()["shadow"]["agreement_on_confident"] >= 0.88

    # Trace Audit Trail Export (JSONL + CSV) + Playground wire_headers
    r_exp_j = client.get("/api/traces/export?format=jsonl&limit=25")
    assert r_exp_j.status_code == 200
    assert len(r_exp_j.text.strip().splitlines()) == 25
    r_exp_c = client.get("/api/traces/export?format=csv&limit=10")
    assert r_exp_c.status_code == 200
    assert "served_by" in r_exp_c.text.splitlines()[0]
    assert "wire_headers" in r_pg.json()
    # Per-workflow breakdown in dashboard + SSRF rejection on /api/alerts/test
    dash_v12 = client.get("/api/dashboard").json()
    assert len(dash_v12["workflow_breakdown"]) == 3
    assert all("offload_pct" in row and "savings_pct" in row for row in dash_v12["workflow_breakdown"])
    r_hook_bad = client.post("/api/alerts/test", json={"webhook_url": "https://169.254.169.254/latest/meta-data/"})
    assert r_hook_bad.status_code == 400
    assert r_hook_bad.json()["delivered"] is False
    assert boot["status"] == "bootstrapped"


def test_v11_ssrf_webhook_guard_and_multilingual_ood(tmp_path: Path):
    from hotpath.alerts import build_drift_webhook_payload, validate_webhook_url
    from hotpath.drift import DriftEvent

    # SSRF protection must block HTTP, loopback, RFC1918, and AWS/GCP metadata endpoints
    for bad_url in [
        "http://hooks.slack.com/services/a/b/c",
        "https://127.0.0.1/hook",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/internal",
        "https://192.168.1.10/admin",
        "ftp://example.com/hook",
    ]:
        ok, _ = validate_webhook_url(bad_url)
        assert ok is False, f"Expected SSRF guard to block {bad_url}"

    ev = DriftEvent(None, 1.0, "sk1", "freight", "system_prompt_changed", "aaa", "bbb", "none", "none")
    payload = build_drift_webhook_payload(ev, "Freight Router")
    assert payload["event"] == "hotpath.drift_detected"
    assert "Freight Router" in payload["text"]

    # Multilingual OOD inputs must escalate safely rather than confidently misclassifying
    cfg = HotpathConfig(data_dir=tmp_path)
    compiler = SkillCompiler(cfg)
    spec = WORKLOADS["freight_router"]
    tr_x, tr_y = generate_dataset("freight_router", n_per_class=20, seed=42, split="train")
    skill, _, _ = compiler.compile_from_pairs("wf_frt", spec.name, tr_x, tr_y)
    bouncer = ContinualBouncer(cfg)
    bouncer.register_skill(skill, spec.system_prompt, tr_x[:30])

    multilingual_ood = [
        "Necesito cancelar mi vuelo a Madrid y reservar otro hotel para el jueves.",
        "Pouvez-vous traduire ce contrat juridique immobilier en francais?",
        "Bitte schreiben Sie mir ein Gedicht uber den Herbst in Berlin.",
        "東京の明日の天気と新幹線の時刻表を教えてください。",
    ]
    for prompt in multilingual_ood:
        dec = bouncer.route(spec.system_prompt, prompt)
        assert dec.action != "serve_specialist", f"Multilingual OOD prompt should escalate: {prompt}"


def test_v13_universal_log_parser_and_trace_pruning(tmp_path: Path):
    from hotpath.log_parser import parse_audit_logs

    # 1. OpenAI Chat/Fine-Tuning `messages` JSONL
    xs, ys = generate_dataset("support_triage", n_per_class=8, seed=19)
    oai_lines = [
        json.dumps({"messages": [{"role": "user", "content": x}, {"role": "assistant", "content": y}]})
        for x, y in zip(xs, ys)
    ]
    in1, out1, fmt1 = parse_audit_logs("\n".join(oai_lines), fmt="jsonl")
    assert fmt1 == "openai_chat_jsonl"
    assert len(in1) == len(xs) and out1[0] == ys[0]

    # 2. LangSmith `inputs`/`outputs` JSONL
    ls_lines = [json.dumps({"inputs": {"input": x}, "outputs": {"output": y}}) for x, y in zip(xs[:10], ys[:10])]
    in2, out2, fmt2 = parse_audit_logs("\n".join(ls_lines), fmt="jsonl")
    assert fmt2 == "langsmith_jsonl"
    assert len(in2) == 10

    # 3. OpenAI/Helicone `request`/`response` JSONL
    hel_lines = [
        json.dumps({
            "request": {"messages": [{"role": "user", "content": x}]},
            "response": {"choices": [{"message": {"role": "assistant", "content": y}}]},
        })
        for x, y in zip(xs[:10], ys[:10])
    ]
    in3, out3, fmt3 = parse_audit_logs("\n".join(hel_lines), fmt="jsonl")
    assert fmt3 == "openai_proxy_jsonl"
    assert len(in3) == 10

    # 4. End-to-end Browser Audit with OpenAI `messages` JSONL + Trace Pruning endpoint
    app = create_app(HotpathConfig(data_dir=tmp_path / "prune_db"))
    client = TestClient(app)
    r_aud = client.post(
        "/api/audit/run",
        json={"name": "OpenAI Native Export", "format": "jsonl", "content": "\n".join(oai_lines)},
    )
    assert r_aud.status_code == 200
    assert r_aud.json()["detected_format"] == "openai_chat_jsonl"

    client.post("/api/demo/bootstrap")
    r_pr = client.post("/api/traces/prune", json={"older_than_days": 0.0, "keep_min": 50})
    assert r_pr.status_code == 200
    assert r_pr.json()["deleted_traces"] > 0
    assert client.get("/api/dashboard").json()["summary"]["total_requests"] == 50

    # 5. Offline GitOps pipeline: `hotpath compile` -> `hotpath verify-bundle` -> `POST /api/skills/import`
    import argparse
    from hotpath.cli import cmd_compile, cmd_verify_bundle

    logs_file = tmp_path / "ci_oai.jsonl"
    logs_file.write_text("\n".join(oai_lines), encoding="utf-8")
    out_zip = tmp_path / "ci_support.hotpath.zip"
    cmd_compile(
        argparse.Namespace(
            logs=str(logs_file),
            name="CI Support Skill",
            workflow="ci_support",
            system_prompt="Classify support messages",
            min_parity=0.80,
            force=False,
            out=str(out_zip),
        )
    )
    assert out_zip.exists()
    cmd_verify_bundle(argparse.Namespace(bundle=str(out_zip)))

    app_gitops = create_app(HotpathConfig(data_dir=tmp_path / "gitops_vpc"))
    c_go = TestClient(app_gitops)
    r_go = c_go.post("/api/skills/import", content=out_zip.read_bytes(), headers={"Content-Type": "application/zip"})
    assert r_go.status_code == 200
    assert r_go.json()["skill"]["name"] == "CI Support Skill"
    assert r_go.json()["sha256_verified"] is True


def test_v17_multi_visitor_public_demo_session_isolation(tmp_path: Path):
    cfg = HotpathConfig(data_dir=tmp_path / "public_demo", isolate_demo_sessions=True)
    app = create_app(cfg)
    # Pre-bootstrap base template once (simulating `--demo` on Render / Fly / HF Spaces)
    app.state.engine.bootstrap_live_demo()

    visitor_a = TestClient(app)
    visitor_b = TestClient(app)

    # Both visitors see 3 pristine live skills initially
    dash_a0 = visitor_a.get("/api/dashboard").json()
    dash_b0 = visitor_b.get("/api/dashboard").json()
    assert len(dash_a0["skills"]) == 3
    assert len(dash_b0["skills"]) == 3

    # Visitor A clicks Reset -> Visitor A has 0 skills, Visitor B STILL has all 3 live skills!
    assert visitor_a.post("/api/demo/reset").status_code == 200
    assert len(visitor_a.get("/api/dashboard").json()["skills"]) == 0
    assert len(visitor_b.get("/api/dashboard").json()["skills"]) == 3

    # Visitor B triggers Prompt Drift -> Visitor B sees drift alert, Visitor A remains cleanly reset!
    assert visitor_b.post("/api/demo/drift").status_code == 200
    assert visitor_b.get("/api/dashboard").json()["summary"]["open_drift_alerts"] >= 1
    assert visitor_a.get("/api/dashboard").json()["summary"]["open_drift_alerts"] == 0
