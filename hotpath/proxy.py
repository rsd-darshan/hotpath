"""Drop-in OpenAI & Anthropic-compatible ASGI proxy (Starlette) + Hotpath v0.4 Control Plane.

Features:
- Non-blocking async routes (`anyio.to_thread.run_sync` for CPU/SQLite, shared `httpx.AsyncClient`)
- Real upstream OpenAI (`/v1/chat/completions` + SSE) & Anthropic (`/v1/messages`) forwarding
- Standard `X-Hotpath-*` response headers & `X-Hotpath-Workflow` request header
- Multimodal / `tools` pass-through safety, optional Bearer Admin Auth (`HOTPATH_ADMIN_TOKEN`)
- Zero-leakage holdout Shadow Testing, Per-Skill Guardrails, 1-Click Cartridge Rollback, Prometheus `/metrics`
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import anyio
import httpx
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .alerts import build_drift_webhook_payload, send_drift_webhook_async
from .audit_html import render_shadow_audit_html
from .cli import deduplicated_stratified_split
from .compiler import CompiledSkill, SkillCompiler
from .config import HotpathConfig
from .detector import HotpathDetector
from .drift import DriftDetector, hash_prompt, hash_schema
from .extractor import StructuredOutputAssembler
from .log_parser import parse_audit_logs
from .router import ContinualBouncer
from .shadow import ShadowEvaluator
from .store import SkillRecord, TraceRecord, TraceStore, compute_workflow_signature
from .workloads import OOD_EDGE_CASES, WORKLOADS, generate_dataset


class ChatMessage(BaseModel):
    role: str
    content: Any = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "gpt-4o"
    messages: List[ChatMessage]
    temperature: float = 0.0
    max_tokens: Optional[int] = 128
    stream: bool = False
    response_format: Optional[Dict[str, Any]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    hotpath_workflow: Optional[str] = None
    hotpath_required_fields: Optional[List[str]] = None
    hotpath_mock_frontier_output: Optional[str] = None
    hotpath_mock_frontier_ms: Optional[float] = None


class AnthropicMessageRequest(BaseModel):
    model: str = "claude-sonnet"
    system: Optional[Any] = ""
    messages: List[ChatMessage]
    max_tokens: int = 128
    temperature: float = 0.0
    tools: Optional[List[Dict[str, Any]]] = None
    hotpath_workflow: Optional[str] = None
    hotpath_mock_frontier_output: Optional[str] = None
    hotpath_mock_frontier_ms: Optional[float] = None


class CompileRequest(BaseModel):
    name: Optional[str] = None
    response_format: Optional[Dict[str, Any]] = None


class StatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(shadow|live|paused|stale)$")


class GuardrailUpdateRequest(BaseModel):
    confidence_threshold: Optional[float] = Field(default=None, ge=0.50, le=0.99)
    min_ood_cosine: Optional[float] = Field(default=None, ge=0.05, le=0.90)
    always_escalate_labels: Optional[List[str]] = None
    canary_pct: Optional[int] = Field(default=None, ge=0, le=100)


class RollbackRequest(BaseModel):
    version: Optional[int] = None


class AlertTestRequest(BaseModel):
    webhook_url: Optional[str] = None


class PruneTracesRequest(BaseModel):
    older_than_days: float = Field(default=30.0, ge=0.0, le=3650.0)
    keep_min: int = Field(default=200, ge=0, le=50_000)


class PlaygroundRequest(BaseModel):
    user_input: str
    system_prompt: str = ""
    workflow_id: Optional[str] = None
    json_mode: bool = False
    required_fields: Optional[List[str]] = None


class BrowserAuditRequest(BaseModel):
    name: str = "Uploaded Agent Workflow"
    content: str
    format: str = Field(default="jsonl", pattern="^(jsonl|csv)$")
    monthly_calls: int = Field(default=500_000, ge=1_000, le=500_000_000)
    cost_per_100k: float = Field(default=234.0, ge=1.0, le=50_000.0)
    frontier_ms: float = Field(default=820.0, ge=50.0, le=30_000.0)


def _extract_text_and_check_multimodal(content: Any) -> Tuple[str, bool]:
    """Handle OpenAI/Anthropic string, None, or multimodal list content safely."""
    if content is None:
        return "", False
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        parts: List[str] = []
        has_media = False
        for block in content:
            if isinstance(block, dict):
                btype = str(block.get("type", ""))
                if btype == "text":
                    parts.append(str(block.get("text", "")))
                else:
                    has_media = True
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p), has_media
    return str(content), False


class UpstreamHTTPError(Exception):
    def __init__(self, status_code: int, body: Any):
        super().__init__(f"Upstream HTTP {status_code}")
        self.status_code = status_code
        self.body = body


class HotpathEngine:
    """Orchestrates trace capture, drift invalidation, versioned compilation, continual routing, and shadow eval."""

    def __init__(self, config: Optional[HotpathConfig] = None):
        self.config = config or HotpathConfig()
        self.config.ensure_dirs()
        self.store = TraceStore(self.config.db_path)
        self.detector = HotpathDetector(self.store, self.config)
        self.compiler = SkillCompiler(self.config, self.store)
        self.bouncer = ContinualBouncer(self.config)
        self.shadow = ShadowEvaluator(self.config, self.store)
        self.drift = DriftDetector()
        self.assembler = StructuredOutputAssembler()
        self._last_shadow_reports: Dict[str, Dict[str, Any]] = {}
        self._load_existing_skills()

    def _load_existing_skills(self) -> None:
        for rec in self.store.list_skills():
            p = Path(rec.artifact_path)
            if p.exists():
                try:
                    skill = CompiledSkill.load(p)
                    traces = self.store.get_traces(workflow_id=rec.workflow_id, limit=60, frontier_only=True)
                    sys_prompt = traces[0].system_prompt if traces else rec.name
                    samples = [t.user_input for t in traces[:40]] or [rec.name]
                    self.bouncer.register_skill(skill, sys_prompt, samples, epochs=6)
                except Exception:
                    continue

    def _estimate_tokens(self, text: str) -> int:
        return max(1, int(len((text or "").split()) * 1.35))

    def _skill_threshold_map(self, skills: Dict[str, SkillRecord]) -> Dict[str, Dict[str, Any]]:
        return {
            sid: {
                "confidence_threshold": s.confidence_threshold,
                "min_ood_cosine": s.min_ood_cosine,
                "always_escalate_labels": s.always_escalate_labels,
            }
            for sid, s in skills.items()
        }

    async def _call_frontier_openai_async(
        self,
        req: ChatCompletionRequest,
        system_prompt: str,
        user_input: str,
        caller_auth: str = "",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> Tuple[str, float, int, int, Optional[Dict[str, Any]]]:
        if req.hotpath_mock_frontier_output is not None and self.config.allow_mock_frontier:
            sim_ms = float(req.hotpath_mock_frontier_ms or 780.0)
            p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 380
            c_tok = self._estimate_tokens(req.hotpath_mock_frontier_output) + 8
            return req.hotpath_mock_frontier_output, sim_ms, p_tok, c_tok, None

        # Prefer caller Authorization header to prevent open-relay billing drain
        auth_header = caller_auth.strip()
        if not auth_header and self.config.allow_server_key_fallback:
            srv_key = self.config.upstream_api_key or os.environ.get("OPENAI_API_KEY", "")
            if srv_key:
                auth_header = f"Bearer {srv_key}"

        if auth_header and not auth_header.endswith(("your-key", "your-openai-key", "sk-demo", "dummy")):
            t0 = time.perf_counter()
            url = self.config.upstream_base_url.rstrip("/") + "/chat/completions"
            payload: Dict[str, Any] = {
                "model": req.model,
                "messages": [m.model_dump(exclude_none=True) for m in req.messages],
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if req.response_format:
                payload["response_format"] = req.response_format
            if req.tools:
                payload["tools"] = req.tools
            if req.tool_choice is not None:
                payload["tool_choice"] = req.tool_choice

            client = http_client or httpx.AsyncClient(timeout=30.0)
            close_after = http_client is None
            try:
                resp = await client.post(url, json=payload, headers={"Authorization": auth_header})
                if resp.status_code >= 400:
                    try:
                        err_body = resp.json()
                    except Exception:
                        err_body = {"error": {"message": resp.text}}
                    raise UpstreamHTTPError(resp.status_code, err_body)
                data = resp.json()
            finally:
                if close_after:
                    await client.aclose()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            msg_obj = data["choices"][0]["message"]
            out = str(msg_obj.get("content") or (json.dumps(msg_obj.get("tool_calls")) if msg_obj.get("tool_calls") else ""))
            usage = data.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", self._estimate_tokens(system_prompt + user_input)))
            c_tok = int(usage.get("completion_tokens", self._estimate_tokens(out)))
            return out, round(elapsed_ms, 2), p_tok, c_tok, data

        p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 420
        c_tok = 42
        fallback_reply = (
            f"[Frontier {req.model} Escalation Response] Handled complex, high-risk, schema-incomplete, "
            f"or drifted request directly on frontier model so the specialist never guesses."
        )
        return fallback_reply, 820.0, p_tok, c_tok, None

    async def _call_frontier_anthropic_async(
        self,
        req: AnthropicMessageRequest,
        system_prompt: str,
        user_input: str,
        caller_api_key: str = "",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> Tuple[str, float, int, int, Optional[Dict[str, Any]]]:
        if req.hotpath_mock_frontier_output is not None and self.config.allow_mock_frontier:
            sim_ms = float(req.hotpath_mock_frontier_ms or 860.0)
            p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 380
            c_tok = self._estimate_tokens(req.hotpath_mock_frontier_output) + 8
            return req.hotpath_mock_frontier_output, sim_ms, p_tok, c_tok, None

        api_key = caller_api_key.strip()
        if not api_key and self.config.allow_server_key_fallback:
            api_key = self.config.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY", "")

        if api_key and not api_key.endswith(("your-key", "your-anthropic-key", "sk-demo", "dummy")):
            t0 = time.perf_counter()
            url = self.config.anthropic_base_url.rstrip("/") + "/messages"
            payload: Dict[str, Any] = {
                "model": req.model,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "messages": [m.model_dump(exclude_none=True) for m in req.messages],
            }
            if system_prompt:
                payload["system"] = system_prompt
            if req.tools:
                payload["tools"] = req.tools

            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            client = http_client or httpx.AsyncClient(timeout=30.0)
            close_after = http_client is None
            try:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    try:
                        err_body = resp.json()
                    except Exception:
                        err_body = {"error": {"message": resp.text}}
                    raise UpstreamHTTPError(resp.status_code, err_body)
                data = resp.json()
            finally:
                if close_after:
                    await client.aclose()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            blocks = data.get("content", [])
            out = "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            if not out and blocks:
                out = json.dumps(blocks)
            usage = data.get("usage", {})
            p_tok = int(usage.get("input_tokens", self._estimate_tokens(system_prompt + user_input)))
            c_tok = int(usage.get("output_tokens", self._estimate_tokens(out)))
            return out, round(elapsed_ms, 2), p_tok, c_tok, data

        p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 420
        c_tok = 42
        fallback_reply = (
            f"[Anthropic {req.model} Escalation Response] Handled complex, high-risk, or drifted "
            f"request directly on Claude so the specialist never guesses."
        )
        return fallback_reply, 880.0, p_tok, c_tok, None

    def _evaluate_local_routing(
        self,
        model: str,
        system_prompt: str,
        user_input: str,
        workflow_hint: str,
        response_format: Optional[Dict[str, Any]],
        required_fields: Optional[List[str]],
        bypass_specialist: bool = False,
    ) -> Dict[str, Any]:
        """Synchronous CPU/SQLite routing & drift check (designed to run off the event loop)."""
        wf_id = compute_workflow_signature(system_prompt, workflow_hint)
        p_hash = hash_prompt(system_prompt)
        all_skills = {s.skill_id: s for s in self.store.list_skills()}
        wf_skill = self.store.get_skill_by_workflow(wf_id)

        drift_triggered = False
        drift_reason = None
        if wf_skill is not None and wf_skill.status in ("live", "shadow"):
            ev = self.drift.check(
                skill_id=wf_skill.skill_id,
                workflow_key=workflow_hint or wf_id,
                compiled_prompt_hash=wf_skill.prompt_hash,
                compiled_schema_hash=wf_skill.schema_hash,
                incoming_system_prompt=system_prompt,
                incoming_schema=response_format,
            )
            if ev is not None:
                drift_triggered = True
                drift_reason = f"Prompt/schema drift detected ({ev.reason}) — cartridge invalidated to STALE"
                self.store.update_skill_status(wf_skill.skill_id, "stale")
                self.store.add_drift_event(ev)
                wf_skill.status = "stale"
                all_skills[wf_skill.skill_id].status = "stale"

        live_skill_ids = {sid for sid, s in all_skills.items() if s.status == "live"}
        frontier_pricing = self.config.price_for(model)
        spec_pricing = self.config.price_for("hotpath-specialist")
        wf_locked_to_nonlive = wf_skill is not None and wf_skill.status in ("shadow", "paused", "stale")

        escalated = False
        esc_decision = None
        schema_escalation_reason = None
        canary_holdback = False

        if live_skill_ids and not wf_locked_to_nonlive and not drift_triggered and not bypass_specialist:
            # Gradual Canary Rollout gate: hold back (100 - canary_pct)% to Frontier with continuous shadow sampling
            if wf_skill is not None and wf_skill.status == "live" and wf_skill.canary_pct < 100:
                if random.uniform(0.0, 100.0) >= float(wf_skill.canary_pct):
                    canary_holdback = True

        if live_skill_ids and not wf_locked_to_nonlive and not drift_triggered and not bypass_specialist and not canary_holdback:
            decision = self.bouncer.route(
                system_prompt=system_prompt,
                user_input=user_input,
                workflow_id=wf_id if wf_id in self.bouncer.workflow_to_skill else None,
                allowed_skill_ids=live_skill_ids,
                skill_thresholds=self._skill_threshold_map(all_skills),
            )
            if decision.action == "serve_specialist" and decision.output is not None and decision.skill_id:
                final_output = decision.output
                json_valid = True
                extracted_payload = None

                wants_json = (
                    (response_format and response_format.get("type") in ("json_object", "json_schema"))
                    or bool(required_fields)
                )
                if wants_json:
                    ext = self.assembler.assemble(
                        queue_label=decision.output,
                        confidence=decision.specialist_confidence,
                        user_input=user_input,
                        required_fields=required_fields,
                    )
                    if ext.valid:
                        final_output = ext.json_text
                        extracted_payload = ext.payload
                    else:
                        json_valid = False
                        escalated = True
                        esc_decision = decision
                        schema_escalation_reason = ext.reason

                if json_valid:
                    p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 380
                    c_tok = self._estimate_tokens(final_output) + 8
                    f_cost = frontier_pricing.estimate_usd(p_tok, c_tok)
                    a_cost = spec_pricing.estimate_usd(p_tok, c_tok)
                    self.store.add_trace(
                        TraceRecord(
                            id=None,
                            timestamp=time.time(),
                            workflow_id=wf_id,
                            system_prompt=system_prompt,
                            user_input=user_input,
                            frontier_model=model,
                            frontier_output="",
                            served_by=f"skill:{decision.skill_id}",
                            routed_skill_id=decision.skill_id,
                            confidence=decision.specialist_confidence,
                            latency_ms=decision.latency_ms,
                            frontier_cost_usd=f_cost,
                            actual_cost_usd=a_cost,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            specialist_output=final_output,
                            prompt_hash=p_hash,
                        )
                    )
                    meta: Dict[str, Any] = {
                        "served_by": f"skill:{decision.skill_id}",
                        "skill_name": decision.skill_name,
                        "confidence": decision.specialist_confidence,
                        "ood_cosine": decision.ood_cosine,
                        "latency_ms": decision.latency_ms,
                        "saved_usd": round(max(0.0, f_cost - a_cost), 6),
                        "reason": decision.reason,
                    }
                    if extracted_payload is not None:
                        meta["structured_json"] = extracted_payload
                    return {
                        "handled": True,
                        "response": self._format_openai_response(
                            content=final_output,
                            model=f"hotpath/{decision.skill_id}",
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            hotpath_meta=meta,
                        ),
                    }
            else:
                escalated = decision.action == "escalate_to_frontier"
                esc_decision = decision

        return {
            "handled": False,
            "wf_id": wf_id,
            "prompt_hash": p_hash,
            "wf_skill": wf_skill,
            "drift_triggered": drift_triggered,
            "drift_reason": drift_reason,
            "drift_event": ev if drift_triggered else None,
            "escalated": escalated,
            "esc_decision": esc_decision,
            "schema_escalation_reason": schema_escalation_reason,
            "canary_holdback": canary_holdback,
            "bypass_reason": "Multimodal/tool-calling request passed through to Frontier" if bypass_specialist else None,
        }

    def _record_frontier_result(
        self,
        model: str,
        system_prompt: str,
        user_input: str,
        route_ctx: Dict[str, Any],
        f_out: str,
        f_ms: float,
        p_tok: int,
        c_tok: int,
    ) -> Dict[str, Any]:
        wf_id = route_ctx["wf_id"]
        wf_skill: Optional[SkillRecord] = route_ctx["wf_skill"]
        drift_triggered = route_ctx["drift_triggered"]
        drift_reason = route_ctx["drift_reason"]
        escalated = route_ctx["escalated"]
        esc_decision = route_ctx["esc_decision"]
        schema_escalation_reason = route_ctx["schema_escalation_reason"]
        bypass_reason = route_ctx["bypass_reason"]

        frontier_pricing = self.config.price_for(model)
        f_cost = frontier_pricing.estimate_usd(p_tok, c_tok)

        canary_holdback = bool(route_ctx.get("canary_holdback", False))
        shadow_sid = None
        shadow_out = None
        shadow_agreed = None
        should_shadow = (
            wf_skill is not None
            and wf_skill.skill_id in self.bouncer.skills
            and (wf_skill.status == "shadow" or (wf_skill.status == "live" and canary_holdback))
        )
        if should_shadow:
            s_model = self.bouncer.skills[wf_skill.skill_id]
            s_pred = s_model.predict(
                user_input=user_input,
                confidence_threshold=wf_skill.confidence_threshold or self.config.confidence_threshold,
                max_normalized_entropy=self.config.max_normalized_entropy,
                min_ood_cosine=wf_skill.min_ood_cosine or self.config.min_ood_cosine,
            )
            shadow_sid = wf_skill.skill_id
            shadow_out = s_pred.output
            shadow_agreed = s_pred.output.strip().lower() == f_out.strip().lower()
            self.store.record_shadow_observation(
                skill_id=shadow_sid,
                agreed=shadow_agreed,
                specialist_ms=s_pred.latency_ms,
                frontier_ms=f_ms,
                confident=s_pred.in_distribution,
            )

        if drift_triggered:
            served_by = "drift_fallback"
            reason = drift_reason
        elif canary_holdback and wf_skill is not None:
            served_by = "frontier"
            reason = f"Canary holdback ({wf_skill.canary_pct}% rollout) — served by Frontier with continuous shadow check"
        elif bypass_reason:
            served_by = "escalated_to_frontier"
            reason = bypass_reason
        elif escalated:
            served_by = "escalated_to_frontier"
            reason = schema_escalation_reason or (esc_decision.reason if esc_decision else "Escalated to Frontier")
        else:
            served_by = "frontier"
            reason = "Recorded frontier trace"

        self.store.add_trace(
            TraceRecord(
                id=None,
                timestamp=time.time(),
                workflow_id=wf_id,
                system_prompt=system_prompt,
                user_input=user_input,
                frontier_model=model,
                frontier_output=f_out,
                served_by=served_by,
                routed_skill_id=esc_decision.skill_id if esc_decision else (wf_skill.skill_id if drift_triggered and wf_skill else None),
                confidence=esc_decision.specialist_confidence if esc_decision else None,
                latency_ms=f_ms,
                frontier_cost_usd=f_cost,
                actual_cost_usd=f_cost,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                shadow_skill_id=shadow_sid,
                shadow_output=shadow_out,
                shadow_agreed=shadow_agreed,
                prompt_hash=route_ctx["prompt_hash"],
                is_holdout=bool(wf_skill is not None),
            )
        )
        return self._format_openai_response(
            content=f_out,
            model=model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            hotpath_meta={
                "served_by": served_by,
                "skill_name": esc_decision.skill_name if esc_decision else (wf_skill.name if wf_skill else None),
                "confidence": esc_decision.specialist_confidence if esc_decision else None,
                "ood_cosine": esc_decision.ood_cosine if esc_decision else None,
                "latency_ms": f_ms,
                "saved_usd": 0.0,
                "drift_detected": drift_triggered,
                "reason": reason,
            },
        )

    async def handle_chat_completion_async(
        self,
        req: ChatCompletionRequest,
        caller_auth: str = "",
        header_workflow: str = "",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> Dict[str, Any]:
        sys_parts: List[str] = []
        usr_parts: List[str] = []
        has_media_or_tools = bool(req.tools or req.tool_choice)
        for m in req.messages:
            if m.tool_calls:
                has_media_or_tools = True
            txt, media = _extract_text_and_check_multimodal(m.content)
            if media:
                has_media_or_tools = True
            if m.role == "system" and txt:
                sys_parts.append(txt)
            elif m.role == "user" and txt:
                usr_parts.append(txt)
        system_prompt = "\n".join(sys_parts).strip()
        user_input = "\n".join(usr_parts).strip()
        if not user_input and not has_media_or_tools:
            raise ValueError("Request must include at least one user message")

        wf_hint = (req.hotpath_workflow or header_workflow or "").strip()
        route_ctx = await anyio.to_thread.run_sync(
            self._evaluate_local_routing,
            req.model,
            system_prompt,
            user_input or "(multimodal/tool payload)",
            wf_hint,
            req.response_format,
            req.hotpath_required_fields,
            has_media_or_tools,
        )
        if route_ctx["handled"]:
            return route_ctx["response"]

        f_out, f_ms, p_tok, c_tok, raw_upstream = await self._call_frontier_openai_async(
            req, system_prompt, user_input, caller_auth=caller_auth, http_client=http_client
        )
        res = await anyio.to_thread.run_sync(
            self._record_frontier_result,
            req.model,
            system_prompt,
            user_input or "(multimodal/tool payload)",
            route_ctx,
            f_out,
            f_ms,
            p_tok,
            c_tok,
        )
        if route_ctx.get("drift_triggered") and route_ctx.get("drift_event") and self.config.drift_webhook_url:
            wf_sk = route_ctx.get("wf_skill")
            payload = build_drift_webhook_payload(
                route_ctx["drift_event"],
                wf_sk.name if wf_sk else route_ctx["drift_event"].skill_id,
            )
            await send_drift_webhook_async(self.config.drift_webhook_url, payload, http_client=http_client)

        if raw_upstream is not None:
            # Preserve untouched upstream OpenAI body (including tool_calls & finish_reason)
            raw_upstream["hotpath"] = res["hotpath"]
            return raw_upstream
        return res

    def handle_chat_completion(self, req: ChatCompletionRequest) -> Dict[str, Any]:
        """Synchronous convenience wrapper (used by demo bootstrap & local scripts)."""
        return anyio.run(self.handle_chat_completion_async, req)

    async def handle_anthropic_message_async(
        self,
        req: AnthropicMessageRequest,
        caller_api_key: str = "",
        header_workflow: str = "",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> Dict[str, Any]:
        sys_txt, sys_media = _extract_text_and_check_multimodal(req.system)
        usr_parts: List[str] = []
        has_media_or_tools = bool(req.tools) or sys_media
        for m in req.messages:
            txt, media = _extract_text_and_check_multimodal(m.content)
            if media:
                has_media_or_tools = True
            if m.role == "user" and txt:
                usr_parts.append(txt)
        user_input = "\n".join(usr_parts).strip()
        if not user_input and not has_media_or_tools:
            raise ValueError("Anthropic request must include at least one user message")

        wf_hint = (req.hotpath_workflow or header_workflow or "").strip()
        route_ctx = await anyio.to_thread.run_sync(
            self._evaluate_local_routing,
            req.model,
            sys_txt.strip(),
            user_input or "(multimodal/tool payload)",
            wf_hint,
            None,
            None,
            has_media_or_tools,
        )
        raw_upstream_anth: Optional[Dict[str, Any]] = None
        if route_ctx["handled"]:
            oai_res = route_ctx["response"]
        else:
            f_out, f_ms, p_tok, c_tok, raw_upstream_anth = await self._call_frontier_anthropic_async(
                req, sys_txt.strip(), user_input, caller_api_key=caller_api_key, http_client=http_client
            )
            oai_res = await anyio.to_thread.run_sync(
                self._record_frontier_result,
                req.model,
                sys_txt.strip(),
                user_input or "(multimodal/tool payload)",
                route_ctx,
                f_out,
                f_ms,
                p_tok,
                c_tok,
            )

        if route_ctx.get("drift_triggered") and route_ctx.get("drift_event") and self.config.drift_webhook_url:
            wf_sk = route_ctx.get("wf_skill")
            payload = build_drift_webhook_payload(
                route_ctx["drift_event"],
                wf_sk.name if wf_sk else route_ctx["drift_event"].skill_id,
            )
            await send_drift_webhook_async(self.config.drift_webhook_url, payload, http_client=http_client)

        if raw_upstream_anth is not None:
            # Preserve untouched upstream Anthropic body (including tool_use blocks & stop_reason)
            raw_upstream_anth["hotpath"] = oai_res["hotpath"]
            return raw_upstream_anth

        text = oai_res["choices"][0]["message"]["content"]
        return {
            "id": f"msg_hp_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "role": "assistant",
            "model": oai_res["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": oai_res["usage"]["prompt_tokens"],
                "output_tokens": oai_res["usage"]["completion_tokens"],
            },
            "hotpath": oai_res["hotpath"],
        }

    def compile_workflow(self, workflow_id: str, name: Optional[str] = None, schema: Optional[Dict] = None) -> Dict[str, Any]:
        detected = {d.workflow_id: d for d in self.detector.detect()}
        friendly = name or (detected[workflow_id].suggested_name if workflow_id in detected else f"Skill {workflow_id}")
        recent = self.store.get_traces(workflow_id=workflow_id, limit=10, frontier_only=True)
        sys_prompt = recent[0].system_prompt if recent else friendly
        p_hash = hash_prompt(sys_prompt)
        s_hash = hash_schema(schema)

        compiled, rec, div_report = self.compiler.compile_workflow_from_store(
            workflow_id,
            name=friendly,
            prompt_hash=p_hash,
            schema_hash=s_hash,
        )
        self.store.resolve_drift_for_skill(rec.skill_id)
        self._last_shadow_reports.pop(rec.skill_id, None)
        traces = self.store.get_traces(workflow_id=workflow_id, limit=60, frontier_only=True, holdout_only=False)
        self.bouncer.register_skill(compiled, sys_prompt, [t.user_input for t in traces] or [friendly])
        return {"skill": rec.to_dict(), "diversity": div_report.to_dict()}

    def rollback_skill(self, skill_id: str, target_version: Optional[int] = None) -> Dict[str, Any]:
        """Instant 1-click cartridge rollback to a prior verified version."""
        current = self.store.get_skill(skill_id)
        if not current:
            raise KeyError(f"Skill {skill_id} not found")
        versions = self.store.list_skill_versions(skill_id)
        if len(versions) < 2 and target_version is None:
            raise ValueError(f"Skill {skill_id} only has 1 compiled version; nothing to roll back to.")

        chosen = None
        if target_version is not None:
            for v in versions:
                if v.version == target_version:
                    chosen = v
                    break
        else:
            for v in versions:
                if v.version != current.version:
                    chosen = v
                    break
        if chosen is None:
            raise ValueError(f"Target version not found for skill {skill_id}")

        p = Path(chosen.artifact_path)
        if not p.exists():
            raise ValueError(f"Artifact missing on disk: {chosen.artifact_path}")

        loaded = CompiledSkill.load(p)
        traces = self.store.get_traces(workflow_id=current.workflow_id, limit=50, frontier_only=True)
        sys_prompt = traces[0].system_prompt if traces else current.name
        self.bouncer.register_skill(loaded, sys_prompt, [t.user_input for t in traces] or [current.name], epochs=6)

        current.version = chosen.version
        current.artifact_path = chosen.artifact_path
        current.artifact_size_kb = chosen.artifact_size_kb
        current.prompt_hash = chosen.prompt_hash
        current.schema_hash = chosen.schema_hash
        current.val_accuracy = chosen.val_accuracy
        current.labels = chosen.labels
        current.status = "live"
        current.updated_at = time.time()
        self.store.upsert_skill(current, record_version=False)
        self.store.resolve_drift_for_skill(skill_id)
        self._last_shadow_reports.pop(skill_id, None)
        return {"skill": current.to_dict(), "rolled_back_to_version": chosen.version}

    def export_skill_bundle(self, skill_id: str) -> Tuple[bytes, str]:
        """Package an isolated cartridge (.pt + .meta.json + SHA-256 manifest) as a portable `.hotpath.zip`."""
        rec = self.store.get_skill(skill_id)
        if not rec:
            raise KeyError(f"Skill {skill_id} not found")
        pt_path = Path(rec.artifact_path)
        meta_path = pt_path.with_suffix(".meta.json")
        if not pt_path.exists() or not meta_path.exists():
            raise ValueError(f"Artifact or metadata missing for {skill_id}")

        pt_bytes = pt_path.read_bytes()
        meta_bytes = meta_path.read_bytes()
        manifest = {
            "bundle_format": "hotpath-cartridge-v1",
            "exported_at": time.time(),
            "skill": rec.to_dict(),
            "sha256_weights": hashlib.sha256(pt_bytes).hexdigest(),
            "sha256_meta": hashlib.sha256(meta_bytes).hexdigest(),
        }
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("weights.pt", pt_bytes)
            zf.writestr("weights.meta.json", meta_bytes)
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        filename = f"{rec.skill_id}_v{rec.version}.hotpath.zip"
        return buf.getvalue(), filename

    def import_skill_bundle(self, bundle_bytes: bytes) -> Dict[str, Any]:
        """Verify SHA-256 integrity, load strictly via weights_only=True, and register cartridge in SHADOW."""
        if len(bundle_bytes) > 25_000_000:
            raise ValueError("Cartridge bundle exceeds 25 MB safety limit")
        try:
            zf = zipfile.ZipFile(io.BytesIO(bundle_bytes), "r")
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid .hotpath.zip bundle: {exc}") from exc

        with zf:
            names = set(zf.namelist())
            for req_name in ("weights.pt", "weights.meta.json", "manifest.json"):
                if req_name not in names:
                    raise ValueError(f"Cartridge bundle missing required entry: {req_name}")
                if zf.getinfo(req_name).file_size > 25_000_000:
                    raise ValueError(f"Uncompressed entry {req_name} exceeds 25 MB safety limit")
            pt_bytes = zf.read("weights.pt")
            meta_bytes = zf.read("weights.meta.json")
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        if manifest.get("bundle_format") != "hotpath-cartridge-v1":
            raise ValueError("Unsupported cartridge bundle format")
        actual_w = hashlib.sha256(pt_bytes).hexdigest()
        actual_m = hashlib.sha256(meta_bytes).hexdigest()
        if not hmac.compare_digest(actual_w, str(manifest.get("sha256_weights", ""))):
            raise ValueError("Integrity check failed: SHA-256 mismatch on weights.pt")
        if not hmac.compare_digest(actual_m, str(manifest.get("sha256_meta", ""))):
            raise ValueError("Integrity check failed: SHA-256 mismatch on weights.meta.json")

        sk_info = manifest.get("skill") or {}
        meta = json.loads(meta_bytes.decode("utf-8"))
        sid = str(meta["skill_id"])
        wf_id = str(meta["workflow_id"])
        name = str(meta["name"])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", sid):
            raise ValueError(f"Invalid skill_id in cartridge bundle: {sid!r}")

        # Validate weights_only=True loading in an isolated temp dir BEFORE touching artifacts_dir
        with tempfile.TemporaryDirectory() as td:
            tmp_pt = Path(td) / "weights.pt"
            tmp_pt.write_bytes(pt_bytes)
            tmp_pt.with_suffix(".meta.json").write_bytes(meta_bytes)
            CompiledSkill.load(tmp_pt)

        existing = self.store.get_skill(sid)
        wf_owner = self.store.get_skill_by_workflow(wf_id)
        if wf_owner is not None and wf_owner.skill_id != sid:
            raise ValueError(f"Workflow {wf_id} is already owned by skill {wf_owner.skill_id}")

        next_v = (max(existing.version, self.store.max_skill_version(sid)) + 1) if existing else 1
        self.config.ensure_dirs()
        target_pt = (self.config.artifacts_dir / f"{sid}_v{next_v}.pt").resolve()
        if not target_pt.is_relative_to(self.config.artifacts_dir.resolve()):
            raise ValueError("Resolved cartridge artifact path escapes artifacts_dir")
        target_meta = target_pt.with_suffix(".meta.json")
        target_pt.write_bytes(pt_bytes)
        target_meta.write_bytes(meta_bytes)
        loaded = CompiledSkill.load(target_pt)
        now = time.time()
        rec = SkillRecord(
            skill_id=sid,
            workflow_id=wf_id,
            name=name,
            status="shadow",  # Always import in safe SHADOW mode
            backend=str(sk_info.get("backend", "torch_fast")),
            artifact_path=str(target_pt),
            artifact_size_kb=round(len(pt_bytes) / 1024.0, 1),
            labels=list(loaded.labels),
            train_samples_raw=int(sk_info.get("train_samples_raw", 0)),
            train_samples_kept=int(sk_info.get("train_samples_kept", 0)),
            unique_ratio=float(sk_info.get("unique_ratio", 1.0)),
            val_accuracy=float(sk_info.get("val_accuracy", 0.0)),
            shadow_samples=0,
            shadow_agreement=0.0,
            avg_specialist_ms=float(sk_info.get("avg_specialist_ms", 1.5)),
            avg_frontier_ms=float(sk_info.get("avg_frontier_ms", 820.0)),
            created_at=now,
            updated_at=now,
            prompt_hash=str(sk_info.get("prompt_hash", "")),
            schema_hash=str(sk_info.get("schema_hash", "none")),
            confidence_threshold=sk_info.get("confidence_threshold"),
            min_ood_cosine=sk_info.get("min_ood_cosine"),
            always_escalate_labels=list(sk_info.get("always_escalate_labels") or []),
            version=next_v,
        )
        self.store.upsert_skill(rec, record_version=True)
        self._last_shadow_reports.pop(sid, None)
        self.bouncer.register_skill(loaded, name, [name] + list(loaded.labels), epochs=6)
        return {"status": "imported", "skill": rec.to_dict(), "sha256_verified": True}

    def run_shadow_test(self, skill_id: str, auto_promote: bool = False) -> Dict[str, Any]:
        """Zero-leakage Shadow Evaluation strictly using reserved holdout / post-compile traces."""
        rec = self.store.get_skill(skill_id)
        if not rec or skill_id not in self.bouncer.skills:
            raise KeyError(f"Skill {skill_id} not found")

        holdout_traces = self.store.get_traces(
            workflow_id=rec.workflow_id,
            limit=200,
            frontier_only=True,
            holdout_only=True,
            prompt_hash=rec.prompt_hash or None,
        )
        if len(holdout_traces) < 6:
            raise ValueError(
                f"Only {len(holdout_traces)} unseen holdout traces available for shadow evaluation (need >= 6)."
            )
        slice_traces = holdout_traces[: min(64, len(holdout_traces))]
        report = self.shadow.evaluate_batch(
            skill=self.bouncer.skills[skill_id],
            inputs=[t.user_input for t in slice_traces],
            frontier_outputs=[t.frontier_output for t in slice_traces],
            frontier_avg_ms=rec.avg_frontier_ms or 800.0,
            auto_promote=auto_promote,
            confidence_threshold=rec.confidence_threshold,
            min_ood_cosine=rec.min_ood_cosine,
        )
        rep_dict = report.to_dict()
        self._last_shadow_reports[skill_id] = rep_dict
        return rep_dict

    def bootstrap_live_demo(self) -> Dict[str, Any]:
        """Populate 3 enterprise workflows, compile & shadow-test on unseen holdouts, and stream live traffic + OOD."""
        self.store.clear_all(artifacts_dir=self.config.artifacts_dir)
        self.bouncer = ContinualBouncer(self.config)
        self._last_shadow_reports.clear()

        compiled_summary = []
        for idx, (wk_key, spec) in enumerate(WORKLOADS.items()):
            wf_id = compute_workflow_signature(spec.system_prompt, wk_key)
            p_hash = hash_prompt(spec.system_prompt)
            train_x, train_y = generate_dataset(wk_key, n_per_class=28, seed=100 + idx, inject_duplicate_ratio=0.45)
            pricing = self.config.price_for(spec.frontier_model)
            f_cost = pricing.estimate_usd(spec.prompt_tokens_avg, spec.completion_tokens_avg)

            for x, y in zip(train_x, train_y):
                self.store.add_trace(
                    TraceRecord(
                        id=None,
                        timestamp=time.time(),
                        workflow_id=wf_id,
                        system_prompt=spec.system_prompt,
                        user_input=x,
                        frontier_model=spec.frontier_model,
                        frontier_output=y,
                        served_by="frontier",
                        routed_skill_id=None,
                        confidence=None,
                        latency_ms=spec.frontier_avg_ms,
                        frontier_cost_usd=f_cost,
                        actual_cost_usd=f_cost,
                        prompt_tokens=spec.prompt_tokens_avg,
                        completion_tokens=spec.completion_tokens_avg,
                        prompt_hash=p_hash,
                    )
                )

            res = self.compile_workflow(wf_id, name=spec.name)
            sid = res["skill"]["skill_id"]

            # Strictly unseen eval templates for shadow verification
            val_x, val_y = generate_dataset(wk_key, n_per_class=8, seed=900 + idx, split="eval")
            shadow_rep = self.shadow.evaluate_batch(
                skill=self.bouncer.skills[sid],
                inputs=val_x,
                frontier_outputs=val_y,
                frontier_avg_ms=spec.frontier_avg_ms,
                auto_promote=True,
            )
            self._last_shadow_reports[sid] = shadow_rep.to_dict()

            if shadow_rep.eligible_for_promotion:
                live_x, live_y = generate_dataset(wk_key, n_per_class=8, seed=1500 + idx, split="eval")
                for lx, ly in zip(live_x, live_y):
                    self.handle_chat_completion(
                        ChatCompletionRequest(
                            model=spec.frontier_model,
                            messages=[
                                ChatMessage(role="system", content=spec.system_prompt),
                                ChatMessage(role="user", content=lx),
                            ],
                            hotpath_workflow=wk_key,
                            hotpath_mock_frontier_output=ly,
                            hotpath_mock_frontier_ms=spec.frontier_avg_ms,
                        )
                    )
            compiled_summary.append({"workflow": spec.name, "skill_id": sid, "shadow": shadow_rep.to_dict()})

        frt_spec = WORKLOADS["freight_router"]
        for ood in OOD_EDGE_CASES[:4]:
            self.handle_chat_completion(
                ChatCompletionRequest(
                    model=frt_spec.frontier_model,
                    messages=[
                        ChatMessage(role="system", content=frt_spec.system_prompt),
                        ChatMessage(role="user", content=ood),
                    ],
                    hotpath_workflow="freight_router",
                )
            )

        return {"status": "bootstrapped", "skills": compiled_summary, "summary": self.store.summary_metrics()}

    def prometheus_metrics_text(self) -> str:
        s = self.store.summary_metrics()
        skills = self.store.list_skills()
        live_cnt = sum(1 for sk in skills if sk.status == "live")
        stale_cnt = sum(1 for sk in skills if sk.status == "stale")
        lines = [
            "# HELP hotpath_requests_total Total proxy requests processed",
            "# TYPE hotpath_requests_total counter",
            f"hotpath_requests_total {int(s['total_requests'])}",
            "# HELP hotpath_specialist_hits_total Requests served locally by isolated mini-brains",
            "# TYPE hotpath_specialist_hits_total counter",
            f"hotpath_specialist_hits_total {int(s['specialist_hits'])}",
            "# HELP hotpath_safe_escalations_total Requests safely escalated to frontier (OOD/schema/drift/risk)",
            "# TYPE hotpath_safe_escalations_total counter",
            f"hotpath_safe_escalations_total {int(s['safe_escalations'])}",
            "# HELP hotpath_savings_usd_total Cumulative USD saved vs frontier baseline",
            "# TYPE hotpath_savings_usd_total counter",
            f"hotpath_savings_usd_total {float(s['saved_usd']):.6f}",
            "# HELP hotpath_live_savings_pct Post-compile live cost savings percentage",
            "# TYPE hotpath_live_savings_pct gauge",
            f"hotpath_live_savings_pct {float(s['live_savings_pct']):.2f}",
            "# HELP hotpath_specialist_avg_latency_ms Average specialist latency in milliseconds",
            "# TYPE hotpath_specialist_avg_latency_ms gauge",
            f"hotpath_specialist_avg_latency_ms {float(s['specialist_avg_ms']):.3f}",
            "# HELP hotpath_skills_live Number of live compiled cartridges",
            "# TYPE hotpath_skills_live gauge",
            f"hotpath_skills_live {live_cnt}",
            "# HELP hotpath_skills_stale Number of drift-invalidated stale cartridges",
            "# TYPE hotpath_skills_stale gauge",
            f"hotpath_skills_stale {stale_cnt}",
            "# HELP hotpath_open_drift_alerts Unresolved prompt/schema drift alerts",
            "# TYPE hotpath_open_drift_alerts gauge",
            f"hotpath_open_drift_alerts {int(s['open_drift_alerts'])}",
        ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _format_openai_response(
        content: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        hotpath_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "id": f"chatcmpl-hp-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "hotpath": hotpath_meta,
        }


def _hotpath_headers(meta: Dict[str, Any]) -> Dict[str, str]:
    headers = {
        "X-Hotpath-Served-By": str(meta.get("served_by", "frontier")),
        "X-Hotpath-Latency-Ms": str(meta.get("latency_ms", 0.0)),
        "X-Hotpath-Saved-Usd": str(meta.get("saved_usd", 0.0)),
    }
    if meta.get("confidence") is not None:
        headers["X-Hotpath-Confidence"] = str(meta["confidence"])
    if meta.get("drift_detected"):
        headers["X-Hotpath-Drift-Detected"] = "true"
    return headers


async def _sse_stream(oai_payload: Dict[str, Any]) -> AsyncIterator[bytes]:
    """Emit standard OpenAI Server-Sent Events (SSE) chunks for `stream=True`."""
    content = oai_payload["choices"][0]["message"]["content"]
    cid = oai_payload["id"]
    model = oai_payload["model"]
    created = oai_payload["created"]

    first = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
        "hotpath": oai_payload.get("hotpath"),
    }
    yield f"data: {json.dumps(first)}\n\n".encode("utf-8")

    final = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(final)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


def create_app(config: Optional[HotpathConfig] = None) -> Starlette:
    base_engine = HotpathEngine(config=config)
    web_dir = Path(__file__).parent / "web"

    # Multi-visitor demo session manager (enabled via HOTPATH_PUBLIC_DEMO_ISOLATION=1)
    # Clones the pre-bootstrapped SQLite DB + cartridges in ~15ms per visitor so Reset/Drift
    # clicked by one visitor NEVER affects another concurrent visitor on a hosted demo URL.
    _sess_lock = threading.RLock()
    _sessions: "OrderedDict[str, HotpathEngine]" = OrderedDict()

    def _clone_engine_for_session(sid: str) -> HotpathEngine:
        sess_root = base_engine.config.data_dir / "sessions" / sid
        sess_cart = sess_root / "cartridges"
        sess_cart.mkdir(parents=True, exist_ok=True)
        # Copy pre-bootstrapped SQLite DB (WAL-flushed) + cartridge artifacts into isolated dir
        base_db = base_engine.config.db_path
        if base_db and base_db.exists():
            try:
                with base_engine.store._lock, base_engine.store._connect() as conn:
                    conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass
            shutil.copy2(base_db, sess_root / "hotpath.db")
        base_cart = base_engine.config.artifacts_dir
        if base_cart and base_cart.exists():
            for f in base_cart.iterdir():
                if f.is_file():
                    shutil.copy2(f, sess_cart / f.name)

        sess_cfg = HotpathConfig(
            data_dir=sess_root,
            upstream_base_url=base_engine.config.upstream_base_url,
            upstream_api_key=base_engine.config.upstream_api_key,
            anthropic_base_url=base_engine.config.anthropic_base_url,
            anthropic_api_key=base_engine.config.anthropic_api_key,
            admin_token=base_engine.config.admin_token,
            drift_webhook_url=base_engine.config.drift_webhook_url,
            allow_mock_frontier=base_engine.config.allow_mock_frontier,
            allow_demo_endpoints=base_engine.config.allow_demo_endpoints,
            isolate_demo_sessions=False,
            allow_server_key_fallback=base_engine.config.allow_server_key_fallback,
            max_request_bytes=base_engine.config.max_request_bytes,
            confidence_threshold=base_engine.config.confidence_threshold,
            max_normalized_entropy=base_engine.config.max_normalized_entropy,
            min_ood_cosine=base_engine.config.min_ood_cosine,
        )
        sess_eng = HotpathEngine(config=sess_cfg)
        # Re-point artifact_path rows in cloned SQLite to this session's cartridges dir
        for sk in sess_eng.store.list_skills():
            fname = Path(sk.artifact_path).name
            new_p = sess_cart / fname
            if new_p.exists() and str(new_p) != sk.artifact_path:
                sk.artifact_path = str(new_p)
                sess_eng.store.upsert_skill(sk, record_version=False)
        sess_eng._last_shadow_reports = dict(base_engine._last_shadow_reports)
        return sess_eng

    def _get_engine(request: Request) -> Tuple[HotpathEngine, Optional[str]]:
        if not base_engine.config.isolate_demo_sessions:
            return base_engine, None
        raw_sid = request.cookies.get("hotpath_sid", "")
        new_cookie: Optional[str] = None
        if not re.fullmatch(r"[a-f0-9]{16}", raw_sid):
            raw_sid = uuid.uuid4().hex[:16]
            new_cookie = raw_sid
        with _sess_lock:
            if raw_sid in _sessions:
                _sessions.move_to_end(raw_sid)
                return _sessions[raw_sid], new_cookie
            eng = _clone_engine_for_session(raw_sid)
            _sessions[raw_sid] = eng
            while len(_sessions) > max(base_engine.config.max_demo_sessions, 2):
                old_sid, _ = _sessions.popitem(last=False)
                old_dir = base_engine.config.data_dir / "sessions" / old_sid
                shutil.rmtree(old_dir, ignore_errors=True)
            return eng, new_cookie

    def _attach_cookie(resp: Response, new_sid: Optional[str]) -> Response:
        if new_sid:
            resp.set_cookie(
                "hotpath_sid",
                new_sid,
                max_age=86400,
                httponly=True,
                samesite="lax",
            )
        return resp

    engine = base_engine

    @asynccontextmanager
    async def lifespan(app: Starlette):
        app.state.http_client = httpx.AsyncClient(timeout=30.0)
        try:
            yield
        finally:
            await app.state.http_client.aclose()

    audit_sem = anyio.Semaphore(2)

    def _require_admin(request: Request) -> Optional[JSONResponse]:
        token = engine.config.admin_token
        if not token:
            return None
        auth = request.headers.get("authorization", "")
        bearer_ok = auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], token)
        hdr_ok = hmac.compare_digest(request.headers.get("x-hotpath-admin", ""), token)
        if bearer_ok or hdr_ok:
            return None
        return JSONResponse({"detail": "Unauthorized: valid HOTPATH_ADMIN_TOKEN required"}, status_code=401)

    async def _read_json_bounded(request: Request) -> Any:
        raw = await request.body()
        if len(raw) > engine.config.max_request_bytes:
            raise ValueError(f"Request body exceeds {engine.config.max_request_bytes} bytes")
        return json.loads(raw.decode("utf-8")) if raw else {}

    async def root(request: Request):
        _eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        index = web_dir / "index.html"
        resp = FileResponse(str(index)) if index.exists() else HTMLResponse("<h1>Hotpath Proxy Running</h1>")
        return _attach_cookie(resp, new_sid)

    async def health(request: Request):
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        return _attach_cookie(
            JSONResponse(
                {
                    "status": "ok",
                    "skills_loaded": len(eng.bouncer.skills),
                    "version": "1.7.0",
                    "isolated_demo_sessions": base_engine.config.isolate_demo_sessions,
                }
            ),
            new_sid,
        )

    async def openapi_spec(_request: Request):
        return JSONResponse(
            {
                "openapi": "3.1.0",
                "info": {
                    "title": "Hotpath Proxy & Control Plane API",
                    "version": "1.7.0",
                    "description": "Drop-in OpenAI & Anthropic JIT compiler proxy with physically isolated specialist cartridges, zero-leakage holdout shadow verification, drift auto-invalidation, and gradual canary rollouts.",
                },
                "paths": {
                    "/v1/chat/completions": {"post": {"summary": "OpenAI-compatible chat completions (supports stream=True SSE, JSON mode, tools/multimodal pass-through, X-Hotpath-* headers)"}},
                    "/v1/messages": {"post": {"summary": "Anthropic Messages API compatible proxy with real upstream Claude forwarding"}},
                    "/health": {"get": {"summary": "Liveness & loaded cartridge count"}},
                    "/metrics": {"get": {"summary": "Prometheus text exposition metrics"}},
                    "/api/dashboard": {"get": {"summary": "Control-plane snapshot: summary KPIs, per-workflow breakdown, detected hotpaths, skills, drift events, recent traces"}},
                    "/api/compile/{workflow_id}": {"post": {"summary": "Compile a repetitive workflow into a new versioned weights_only=True specialist cartridge"}},
                    "/api/skills/{skill_id}/shadow": {"post": {"summary": "Run zero-leakage unseen holdout shadow verification"}},
                    "/api/skills/{skill_id}/report": {"get": {"summary": "Retrieve holdout confusion matrix, per-class precision/recall, disagreements, and Pareto curve"}},
                    "/api/skills/{skill_id}/status": {"post": {"summary": "Toggle cartridge status (shadow | live | paused | stale)"}},
                    "/api/skills/{skill_id}/config": {"post": {"summary": "Update per-skill confidence_threshold, min_ood_cosine, canary_pct (0-100), and always_escalate_labels"}},
                    "/api/skills/{skill_id}/rollback": {"post": {"summary": "Instant 1-click rollback to a previous compiled cartridge version"}},
                    "/api/skills/{skill_id}/export": {"get": {"summary": "Export SHA-256 signed portable .hotpath.zip cartridge bundle"}},
                    "/api/skills/import": {"post": {"summary": "Verify SHA-256 & weights_only=True and import a .hotpath.zip bundle safely in SHADOW mode"}},
                    "/api/audit/run": {"post": {"summary": "Offline Shadow Audit for plain JSONL/CSV, OpenAI messages, Helicone, or LangSmith logs"}},
                    "/api/traces/export": {"get": {"summary": "Export routing audit trail as JSONL or formula-safe CSV"}},
                    "/api/traces/prune": {"post": {"summary": "Prune traces older than N days and checkpoint SQLite WAL"}},
                    "/api/alerts/test": {"post": {"summary": "Validate SSRF rules and test Slack/JSON drift webhook connectivity"}},
                },
            }
        )

    async def metrics(request: Request):
        eng, _ = await anyio.to_thread.run_sync(_get_engine, request)
        text = await anyio.to_thread.run_sync(eng.prometheus_metrics_text)
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4; charset=utf-8")

    async def chat_completions(request: Request):
        try:
            eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
            body = await _read_json_bounded(request)
            req = ChatCompletionRequest.model_validate(body)
            res = await eng.handle_chat_completion_async(
                req,
                caller_auth=request.headers.get("authorization", ""),
                header_workflow=request.headers.get("x-hotpath-workflow", ""),
                http_client=getattr(request.app.state, "http_client", None),
            )
            headers = _hotpath_headers(res.get("hotpath", {}))
            if req.stream:
                return _attach_cookie(StreamingResponse(_sse_stream(res), media_type="text/event-stream", headers=headers), new_sid)
            return _attach_cookie(JSONResponse(res, headers=headers), new_sid)
        except UpstreamHTTPError as exc:
            return JSONResponse(exc.body, status_code=exc.status_code)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def anthropic_messages(request: Request):
        try:
            eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
            body = await _read_json_bounded(request)
            req = AnthropicMessageRequest.model_validate(body)
            res = await eng.handle_anthropic_message_async(
                req,
                caller_api_key=request.headers.get("x-api-key", ""),
                header_workflow=request.headers.get("x-hotpath-workflow", ""),
                http_client=getattr(request.app.state, "http_client", None),
            )
            return _attach_cookie(JSONResponse(res, headers=_hotpath_headers(res.get("hotpath", {}))), new_sid)
        except UpstreamHTTPError as exc:
            return JSONResponse(exc.body, status_code=exc.status_code)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def dashboard(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)

        def _build():
            skills = eng.store.list_skills()
            return {
                "version": "1.7.0",
                "isolated_demo_session": base_engine.config.isolate_demo_sessions,
                "summary": eng.store.summary_metrics(),
                "workflow_breakdown": eng.store.get_workflow_live_breakdown(),
                "hotpaths": [h.to_dict() for h in eng.detector.detect()],
                "skills": [
                    {
                        **s.to_dict(),
                        "versions_count": len(eng.store.list_skill_versions(s.skill_id)),
                        "has_shadow_report": s.skill_id in eng._last_shadow_reports,
                    }
                    for s in skills
                ],
                "drift_events": [e.to_dict() for e in eng.store.list_drift_events(limit=10)],
                "recent_traces": [t.to_dict() for t in eng.store.get_traces(limit=30)],
            }

        return _attach_cookie(JSONResponse(await anyio.to_thread.run_sync(_build)), new_sid)

    async def compile_wf(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        wf_id = request.path_params["workflow_id"]
        name = None
        schema = None
        try:
            raw = await request.body()
            if raw:
                req = CompileRequest.model_validate_json(raw)
                name = req.name
                schema = req.response_format
            res = await anyio.to_thread.run_sync(eng.compile_workflow, wf_id, name, schema)
            return _attach_cookie(JSONResponse(res), new_sid)
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def shadow_eval(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        auto_promote = request.query_params.get("auto_promote", "false").lower() == "true"
        try:
            rep = await anyio.to_thread.run_sync(eng.run_shadow_test, sid, auto_promote)
            return _attach_cookie(JSONResponse(rep), new_sid)
        except KeyError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def get_shadow_report(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        if sid in eng._last_shadow_reports:
            return _attach_cookie(JSONResponse(eng._last_shadow_reports[sid]), new_sid)
        try:
            rep = await anyio.to_thread.run_sync(eng.run_shadow_test, sid, False)
            return _attach_cookie(JSONResponse(rep), new_sid)
        except KeyError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def set_status(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        try:
            req = StatusUpdateRequest.model_validate(await _read_json_bounded(request))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        ok = await anyio.to_thread.run_sync(eng.store.update_skill_status, sid, req.status)
        if not ok:
            return JSONResponse({"detail": f"Skill {sid} not found"}, status_code=404)
        return _attach_cookie(JSONResponse({"skill_id": sid, "status": req.status}), new_sid)

    async def update_guardrails(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        try:
            req = GuardrailUpdateRequest.model_validate(await _read_json_bounded(request))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        updated = await anyio.to_thread.run_sync(
            eng.store.update_skill_guardrails,
            sid,
            req.confidence_threshold,
            req.min_ood_cosine,
            req.always_escalate_labels,
            req.canary_pct,
        )
        if not updated:
            return JSONResponse({"detail": f"Skill {sid} not found"}, status_code=404)
        eng._last_shadow_reports.pop(sid, None)
        return _attach_cookie(JSONResponse(updated.to_dict()), new_sid)

    async def list_versions(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        vers = await anyio.to_thread.run_sync(eng.store.list_skill_versions, sid)
        return _attach_cookie(JSONResponse({"skill_id": sid, "versions": [v.to_dict() for v in vers]}), new_sid)

    async def rollback_version(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        target_v = None
        try:
            raw = await request.body()
            if raw:
                req = RollbackRequest.model_validate_json(raw)
                target_v = req.version
            res = await anyio.to_thread.run_sync(eng.rollback_skill, sid, target_v)
            return _attach_cookie(JSONResponse(res), new_sid)
        except KeyError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=404)
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def playground(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        try:
            req = PlaygroundRequest.model_validate(await _read_json_bounded(request))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

        def _run():
            all_skills = {s.skill_id: s for s in eng.store.list_skills()}
            allowed = {sid for sid, s in all_skills.items() if s.status in ("live", "shadow")}
            decision = eng.bouncer.route(
                system_prompt=req.system_prompt,
                user_input=req.user_input,
                workflow_id=req.workflow_id,
                allowed_skill_ids=allowed,
                skill_thresholds=eng._skill_threshold_map(all_skills),
            )
            out = decision.to_dict()
            out["wire_headers"] = {
                "X-Hotpath-Served-By": f"skill:{decision.skill_id}" if decision.action == "serve_specialist" else "escalated_to_frontier",
                "X-Hotpath-Latency-Ms": str(decision.latency_ms),
                "X-Hotpath-Confidence": str(decision.specialist_confidence),
            }
            if req.json_mode and decision.action == "serve_specialist" and decision.output:
                ext = eng.assembler.assemble(
                    queue_label=decision.output,
                    confidence=decision.specialist_confidence,
                    user_input=req.user_input,
                    required_fields=req.required_fields,
                )
                out["structured_json"] = ext.payload
                if not ext.valid:
                    out["action"] = "escalate_to_frontier"
                    out["reason"] = ext.reason
                else:
                    out["output"] = ext.json_text
            return out

        return _attach_cookie(JSONResponse(await anyio.to_thread.run_sync(_run)), new_sid)

    async def simulate_drift(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        if not engine.config.allow_demo_endpoints:
            return JSONResponse({"detail": "Demo endpoints disabled (HOTPATH_DEMO_MODE=0)"}, status_code=403)
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        frt = WORKLOADS["freight_router"]
        edited_prompt = frt.system_prompt + " Also classify customs brokerage holds as CUSTOMS_HOLD."
        res = await eng.handle_chat_completion_async(
            ChatCompletionRequest(
                model=frt.frontier_model,
                messages=[
                    ChatMessage(role="system", content=edited_prompt),
                    ChatMessage(role="user", content="Shipment #88412 held at border customs clearance."),
                ],
                hotpath_workflow="freight_router",
                hotpath_mock_frontier_output="CUSTOMS_HOLD",
            )
        )
        return _attach_cookie(JSONResponse(res), new_sid)

    async def demo_bootstrap(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        if not engine.config.allow_demo_endpoints:
            return JSONResponse({"detail": "Demo endpoints disabled (HOTPATH_DEMO_MODE=0)"}, status_code=403)
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        res = await anyio.to_thread.run_sync(eng.bootstrap_live_demo)
        return _attach_cookie(JSONResponse(res), new_sid)

    async def test_alert_webhook(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        try:
            raw = await request.body()
            req = AlertTestRequest.model_validate_json(raw) if raw else AlertTestRequest()
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        url = (req.webhook_url or engine.config.drift_webhook_url or "").strip()
        if not url:
            return JSONResponse({"detail": "No webhook_url provided and HOTPATH_DRIFT_WEBHOOK_URL is unset"}, status_code=400)
        from .drift import DriftEvent
        test_ev = DriftEvent(
            id=None,
            timestamp=time.time(),
            skill_id="skill_test",
            workflow_key="hotpath_webhook_test",
            reason="webhook_connectivity_test",
            old_prompt_hash="00000000",
            new_prompt_hash="11111111",
            old_schema_hash="none",
            new_schema_hash="none",
        )
        payload = build_drift_webhook_payload(test_ev, "Hotpath Drift Alert Test")
        ok, detail = await send_drift_webhook_async(
            url, payload, http_client=getattr(request.app.state, "http_client", None)
        )
        return JSONResponse({"delivered": ok, "detail": detail}, status_code=200 if ok else 400)

    async def prune_traces(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        try:
            raw = await request.body()
            req = PruneTracesRequest.model_validate_json(raw) if raw else PruneTracesRequest()
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        deleted = await anyio.to_thread.run_sync(eng.store.prune_traces, req.older_than_days, req.keep_min)
        return _attach_cookie(JSONResponse({"status": "pruned", "deleted_traces": deleted, "older_than_days": req.older_than_days}), new_sid)

    async def export_traces(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        fmt = request.query_params.get("format", "jsonl").lower()
        if fmt not in ("jsonl", "csv"):
            return JSONResponse({"detail": "format must be 'jsonl' or 'csv'"}, status_code=400)
        try:
            limit = max(1, min(5000, int(request.query_params.get("limit", "1000"))))
        except ValueError:
            limit = 1000
        wf_id = request.query_params.get("workflow_id") or None

        def _build_export():
            traces = eng.store.get_traces(workflow_id=wf_id, limit=limit)
            if fmt == "csv":
                buf = io.StringIO()
                fields = [
                    "id", "timestamp", "workflow_id", "served_by", "routed_skill_id",
                    "confidence", "latency_ms", "frontier_cost_usd", "actual_cost_usd",
                    "user_input", "specialist_output", "frontier_output",
                ]
                writer = csv.DictWriter(buf, fieldnames=fields)
                writer.writeheader()
                def _csv_safe(v: Any) -> Any:
                    if isinstance(v, str) and v and v[0] in ("=", "+", "-", "@", "\t", "\r"):
                        return "'" + v
                    return v

                for t in traces:
                    d = t.to_dict()
                    writer.writerow({k: _csv_safe(d.get(k, "")) for k in fields})
                return buf.getvalue().encode("utf-8"), "text/csv; charset=utf-8", "hotpath_traces.csv"
            lines = [json.dumps(t.to_dict()) for t in traces]
            return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"), "application/x-ndjson; charset=utf-8", "hotpath_traces.jsonl"

        data, mime, fname = await anyio.to_thread.run_sync(_build_export)
        return _attach_cookie(
            Response(
                content=data,
                media_type=mime,
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            ),
            new_sid,
        )

    async def export_skill(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        sid = request.path_params["skill_id"]
        try:
            payload, fname = await anyio.to_thread.run_sync(eng.export_skill_bundle, sid)
            return _attach_cookie(
                Response(
                    content=payload,
                    media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                ),
                new_sid,
            )
        except KeyError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def import_skill(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        raw = await request.body()
        if not raw:
            return JSONResponse({"detail": "Empty upload body"}, status_code=400)
        try:
            res = await anyio.to_thread.run_sync(eng.import_skill_bundle, raw)
            return _attach_cookie(JSONResponse(res), new_sid)
        except (ValueError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def demo_stream_batch(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        if not engine.config.allow_demo_endpoints:
            return JSONResponse({"detail": "Demo endpoints disabled (HOTPATH_DEMO_MODE=0)"}, status_code=403)
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)
        seed = int(time.time() * 1000) % 100_000
        rng = random.Random(seed)
        keys = list(WORKLOADS.keys())
        served_spec = 0
        escalated = 0
        for i in range(20):
            if i % 6 == 5:
                wk = "freight_router"
                spec = WORKLOADS[wk]
                prompt_text = rng.choice(OOD_EDGE_CASES)
                mock_out = None
            else:
                wk = keys[i % len(keys)]
                spec = WORKLOADS[wk]
                xs, ys = generate_dataset(wk, n_per_class=1, seed=seed + i, split="eval")
                pick = rng.randrange(len(xs))
                prompt_text = xs[pick]
                mock_out = ys[pick]
            res = await eng.handle_chat_completion_async(
                ChatCompletionRequest(
                    model=spec.frontier_model,
                    messages=[
                        ChatMessage(role="system", content=spec.system_prompt),
                        ChatMessage(role="user", content=prompt_text),
                    ],
                    hotpath_workflow=wk,
                    hotpath_mock_frontier_output=mock_out,
                    hotpath_mock_frontier_ms=spec.frontier_avg_ms,
                )
            )
            if str(res["hotpath"]["served_by"]).startswith("skill:"):
                served_spec += 1
            else:
                escalated += 1
        return _attach_cookie(
            JSONResponse(
                {
                    "status": "streamed",
                    "calls_sent": 20,
                    "specialist_hits": served_spec,
                    "escalations": escalated,
                    "summary": await anyio.to_thread.run_sync(eng.store.summary_metrics),
                }
            ),
            new_sid,
        )

    async def demo_reset(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        if not engine.config.allow_demo_endpoints:
            return JSONResponse({"detail": "Demo endpoints disabled (HOTPATH_DEMO_MODE=0)"}, status_code=403)
        eng, new_sid = await anyio.to_thread.run_sync(_get_engine, request)

        def _reset():
            eng.store.clear_all(artifacts_dir=eng.config.artifacts_dir)
            eng.bouncer = ContinualBouncer(eng.config)
            eng._last_shadow_reports.clear()

        await anyio.to_thread.run_sync(_reset)
        return _attach_cookie(JSONResponse({"status": "reset"}), new_sid)

    async def audit_sample(request: Request):
        key = request.path_params["key"]
        if key == "banking77_real":
            sample_path = Path(__file__).parent / "data" / "banking77_real_sample.jsonl"
            if not sample_path.exists():
                return JSONResponse({"detail": "Bundled Banking77 sample not found"}, status_code=404)
            content = sample_path.read_text(encoding="utf-8").strip()
            rows = len([ln for ln in content.splitlines() if ln.strip()])
            return JSONResponse(
                {
                    "key": "banking77_real",
                    "name": "Real Human Banking77 (10 Fintech Intents)",
                    "rows": rows,
                    "content": content,
                }
            )
        if key not in WORKLOADS:
            return JSONResponse({"detail": f"Unknown sample workload: {key}"}, status_code=404)
        spec = WORKLOADS[key]
        xs, ys = generate_dataset(key, n_per_class=28, seed=77, inject_duplicate_ratio=0.40)
        lines = [json.dumps({"input": x, "output": y}) for x, y in zip(xs, ys)]
        return JSONResponse({"key": key, "name": spec.name, "rows": len(lines), "content": "\n".join(lines)})

    async def audit_run(request: Request):
        denied = _require_admin(request)
        if denied:
            return denied
        try:
            body = await _read_json_bounded(request)
            req = BrowserAuditRequest.model_validate(body)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

        def _execute_audit():
            inputs, outputs, detected_fmt = parse_audit_logs(req.content, fmt=req.format, max_rows=4000)
            if len(inputs) < 20:
                raise ValueError(
                    f"Need at least 20 valid (input, output) rows to run a Shadow Audit (found {len(inputs)})."
                )

            tr_x, tr_y, ev_x, ev_y = deduplicated_stratified_split(inputs, outputs, train_ratio=0.75, seed=42)
            if len(tr_x) < 6 or len(ev_x) < 4:
                raise ValueError("Need at least 10 unique inputs across >= 2 classes for a zero-leakage holdout split.")

            with tempfile.TemporaryDirectory() as td:
                audit_cfg = HotpathConfig(data_dir=Path(td), confidence_threshold=0.78, min_ood_cosine=0.20)
                comp = SkillCompiler(audit_cfg)
                skill, rec, div = comp.compile_from_pairs(
                    workflow_id="wf_browser_audit",
                    name=req.name,
                    inputs=tr_x,
                    outputs=tr_y,
                    avg_frontier_ms=req.frontier_ms,
                )
                ev = ShadowEvaluator(audit_cfg)
                rep = ev.evaluate_batch(skill, ev_x, ev_y, frontier_avg_ms=req.frontier_ms)

                offload_rate = rep.confident_samples / max(rep.samples_evaluated, 1)
                frontier_monthly = (req.monthly_calls / 100_000.0) * req.cost_per_100k
                hotpath_monthly = frontier_monthly * (1.0 - offload_rate) + (frontier_monthly * offload_rate * 0.03)
                savings_monthly = max(0.0, frontier_monthly - hotpath_monthly)
                html_report = render_shadow_audit_html(
                    workflow_name=req.name,
                    rec=rec,
                    div=div,
                    shadow=rep,
                    monthly_calls=req.monthly_calls,
                    frontier_monthly_usd=frontier_monthly,
                    hotpath_monthly_usd=hotpath_monthly,
                    frontier_ms=req.frontier_ms,
                )
                return {
                    "workflow_name": req.name,
                    "detected_format": detected_fmt,
                    "rows_parsed": len(inputs),
                    "diversity": div.to_dict(),
                    "shadow": rep.to_dict(),
                    "cartridge_size_kb": rec.artifact_size_kb,
                    "labels_count": len(rec.labels),
                    "offload_rate_pct": round(offload_rate * 100.0, 2),
                    "frontier_monthly_usd": round(frontier_monthly, 2),
                    "hotpath_monthly_usd": round(hotpath_monthly, 2),
                    "monthly_savings_usd": round(savings_monthly, 2),
                    "annual_savings_usd": round(savings_monthly * 12.0, 2),
                    "savings_pct": round((savings_monthly / max(frontier_monthly, 1e-6)) * 100.0, 2),
                    "html_report": html_report,
                }

        try:
            async with audit_sem:
                result = await anyio.to_thread.run_sync(_execute_audit)
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    routes: List[Any] = [
        Route("/", root, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/openapi.json", openapi_spec, methods=["GET"]),
        Route("/metrics", metrics, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/messages", anthropic_messages, methods=["POST"]),
        Route("/api/dashboard", dashboard, methods=["GET"]),
        Route("/api/alerts/test", test_alert_webhook, methods=["POST"]),
        Route("/api/traces/prune", prune_traces, methods=["POST"]),
        Route("/api/traces/export", export_traces, methods=["GET"]),
        Route("/api/compile/{workflow_id}", compile_wf, methods=["POST"]),
        Route("/api/skills/{skill_id}/shadow", shadow_eval, methods=["POST"]),
        Route("/api/skills/{skill_id}/report", get_shadow_report, methods=["GET"]),
        Route("/api/skills/{skill_id}/status", set_status, methods=["POST"]),
        Route("/api/skills/{skill_id}/config", update_guardrails, methods=["POST"]),
        Route("/api/skills/{skill_id}/versions", list_versions, methods=["GET"]),
        Route("/api/skills/{skill_id}/rollback", rollback_version, methods=["POST"]),
        Route("/api/skills/{skill_id}/export", export_skill, methods=["GET"]),
        Route("/api/skills/import", import_skill, methods=["POST"]),
        Route("/api/playground", playground, methods=["POST"]),
        Route("/api/audit/sample/{key}", audit_sample, methods=["GET"]),
        Route("/api/audit/run", audit_run, methods=["POST"]),
        Route("/api/demo/drift", simulate_drift, methods=["POST"]),
        Route("/api/demo/bootstrap", demo_bootstrap, methods=["POST"]),
        Route("/api/demo/stream-batch", demo_stream_batch, methods=["POST"]),
        Route("/api/demo/reset", demo_reset, methods=["POST"]),
    ]
    if web_dir.exists():
        routes.append(Mount("/static", app=StaticFiles(directory=str(web_dir)), name="static"))

    frame_opt = os.environ.get("HOTPATH_FRAME_OPTIONS", "DENY").strip()

    class SecurityHeadersMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            response = await call_next(request)
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            if frame_opt and frame_opt.upper() != "NONE":
                response.headers.setdefault("X-Frame-Options", frame_opt)
            response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
            response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            return response

    middleware: List[Middleware] = [Middleware(SecurityHeadersMiddleware)]
    cors_raw = os.environ.get("HOTPATH_CORS_ORIGINS", "").strip()
    if cors_raw:
        origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
        if origins:
            middleware.append(
                Middleware(
                    CORSMiddleware,
                    allow_origins=origins,
                    allow_credentials=False,
                    allow_methods=["GET", "POST", "OPTIONS"],
                    allow_headers=[
                        "Authorization",
                        "Content-Type",
                        "X-API-Key",
                        "Anthropic-Version",
                        "X-Hotpath-Workflow",
                        "X-Hotpath-Admin",
                    ],
                    expose_headers=[
                        "X-Hotpath-Served-By",
                        "X-Hotpath-Latency-Ms",
                        "X-Hotpath-Saved-Usd",
                        "X-Hotpath-Confidence",
                        "X-Hotpath-Drift-Detected",
                    ],
                )
            )

    app = Starlette(routes=routes, lifespan=lifespan, middleware=middleware)
    app.state.engine = engine
    return app
