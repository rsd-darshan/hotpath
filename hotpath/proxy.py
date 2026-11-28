"""Drop-in OpenAI & Anthropic-compatible ASGI proxy server (Starlette) + Hotpath Control Plane."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .audit_html import render_shadow_audit_html
from .compiler import CompiledSkill, SkillCompiler
from .config import HotpathConfig
from .detector import HotpathDetector
from .drift import DriftDetector, hash_prompt, hash_schema
from .extractor import StructuredOutputAssembler
from .router import ContinualBouncer
from .shadow import ShadowEvaluator
from .store import TraceRecord, TraceStore, compute_workflow_signature
from .workloads import OOD_EDGE_CASES, WORKLOADS, generate_dataset


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "gpt-4o"
    messages: List[ChatMessage]
    temperature: float = 0.0
    max_tokens: Optional[int] = 128
    stream: bool = False
    response_format: Optional[Dict[str, Any]] = None
    hotpath_workflow: Optional[str] = None
    hotpath_required_fields: Optional[List[str]] = None
    hotpath_mock_frontier_output: Optional[str] = None
    hotpath_mock_frontier_ms: Optional[float] = None


class AnthropicMessageRequest(BaseModel):
    model: str = "claude-sonnet"
    system: Optional[str] = ""
    messages: List[ChatMessage]
    max_tokens: int = 128
    temperature: float = 0.0
    hotpath_workflow: Optional[str] = None
    hotpath_mock_frontier_output: Optional[str] = None
    hotpath_mock_frontier_ms: Optional[float] = None


class CompileRequest(BaseModel):
    name: Optional[str] = None


class StatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(shadow|live|paused|stale)$")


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


class HotpathEngine:
    """Orchestrates trace capture, drift invalidation, compilation, continual routing, JSON extraction, and shadow eval."""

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

    def _call_frontier(
        self,
        req: ChatCompletionRequest,
        system_prompt: str,
        user_input: str,
    ) -> tuple[str, float, int, int]:
        if req.hotpath_mock_frontier_output is not None:
            sim_ms = float(req.hotpath_mock_frontier_ms or 780.0)
            p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 380
            c_tok = self._estimate_tokens(req.hotpath_mock_frontier_output) + 8
            return req.hotpath_mock_frontier_output, sim_ms, p_tok, c_tok

        api_key = self.config.upstream_api_key or os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            t0 = time.perf_counter()
            url = self.config.upstream_base_url.rstrip("/") + "/chat/completions"
            payload: Dict[str, Any] = {
                "model": req.model,
                "messages": [m.model_dump() for m in req.messages],
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if req.response_format:
                payload["response_format"] = req.response_format
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json=payload, headers={"Authorization": f"Bearer {api_key}"})
                resp.raise_for_status()
                data = resp.json()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", self._estimate_tokens(system_prompt + user_input)))
            c_tok = int(usage.get("completion_tokens", self._estimate_tokens(out)))
            return out, round(elapsed_ms, 2), p_tok, c_tok

        p_tok = self._estimate_tokens(system_prompt) + self._estimate_tokens(user_input) + 420
        c_tok = 42
        fallback_reply = (
            f"[Frontier {req.model} Escalation Response] Handled complex, schema-incomplete, or drifted "
            f"request directly on frontier model so the specialist never guesses."
        )
        return fallback_reply, 820.0, p_tok, c_tok

    def handle_chat_completion(self, req: ChatCompletionRequest) -> Dict[str, Any]:
        sys_parts = [m.content for m in req.messages if m.role == "system"]
        usr_parts = [m.content for m in req.messages if m.role == "user"]
        system_prompt = "\n".join(sys_parts).strip()
        user_input = "\n".join(usr_parts).strip()
        if not user_input:
            raise ValueError("Request must include at least one user message")

        wf_id = compute_workflow_signature(system_prompt, req.hotpath_workflow or "")
        all_skills = {s.skill_id: s for s in self.store.list_skills()}
        wf_skill = self.store.get_skill_by_workflow(wf_id)

        # 0. Prompt / JSON-Schema Drift Auto-Invalidation Gate
        drift_triggered = False
        drift_reason = None
        if wf_skill is not None and wf_skill.status in ("live", "shadow"):
            ev = self.drift.check(
                skill_id=wf_skill.skill_id,
                workflow_key=req.hotpath_workflow or wf_id,
                compiled_prompt_hash=wf_skill.prompt_hash,
                compiled_schema_hash=wf_skill.schema_hash,
                incoming_system_prompt=system_prompt,
                incoming_schema=req.response_format,
            )
            if ev is not None:
                drift_triggered = True
                drift_reason = f"Prompt/schema drift detected ({ev.reason}) — cartridge invalidated to STALE"
                self.store.update_skill_status(wf_skill.skill_id, "stale")
                self.store.add_drift_event(ev)
                wf_skill.status = "stale"
                all_skills[wf_skill.skill_id].status = "stale"

        live_skill_ids = {sid for sid, s in all_skills.items() if s.status == "live"}
        frontier_pricing = self.config.price_for(req.model)
        spec_pricing = self.config.price_for("hotpath-specialist")

        wf_locked_to_nonlive = wf_skill is not None and wf_skill.status in ("shadow", "paused", "stale")
        escalated = False
        esc_decision = None
        schema_escalation_reason = None

        # 1. Try routing to a LIVE specialist cartridge
        if live_skill_ids and not wf_locked_to_nonlive and not drift_triggered:
            decision = self.bouncer.route(
                system_prompt=system_prompt,
                user_input=user_input,
                workflow_id=wf_id if wf_id in self.bouncer.workflow_to_skill else None,
                allowed_skill_ids=live_skill_ids,
            )
            if decision.action == "serve_specialist" and decision.output is not None and decision.skill_id:
                final_output = decision.output
                json_valid = True
                extracted_payload = None

                # If JSON response_format or required fields requested, run strict structured extraction
                wants_json = (
                    (req.response_format and req.response_format.get("type") in ("json_object", "json_schema"))
                    or bool(req.hotpath_required_fields)
                )
                if wants_json:
                    ext = self.assembler.assemble(
                        queue_label=decision.output,
                        confidence=decision.specialist_confidence,
                        user_input=user_input,
                        required_fields=req.hotpath_required_fields,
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
                            frontier_model=req.model,
                            frontier_output="",
                            served_by=f"skill:{decision.skill_id}",
                            routed_skill_id=decision.skill_id,
                            confidence=decision.specialist_confidence,
                            latency_ms=decision.latency_ms,
                            frontier_cost_usd=f_cost,
                            actual_cost_usd=a_cost,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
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
                    return self._format_openai_response(
                        content=final_output,
                        model=f"hotpath/{decision.skill_id}",
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        hotpath_meta=meta,
                    )
            else:
                escalated = decision.action == "escalate_to_frontier"
                esc_decision = decision

        # 2. Call Frontier (normal recording, shadow mode, drift fallback, or safe OOD/schema escalation)
        f_out, f_ms, p_tok, c_tok = self._call_frontier(req, system_prompt, user_input)
        f_cost = frontier_pricing.estimate_usd(p_tok, c_tok)

        # 3. Shadow evaluation if workflow skill is currently in SHADOW mode
        shadow_sid = None
        shadow_out = None
        shadow_agreed = None
        if wf_skill and wf_skill.status == "shadow" and wf_skill.skill_id in self.bouncer.skills:
            s_model = self.bouncer.skills[wf_skill.skill_id]
            s_pred = s_model.predict(
                user_input=user_input,
                confidence_threshold=self.config.confidence_threshold,
                max_normalized_entropy=self.config.max_normalized_entropy,
                min_ood_cosine=self.config.min_ood_cosine,
            )
            shadow_sid = wf_skill.skill_id
            shadow_out = s_pred.output
            shadow_agreed = s_pred.output.strip().lower() == f_out.strip().lower()
            self.store.record_shadow_observation(
                skill_id=shadow_sid,
                agreed=shadow_agreed if s_pred.in_distribution else True,
                specialist_ms=s_pred.latency_ms,
                frontier_ms=f_ms,
            )

        if drift_triggered:
            served_by = "drift_fallback"
            reason = drift_reason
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
                frontier_model=req.model,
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
            )
        )
        return self._format_openai_response(
            content=f_out,
            model=req.model,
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

    def handle_anthropic_message(self, req: AnthropicMessageRequest) -> Dict[str, Any]:
        """Anthropic `/v1/messages` compatibility adapter."""
        msgs: List[ChatMessage] = []
        if req.system:
            msgs.append(ChatMessage(role="system", content=req.system))
        msgs.extend(req.messages)
        oai_res = self.handle_chat_completion(
            ChatCompletionRequest(
                model=req.model,
                messages=msgs,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                hotpath_workflow=req.hotpath_workflow,
                hotpath_mock_frontier_output=req.hotpath_mock_frontier_output,
                hotpath_mock_frontier_ms=req.hotpath_mock_frontier_ms,
            )
        )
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
        compiled, rec, div_report = self.compiler.compile_workflow_from_store(workflow_id, name=friendly)
        traces = self.store.get_traces(workflow_id=workflow_id, limit=200, frontier_only=True)
        sys_prompt = traces[0].system_prompt if traces else friendly
        rec.prompt_hash = hash_prompt(sys_prompt)
        rec.schema_hash = hash_schema(schema)
        self.store.upsert_skill(rec)
        self.store.resolve_drift_for_skill(rec.skill_id)
        self.bouncer.register_skill(compiled, sys_prompt, [t.user_input for t in traces[:60]])
        return {"skill": rec.to_dict(), "diversity": div_report.to_dict()}

    def run_shadow_test(self, skill_id: str, auto_promote: bool = False) -> Dict[str, Any]:
        rec = self.store.get_skill(skill_id)
        if not rec or skill_id not in self.bouncer.skills:
            raise KeyError(f"Skill {skill_id} not found")
        traces = self.store.get_traces(workflow_id=rec.workflow_id, limit=120, frontier_only=True)
        if len(traces) < 10:
            raise ValueError("Need at least 10 frontier traces for shadow test")
        slice_traces = traces[: min(48, len(traces))]
        report = self.shadow.evaluate_batch(
            skill=self.bouncer.skills[skill_id],
            inputs=[t.user_input for t in slice_traces],
            frontier_outputs=[t.frontier_output for t in slice_traces],
            frontier_avg_ms=rec.avg_frontier_ms or 800.0,
            auto_promote=auto_promote,
        )
        return report.to_dict()

    def bootstrap_live_demo(self) -> Dict[str, Any]:
        """Populate 3 enterprise workflows, compile & shadow-test, and stream live traffic + OOD prompts."""
        self.store.clear_all()
        self.bouncer = ContinualBouncer(self.config)

        compiled_summary = []
        for idx, (wk_key, spec) in enumerate(WORKLOADS.items()):
            wf_id = compute_workflow_signature(spec.system_prompt, wk_key)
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
                    )
                )

            res = self.compile_workflow(wf_id, name=spec.name)
            sid = res["skill"]["skill_id"]

            val_x, val_y = generate_dataset(wk_key, n_per_class=8, seed=900 + idx, split="eval")
            shadow_rep = self.shadow.evaluate_batch(
                skill=self.bouncer.skills[sid],
                inputs=val_x,
                frontier_outputs=val_y,
                frontier_avg_ms=spec.frontier_avg_ms,
                auto_promote=True,
            )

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
    engine = HotpathEngine(config=config)
    web_dir = Path(__file__).parent / "web"

    async def root(_request: Request):
        index = web_dir / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return HTMLResponse("<h1>Hotpath Proxy Running</h1>")

    async def health(_request: Request):
        return JSONResponse({"status": "ok", "skills_loaded": len(engine.bouncer.skills), "version": "0.3.0"})

    async def chat_completions(request: Request):
        try:
            body = await request.json()
            req = ChatCompletionRequest.model_validate(body)
            res = engine.handle_chat_completion(req)
            if req.stream:
                return StreamingResponse(_sse_stream(res), media_type="text/event-stream")
            return JSONResponse(res)
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def anthropic_messages(request: Request):
        try:
            body = await request.json()
            req = AnthropicMessageRequest.model_validate(body)
            return JSONResponse(engine.handle_anthropic_message(req))
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def dashboard(_request: Request):
        return JSONResponse(
            {
                "summary": engine.store.summary_metrics(),
                "hotpaths": [h.to_dict() for h in engine.detector.detect()],
                "skills": [s.to_dict() for s in engine.store.list_skills()],
                "drift_events": [e.to_dict() for e in engine.store.list_drift_events(limit=10)],
                "recent_traces": [t.to_dict() for t in engine.store.get_traces(limit=30)],
            }
        )

    async def compile_wf(request: Request):
        wf_id = request.path_params["workflow_id"]
        name = None
        try:
            raw = await request.body()
            if raw:
                req = CompileRequest.model_validate_json(raw)
                name = req.name
            return JSONResponse(engine.compile_workflow(wf_id, name=name))
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def shadow_eval(request: Request):
        sid = request.path_params["skill_id"]
        auto_promote = request.query_params.get("auto_promote", "false").lower() == "true"
        try:
            return JSONResponse(engine.run_shadow_test(sid, auto_promote=auto_promote))
        except KeyError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    async def set_status(request: Request):
        sid = request.path_params["skill_id"]
        try:
            req = StatusUpdateRequest.model_validate(await request.json())
        except ValidationError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        ok = engine.store.update_skill_status(sid, req.status)
        if not ok:
            return JSONResponse({"detail": f"Skill {sid} not found"}, status_code=404)
        return JSONResponse({"skill_id": sid, "status": req.status})

    async def playground(request: Request):
        try:
            req = PlaygroundRequest.model_validate(await request.json())
        except ValidationError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        all_skills = engine.store.list_skills()
        allowed = {s.skill_id for s in all_skills if s.status in ("live", "shadow")}
        decision = engine.bouncer.route(
            system_prompt=req.system_prompt,
            user_input=req.user_input,
            workflow_id=req.workflow_id,
            allowed_skill_ids=allowed if allowed else None,
        )
        out = decision.to_dict()
        if req.json_mode and decision.action == "serve_specialist" and decision.output:
            ext = engine.assembler.assemble(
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
        return JSONResponse(out)

    async def simulate_drift(_request: Request):
        """Demo helper: simulate a developer editing the Freight system prompt to prove auto-invalidation."""
        frt = WORKLOADS["freight_router"]
        edited_prompt = frt.system_prompt + " Also classify customs brokerage holds as CUSTOMS_HOLD."
        res = engine.handle_chat_completion(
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
        return JSONResponse(res)

    async def demo_bootstrap(_request: Request):
        return JSONResponse(engine.bootstrap_live_demo())

    async def demo_reset(_request: Request):
        engine.store.clear_all()
        engine.bouncer = ContinualBouncer(engine.config)
        return JSONResponse({"status": "reset"})

    async def audit_sample(request: Request):
        key = request.path_params["key"]
        if key not in WORKLOADS:
            return JSONResponse({"detail": f"Unknown sample workload: {key}"}, status_code=404)
        spec = WORKLOADS[key]
        xs, ys = generate_dataset(key, n_per_class=28, seed=77, inject_duplicate_ratio=0.40)
        lines = [json.dumps({"input": x, "output": y}) for x, y in zip(xs, ys)]
        return JSONResponse({"key": key, "name": spec.name, "rows": len(lines), "content": "\n".join(lines)})

    async def audit_run(request: Request):
        try:
            req = BrowserAuditRequest.model_validate(await request.json())
        except ValidationError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

        if len(req.content.encode("utf-8")) > 4_000_000:
            return JSONResponse({"detail": "Payload exceeds 4 MB browser limit"}, status_code=413)

        inputs: List[str] = []
        outputs: List[str] = []
        try:
            if req.format == "csv":
                reader = csv.DictReader(io.StringIO(req.content))
                for row in reader:
                    inp = row.get("input") or row.get("text") or row.get("prompt") or ""
                    out = row.get("output") or row.get("label") or row.get("response") or ""
                    if inp.strip() and out.strip():
                        inputs.append(inp.strip())
                        outputs.append(out.strip())
            else:
                for line in req.content.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    inp = str(row.get("input") or row.get("text") or row.get("prompt") or "").strip()
                    out = str(row.get("output") or row.get("label") or row.get("response") or "").strip()
                    if inp and out:
                        inputs.append(inp)
                        outputs.append(out)
        except Exception as exc:
            return JSONResponse({"detail": f"Could not parse {req.format.upper()}: {exc}"}, status_code=400)

        inputs = inputs[:4000]
        outputs = outputs[:4000]
        if len(inputs) < 20:
            return JSONResponse(
                {"detail": f"Need at least 20 valid (input, output) rows to run a Shadow Audit (found {len(inputs)})."},
                status_code=400,
            )

        split = int(len(inputs) * 0.75)
        tr_x, tr_y = inputs[:split], outputs[:split]
        ev_x, ev_y = inputs[split:], outputs[split:]

        try:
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
                return JSONResponse(
                    {
                        "workflow_name": req.name,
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
                )
        except ValueError as exc:
            return JSONResponse({"detail": str(exc)}, status_code=400)

    routes: List[Any] = [
        Route("/", root, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/messages", anthropic_messages, methods=["POST"]),
        Route("/api/dashboard", dashboard, methods=["GET"]),
        Route("/api/compile/{workflow_id}", compile_wf, methods=["POST"]),
        Route("/api/skills/{skill_id}/shadow", shadow_eval, methods=["POST"]),
        Route("/api/skills/{skill_id}/status", set_status, methods=["POST"]),
        Route("/api/playground", playground, methods=["POST"]),
        Route("/api/audit/sample/{key}", audit_sample, methods=["GET"]),
        Route("/api/audit/run", audit_run, methods=["POST"]),
        Route("/api/demo/drift", simulate_drift, methods=["POST"]),
        Route("/api/demo/bootstrap", demo_bootstrap, methods=["POST"]),
        Route("/api/demo/reset", demo_reset, methods=["POST"]),
    ]
    if web_dir.exists():
        routes.append(Mount("/static", app=StaticFiles(directory=str(web_dir)), name="static"))

    app = Starlette(routes=routes)
    app.state.engine = engine
    return app
