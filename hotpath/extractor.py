"""Hybrid structured JSON field extraction + strict schema validation with safe Frontier fallback.

Combines a compiled Hotpath specialist's routing/intent label with fast deterministic
entity extractors and strict JSON-schema checks. If any required field cannot be cleanly
extracted or fails schema validation, returns `valid=False` so the proxy escalates to Frontier.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


_ORDER_ID_RE = re.compile(r"(?:order|confirmation|package|parcel)\s*#?(\d{4,10})", re.IGNORECASE)
_LOAD_ID_RE = re.compile(r"(?:load|shipment|invoice|bill|mc|usdot)\s*#?(\d{4,10})", re.IGNORECASE)
_ANY_HASH_ID_RE = re.compile(r"#(\d{4,10})")
_DOLLAR_RE = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
_DAY_RE = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|yesterday)\b",
    re.IGNORECASE,
)
_INSURANCE_RE = re.compile(
    r"\b(delta dental|cigna|metlife|aetna|bluecross|blue cross|guardian|cdcp|canadian dental care plan)\b",
    re.IGNORECASE,
)
_CITY_RE = re.compile(
    r"\b(chicago|dallas|regina|toronto|austin|seattle|denver|atlanta|detroit|saskatoon|calgary|vancouver)\b",
    re.IGNORECASE,
)
_URGENCY_HIGH_RE = re.compile(
    r"\b(urgent|asap|emergency|immediately|severe pain|terrible pain|throbbing|bleeding|shattered|detained|suing)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractionResult:
    valid: bool
    payload: Dict[str, Any]
    json_text: str
    missing_required: List[str]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_entities(text: str) -> Dict[str, Any]:
    """Deterministically extract common operational fields from support/freight/voice text."""
    out: Dict[str, Any] = {}

    m_order = _ORDER_ID_RE.search(text)
    if m_order:
        out["order_id"] = m_order.group(1)

    m_load = _LOAD_ID_RE.search(text)
    if m_load:
        out["load_id"] = m_load.group(1)

    if "order_id" not in out and "load_id" not in out:
        m_any = _ANY_HASH_ID_RE.search(text)
        if m_any:
            out["reference_id"] = m_any.group(1)

    m_dollar = _DOLLAR_RE.search(text)
    if m_dollar:
        out["amount_usd"] = float(m_dollar.group(1).replace(",", ""))

    m_hrs = _HOURS_RE.search(text)
    if m_hrs:
        out["hours"] = float(m_hrs.group(1))

    m_day = _DAY_RE.search(text)
    if m_day:
        out["day_ref"] = m_day.group(1).capitalize()

    m_ins = _INSURANCE_RE.search(text)
    if m_ins:
        out["insurance_carrier"] = m_ins.group(1).title()

    m_city = _CITY_RE.search(text)
    if m_city:
        out["city"] = m_city.group(1).capitalize()

    m_email = _EMAIL_RE.search(text)
    if m_email:
        out["email"] = m_email.group(0)

    m_phone = _PHONE_RE.search(text)
    if m_phone:
        out["phone"] = m_phone.group(0)

    out["priority"] = "high" if _URGENCY_HIGH_RE.search(text) else "normal"
    return out


class StructuredOutputAssembler:
    """Assembles & strictly validates JSON output from (specialist label + extracted entities)."""

    def assemble(
        self,
        queue_label: str,
        confidence: float,
        user_input: str,
        required_fields: Optional[List[str]] = None,
    ) -> ExtractionResult:
        entities = extract_entities(user_input)
        payload: Dict[str, Any] = {
            "queue": queue_label,
            "confidence": round(float(confidence), 4),
            "priority": entities.pop("priority", "normal"),
            "entities": entities,
        }

        missing: List[str] = []
        if required_fields:
            for f in required_fields:
                if f in payload and payload[f] is not None:
                    continue
                if f in entities and entities[f] is not None:
                    payload[f] = entities[f]
                    continue
                missing.append(f)

        if missing:
            return ExtractionResult(
                valid=False,
                payload=payload,
                json_text="",
                missing_required=missing,
                reason=f"Missing required schema fields: {', '.join(missing)} — escalating to Frontier",
            )

        json_text = json.dumps(payload, separators=(",", ":"))
        return ExtractionResult(
            valid=True,
            payload=payload,
            json_text=json_text,
            missing_required=[],
            reason="Schema-validated JSON assembled by specialist + deterministic extractor",
        )
