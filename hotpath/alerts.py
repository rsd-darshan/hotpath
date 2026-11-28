"""SSRF-safe asynchronous Slack / generic JSON webhook dispatcher for Hotpath drift alerts."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

import httpx

from .drift import DriftEvent


def validate_webhook_url(url: str, allow_private: bool = False) -> Tuple[bool, str]:
    """Validate webhook URL against SSRF (blocks non-HTTPS and private/loopback/metadata IPs)."""
    raw = (url or "").strip()
    if not raw:
        return False, "Empty webhook URL"
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        return False, f"Unsupported scheme: {scheme}"
    if scheme == "http" and not allow_private:
        return False, "Webhook URL must use HTTPS"
    host = parsed.hostname
    if not host:
        return False, "Missing hostname"
    if allow_private:
        return True, "ok"

    # Reject literal private/loopback/link-local/metadata IPs and DNS results resolving to them
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        return False, f"Could not resolve webhook host {host}: {exc}"

    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"Invalid IP address resolved: {ip_str}"
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False, f"Blocked non-public webhook destination IP: {ip_str}"
    return True, "ok"


def build_drift_webhook_payload(ev: DriftEvent, skill_name: str) -> Dict[str, Any]:
    """Dual Slack (`text` + `blocks`) and generic JSON webhook payload."""
    summary = (
        f"[Hotpath Drift Guard] Cartridge '{skill_name}' ({ev.skill_id}) marked STALE "
        f"({ev.reason}). Traffic is routing safely to Frontier until recompiled."
    )
    return {
        "text": summary,
        "event": "hotpath.drift_detected",
        "skill_id": ev.skill_id,
        "skill_name": skill_name,
        "workflow_key": ev.workflow_key,
        "reason": ev.reason,
        "old_prompt_hash": ev.old_prompt_hash,
        "new_prompt_hash": ev.new_prompt_hash,
        "old_schema_hash": ev.old_schema_hash,
        "new_schema_hash": ev.new_schema_hash,
        "timestamp": ev.timestamp,
    }


async def send_drift_webhook_async(
    url: str,
    payload: Dict[str, Any],
    http_client: Optional[httpx.AsyncClient] = None,
    allow_private: bool = False,
) -> Tuple[bool, str]:
    """Dispatch webhook safely without raising into proxy request paths."""
    ok, reason = validate_webhook_url(url, allow_private=allow_private)
    if not ok:
        return False, reason
    client = http_client or httpx.AsyncClient(timeout=5.0)
    close_after = http_client is None
    try:
        resp = await client.post(url, json=payload, headers={"Content-Type": "application/json"})
        if 200 <= resp.status_code < 300:
            return True, f"HTTP {resp.status_code}"
        return False, f"Webhook returned HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)
    finally:
        if close_after:
            await client.aclose()
