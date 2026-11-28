"""Universal log parser for Hotpath Shadow Audits (Browser Studio & CLI).

Auto-detects and extracts (input, output) pairs from:
1. Simple JSONL / CSV: `{"input": "...", "output": "..."}` (or `text`/`prompt`, `label`/`response`)
2. OpenAI Fine-Tuning / Chat JSONL: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
3. OpenAI Request/Response Logs: `{"request": {"messages": [...]}, "response": {"choices": [{"message": {"content": "..."}}]}}`
4. LangSmith / Helicone Trace Exports: `{"inputs": {...}, "outputs": {...}}`
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Tuple


def _flatten_content(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    if isinstance(val, dict):
        for k in ("content", "text", "input", "output", "message", "label", "response", "value"):
            if k in val and val[k]:
                return _flatten_content(val[k])
        return json.dumps(val, ensure_ascii=False)
    return str(val).strip()


def _extract_from_json_row(row: Dict[str, Any]) -> Tuple[str, str]:
    # Format 1: Direct input/output keys
    inp = _flatten_content(row.get("input") or row.get("text") or row.get("prompt") or row.get("query"))
    out = _flatten_content(row.get("output") or row.get("label") or row.get("completion") or row.get("target"))
    if not out and isinstance(row.get("response"), str):
        out = row["response"].strip()
    if inp and out:
        return inp, out

    # Format 2: OpenAI Fine-Tuning / Chat `messages` array
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        u_parts = [_flatten_content(m.get("content")) for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        a_parts = [_flatten_content(m.get("content")) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        u_txt = "\n".join(p for p in u_parts if p).strip()
        a_txt = "\n".join(p for p in a_parts if p).strip()
        if u_txt and a_txt:
            return u_txt, a_txt
        if u_txt and out:
            return u_txt, out

    # Format 3: OpenAI / Helicone `request` + `response` envelope
    req_obj = row.get("request")
    resp_obj = row.get("response")
    if isinstance(req_obj, dict) and isinstance(resp_obj, dict):
        r_msgs = req_obj.get("messages") or []
        u_txt = "\n".join(
            _flatten_content(m.get("content"))
            for m in r_msgs
            if isinstance(m, dict) and m.get("role") == "user"
        ).strip()
        a_txt = ""
        choices = resp_obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            a_txt = _flatten_content(msg.get("content"))
        elif isinstance(resp_obj.get("content"), list):
            a_txt = _flatten_content(resp_obj.get("content"))
        if u_txt and a_txt:
            return u_txt, a_txt

    # Format 4: LangSmith `inputs` + `outputs` dicts
    if isinstance(row.get("inputs"), dict) and isinstance(row.get("outputs"), dict):
        u_txt = _flatten_content(row["inputs"])
        a_txt = _flatten_content(row["outputs"])
        if u_txt and a_txt:
            return u_txt, a_txt

    return "", ""


def parse_audit_logs(content: str, fmt: str = "jsonl", max_rows: int = 4000) -> Tuple[List[str], List[str], str]:
    """Parse JSONL or CSV audit logs into (inputs, outputs, detected_format_label)."""
    inputs: List[str] = []
    outputs: List[str] = []

    if fmt.lower() == "csv":
        reader = csv.DictReader(io.StringIO(content))
        for row in reader:
            inp = (row.get("input") or row.get("text") or row.get("prompt") or row.get("query") or "").strip()
            out = (row.get("output") or row.get("label") or row.get("response") or row.get("completion") or "").strip()
            if inp and out:
                inputs.append(inp)
                outputs.append(out)
                if len(inputs) >= max_rows:
                    break
        return inputs, outputs, "csv"

    detected = "jsonl"
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            continue
        if "messages" in row:
            detected = "openai_chat_jsonl"
        elif "request" in row and "response" in row:
            detected = "openai_proxy_jsonl"
        elif "inputs" in row and "outputs" in row:
            detected = "langsmith_jsonl"
        inp, out = _extract_from_json_row(row)
        if inp and out:
            inputs.append(inp)
            outputs.append(out)
            if len(inputs) >= max_rows:
                break
    return inputs, outputs, detected
