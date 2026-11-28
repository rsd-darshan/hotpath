"""Drop-in LangChain / OpenAI-compatible agent integration example for Hotpath.

No custom wrappers required: pass `base_url="http://127.0.0.1:8000/v1"` to `ChatOpenAI`
(or `OpenAI`) and attach `X-Hotpath-Workflow` via `default_headers` for strict workflow
binding and automatic prompt-drift invalidation.
"""

from __future__ import annotations

import httpx
from openai import OpenAI


def build_hotpath_openai_client(workflow_name: str, api_key: str = "sk-demo") -> OpenAI:
    return OpenAI(
        base_url="http://127.0.0.1:8000/v1",
        api_key=api_key,
        default_headers={"X-Hotpath-Workflow": workflow_name},
        http_client=httpx.Client(timeout=15.0),
    )


def main() -> None:
    client = build_hotpath_openai_client("freight_router")
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a freight brokerage inbox router. Classify the carrier/shipper email into "
                    "exactly one queue: RATE_QUOTE_RFQ, BOL_POD_UPLOAD, DETENTION_CLAIM, "
                    "LOAD_TRACKING_CHECK, INVOICE_AP_AUDIT, or CARRIER_ONBOARDING. Return only the label."
                ),
            },
            {
                "role": "user",
                "content": "Driver waited 4.5 hours at Chicago dock on load #78312, requesting $225 detention pay.",
            },
        ],
        response_format={"type": "json_object"},
    )
    print("Model served by:", resp.model)
    print("Output:", resp.choices[0].message.content)


if __name__ == "__main__":
    main()
