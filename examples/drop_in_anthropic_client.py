"""1-line drop-in Anthropic SDK example pointing at Hotpath (/v1/messages)."""

from __future__ import annotations

import httpx


def main() -> None:
    resp = httpx.post(
        "http://127.0.0.1:8000/v1/messages",
        headers={
            "x-api-key": "your-anthropic-key",
            "anthropic-version": "2023-06-01",
            "x-hotpath-workflow": "freight_router",
        },
        json={
            "model": "claude-sonnet",
            "max_tokens": 128,
            "system": (
                "You are a freight brokerage inbox router. Classify the carrier/shipper email into "
                "exactly one queue: RATE_QUOTE_RFQ, BOL_POD_UPLOAD, DETENTION_CLAIM, "
                "LOAD_TRACKING_CHECK, INVOICE_AP_AUDIT, or CARRIER_ONBOARDING. Return only the label."
            ),
            "messages": [
                {
                    "role": "user",
                    "content": "Attached signed POD and Bill of Lading for load #55123 delivered clean.",
                }
            ],
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    print("Headers:", {k: v for k, v in resp.headers.items() if k.lower().startswith("x-hotpath")})
    print("Body:", resp.json())


if __name__ == "__main__":
    main()
