"""1-Line Drop-In OpenAI Client Example for Hotpath.

Start the proxy first:
    python -m hotpath.cli serve --demo --port 8000

Then run this script — your existing OpenAI code only changes `base_url`!
"""

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="hotpath-local-demo",
)

SYSTEM_PROMPT = (
    "You are a Shopify support router. Classify the customer message into exactly one "
    "action queue: WISMO_TRACKING, REFUND_REQUEST, DAMAGED_ITEM, ADDRESS_CHANGE, "
    "SUBSCRIPTION_CANCEL, or PROMO_CODE_ISSUE. Return only the queue label."
)

for msg in [
    "Where is my package for order #48192? Tracking hasn't updated since Monday.",
    "My bottle arrived shattered inside the box on order #99210.",
    "I am suing your company under maritime admiralty law in Panama.",
]:
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": msg},
        ],
    )
    print("INPUT :", msg)
    print("MODEL :", resp.model)
    print("OUTPUT:", resp.choices[0].message.content)
    print("-" * 60)
