"""Realistic multi-vertical agent workloads for benchmarking, testing, and live demos.

Covers Hotpath's 3 primary Seed/Series A enterprise targets:
1. E-Commerce Customer Support Triage (6 classes)
2. Freight & Logistics Broker Email Routing (6 classes)
3. Dental Clinic AI Voice Receptionist Turn Routing (6 classes)

Also provides tricky out-of-distribution (OOD) edge cases to verify safe Frontier fallback.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class WorkloadSpec:
    key: str
    name: str
    system_prompt: str
    frontier_model: str
    frontier_avg_ms: float
    prompt_tokens_avg: int
    completion_tokens_avg: int
    class_templates: Dict[str, List[str]]


WORKLOADS: Dict[str, WorkloadSpec] = {
    "support_triage": WorkloadSpec(
        key="support_triage",
        name="E-Commerce Support Triage",
        system_prompt=(
            "You are a Shopify support router. Classify the customer message into exactly one "
            "action queue: WISMO_TRACKING, REFUND_REQUEST, DAMAGED_ITEM, ADDRESS_CHANGE, "
            "SUBSCRIPTION_CANCEL, or PROMO_CODE_ISSUE. Return only the queue label."
        ),
        frontier_model="gpt-4o",
        frontier_avg_ms=790.0,
        prompt_tokens_avg=520,
        completion_tokens_avg=18,
        class_templates={
            "WISMO_TRACKING": [
                "Hey where is my package for order #{id}? Tracking hasn't moved since {day}.",
                "Can you check delivery status on #{id}? It still says label created.",
                "My order #{id} was supposed to arrive {day}, where is my shipment?",
                "Any tracking update for order #{id}? UPS link shows no scan yet.",
                "When will my box arrive? Ordered on {day}, confirmation #{id}.",
                "Still waiting on my parcel #{id}, can you tell me the ETA?",
                "Has order #{id} shipped out of your warehouse yet? Any carrier tracking scan?",
                "Tracking number for my shipment #{id} is stuck in transit in {city}, when is delivery?",
            ],
            "REFUND_REQUEST": [
                "I want a full refund for order #{id}, the {item} didn't fit at all.",
                "Please refund my card for #{id}, I already sent the {item} back on {day}.",
                "Can I return this {item} from order #{id} and get my money back?",
                "Requesting a refund on #{id}, I changed my mind about the {item}.",
                "How long until my refund posts to Visa for returned order #{id}?",
                "I'd like to send back the {item} from #{id} for a refund, not store credit.",
                "Returned my order #{id} last week, still haven't seen my refund posted to my card.",
                "Please process a return and full refund for the {item} on order #{id}.",
            ],
            "DAMAGED_ITEM": [
                "My {item} from order #{id} arrived completely shattered inside the box.",
                "The bottle leaked everywhere during shipping on #{id}, totally ruined and damaged.",
                "Just opened order #{id} and the {item} has a huge crack down the side.",
                "Received a defective broken {item} in package #{id}, need a replacement.",
                "Box was crushed by carrier and my {item} is dented and broken beyond use (#{id}).",
                "The zipper ripped immediately out of the bag on order #{id}, defective damaged item.",
                "Order #{id} arrived damaged and defective — cracked screen on the {item}.",
                "Glass jar arrived shattered and broken inside the box on order #{id}, need replacement.",
            ],
            "ADDRESS_CHANGE": [
                "Oops I put my old apartment address on order #{id}, please ship to {city} instead.",
                "Can we update the shipping address on #{id} before it leaves? Wrong zip code.",
                "I mistyped my street number on checkout for #{id}, need to fix shipping address.",
                "Please reroute order #{id} to my new office shipping address in {city}.",
                "Accidentally used my parents' address on #{id}, can you change delivery address?",
                "Need to correct apartment unit and shipping address on order #{id} before carrier picks it up.",
                "Can you edit the shipping street address on #{id}? Autofill put my old apartment.",
                "Moved last week and forgot to update my shipping address in {city} for order #{id}.",
            ],
            "SUBSCRIPTION_CANCEL": [
                "Please cancel my monthly auto-ship subscription immediately, I have too many bottles.",
                "How do I stop recurring billing? Cancel my VIP club membership before {day}.",
                "Turn off auto-renewal on my subscription account, I don't want another monthly box.",
                "Cancel my monthly subscription plan, stop recurring charges on my card every 30 days.",
                "I keep getting billed monthly for the refill subscription, please cancel my membership.",
                "Unsubscribe me from recurring deliveries and cancel the upcoming {day} auto-ship charge.",
                "Need to cancel my recurring monthly membership right now, stop auto-renewal.",
                "Please cancel my monthly auto-delivery subscription and stop recurring billing today.",
            ],
            "PROMO_CODE_ISSUE": [
                "My 20% off welcome coupon code didn't apply at checkout on order #{id}.",
                "The promo code SAVE20 says invalid even though the coupon expires {day}.",
                "I forgot to enter my discount promo code on #{id}, can you apply the coupon?",
                "Why isn't the Black Friday coupon code working in my checkout cart for the {item}?",
                "Got a referral discount promo code but checkout keeps rejecting the coupon.",
                "Can you retroactively apply promo code WELCOME15 discount to order #{id}?",
                "Newsletter discount promo code didn't apply 15% off at checkout on order #{id}.",
                "My birthday coupon promo code says invalid at checkout for the {item}.",
            ],
        },
    ),
    "freight_router": WorkloadSpec(
        key="freight_router",
        name="Freight Broker Email Router",
        system_prompt=(
            "You are a freight brokerage inbox router. Classify the carrier/shipper email into "
            "exactly one queue: RATE_QUOTE_RFQ, BOL_POD_UPLOAD, DETENTION_CLAIM, "
            "LOAD_TRACKING_CHECK, INVOICE_AP_AUDIT, or CARRIER_ONBOARDING. Return only the label."
        ),
        frontier_model="claude-sonnet",
        frontier_avg_ms=920.0,
        prompt_tokens_avg=680,
        completion_tokens_avg=20,
        class_templates={
            "RATE_QUOTE_RFQ": [
                "Need a spot rate quote for 53ft dry van from {city} to Chicago, 42,000 lbs pallets, pickup {day}.",
                "Can you quote LTL 6 pallets non-stackable picking up in {city} going to Dallas?",
                "RFQ: Reefer at 34F needed for {day} loading in {city}, 38k lbs produce, send all-in rate.",
                "Looking for flatbed pricing on steel coils from {city} to Detroit, ready {day}.",
                "Please send your best linehaul rate for FTL dry van load #{id} out of {city}.",
                "Shipper needs a quote for 12 pallets hazmat class 3 pickup {day} in {city}.",
                "What is your current spot rate on the {city} to Atlanta lane for 40,000 lbs?",
                "Requesting freight quote: 20 pallets food grade van needed {day} from {city}.",
            ],
            "BOL_POD_UPLOAD": [
                "Attached signed POD and Bill of Lading for load #{id}, delivered clean on {day}.",
                "Here is the stamped proof of delivery and BOL scan for shipment #{id}.",
                "Driver sent signed BOL pages for load #{id}, zero OS&D noted at receiver.",
                "Uploading signed delivery receipt and lumper receipt for load #{id}.",
                "Please find attached signed POD for load #{id} delivered in {city}.",
                "Clean BOL signed by warehouse receiver on {day} for load #{id} attached.",
                "Submitting final signed proof of delivery paperwork for load #{id}.",
                "Attached is the receiver-signed Bill of Lading for order #{id}.",
            ],
            "DETENTION_CLAIM": [
                "Driver checked in at 08:00 and wasn't unloaded until 13:30 on load #{id}, requesting 3.5 hrs detention.",
                "Need revised rate con adding $225 detention pay — truck waited 5 hours at {city} dock on #{id}.",
                "Submitting layover and detention claim for load #{id}, receiver delayed unloading until {day}.",
                "Our driver sat at shipper dock for 4 hours past appointment on #{id}, please approve detention.",
                "Requesting TONU and detention accessorial on load #{id} after warehouse cancelled dock slot.",
                "In/out times on signed BOL show 6 hours wait time at {city} receiver, need detention added to #{id}.",
                "Driver detained over 2 hours free time at pickup on {day} for load #{id}, send updated ratecon.",
                "Filing detention accessorial request for 3 hours delay on shipment #{id}.",
            ],
            "LOAD_TRACKING_CHECK": [
                "Quick check call on load #{id}: what is driver's current location and ETA to {city}?",
                "Is truck on schedule for the 14:00 delivery appointment in {city} on load #{id}?",
                "Shipper asking for live GPS update and ETA for load #{id} running through {city}.",
                "Has the driver arrived at pickup dock yet for load #{id}? Please confirm loaded.",
                "Can we get an updated transit ETA on load #{id}? MacroPoint link dropped near {city}.",
                "Checking status of load #{id} — did driver clear shipper and roll out on {day}?",
                "Need current miles out and expected arrival time for delivery #{id} in {city}.",
                "Dispatch check-in: please confirm driver is empty and on time for load #{id}.",
            ],
            "INVOICE_AP_AUDIT": [
                "Attached carrier invoice #{id} for $2,450 net 30, please confirm receipt for AP payment.",
                "Following up on past-due freight bill #{id}, factoring company shows balance unpaid since {day}.",
                "Short-pay dispute on invoice #{id}: rate con agreed $1,950 plus $150 lumper reimbursement.",
                "Remittance inquiry — when is ACH payment scheduled for carrier invoice #{id}?",
                "Submitting freight invoice and factoring NOA for load #{id}, total due $3,100.",
                "AP audit notice: invoice #{id} amount does not match signed rate confirmation linehaul.",
                "Please confirm quick-pay status on carrier invoice #{id} submitted on {day}.",
                "Accounts payable statement attached with open balance for freight bill #{id}.",
            ],
            "CARRIER_ONBOARDING": [
                "Here is our completed carrier packet, W-9, MC authority letter, and COI for setup.",
                "We would like to get set up as an approved carrier — MC #{id}, please send RMIS onboarding link.",
                "Attached updated Certificate of Insurance adding your brokerage as certificate holder.",
                "Sending signed broker-carrier agreement and ACH direct deposit form for MC #{id}.",
                "Our cargo insurance renewed on {day}, attached fresh COI to keep our carrier profile active.",
                "New carrier setup request: USDOT #{id}, 15 dry vans running {city} lanes, send packet.",
                "Please verify our MC authority and approve our carrier compliance packet attached.",
                "Updating banking instructions and W-9 form for carrier account MC #{id}.",
            ],
        },
    ),
    "voice_receptionist": WorkloadSpec(
        key="voice_receptionist",
        name="Dental Voice Receptionist Router",
        system_prompt=(
            "You are a dental clinic AI phone receptionist router. Classify the caller's live "
            "utterance into one action: BOOK_CLEANING, EMERGENCY_TOOTHACHE, INSURANCE_VERIFY, "
            "RESCHEDULE_CANCEL, BILLING_BALANCE, or HOURS_DIRECTIONS. Return only the label."
        ),
        frontier_model="gpt-4o",
        frontier_avg_ms=710.0,
        prompt_tokens_avg=460,
        completion_tokens_avg=16,
        class_templates={
            "BOOK_CLEANING": [
                "Hi, I'm a new patient and I'd like to book a routine cleaning and X-rays next {day}.",
                "Can I schedule my six-month hygiene checkup and cleaning with Dr. Patel on {day}?",
                "Looking to schedule a regular teeth cleaning appointment for me and my daughter.",
                "Do you have any morning openings on {day} for a standard dental exam and cleaning?",
                "I'm overdue for my routine teeth cleaning, what's your earliest hygiene slot?",
                "Want to book a new patient checkup and hygiene cleaning next week.",
                "Can we book my husband on the calendar for a regular teeth cleaning on {day}?",
                "Calling to schedule a routine dental hygiene cleaning and checkup exam.",
            ],
            "EMERGENCY_TOOTHACHE": [
                "I broke my front tooth eating lunch and I'm in terrible pain, need an emergency dentist today.",
                "My back molar is throbbing and my cheek is swollen, I need an emergency dentist right now.",
                "My crown just fell off and my tooth hurts super bad in severe pain whenever I breathe.",
                "Severe toothache pain kept me awake all night, do you have same-day emergency dentist slots?",
                "My kid fell off a bike and chipped a tooth, hurting badly and bleeding, emergency help please.",
                "I have an abscess swelling up on my gums and sharp tooth pain, need emergency care today.",
                "Lost a filling on {day} and the toothache pain is terrible, need emergency dentist today.",
                "Emergency dental toothache pain on my lower jaw, throbbing badly since this morning.",
            ],
            "INSURANCE_VERIFY": [
                "Hi, do you guys accept Delta Dental PPO insurance and are you in-network?",
                "Can you check if my Cigna dental insurance member ID #{id} covers a crown?",
                "I just switched employers to MetLife dental insurance, wanted to verify my coverage benefits.",
                "Does your clinic accept Aetna PPO dental insurance or Canadian Dental Care Plan coverage?",
                "Calling to give you my new dental insurance group ID #{id} so you can verify eligibility.",
                "How much does BlueCross dental insurance plan #{id} cover at your office?",
                "Just checking whether you accept Guardian PPO dental insurance and are in-network.",
                "Can someone verify my dental insurance coverage and eligibility under member ID #{id}?",
            ],
            "RESCHEDULE_CANCEL": [
                "Hey I'm stuck in traffic in {city} and need to reschedule my {day} appointment to next week.",
                "Something came up at work, can I cancel my 2 PM appointment on {day}?",
                "I need to reschedule my dental appointment from {day} to a Friday afternoon instead.",
                "Won't be able to make tomorrow's appointment, please reschedule it out two weeks.",
                "Can we reschedule my appointment from {day} morning to later next week?",
                "Calling to cancel my appointment on {day} — I caught the flu and need to rebook.",
                "Need to reschedule my {day} appointment time by a couple hours if anything is open.",
                "Please cancel my upcoming {day} appointment and help me reschedule next month.",
            ],
            "BILLING_BALANCE": [
                "I got a billing statement in the mail for $240 and wanted to pay my balance over the phone.",
                "Why was I billed $185 for my last visit? Calling about a balance charge on my statement.",
                "Calling about billing invoice #{id}, can I set up a payment plan for my remaining balance?",
                "Could you email me an itemized billing receipt for my HSA statement from {day}?",
                "I think there's a billing error on my balance statement for invoice account #{id}.",
                "Want to pay off my remaining copay billing balance with my card today.",
                "Got a billing text saying I owe a $95 balance on invoice #{id}, can you explain that charge?",
                "Need a copy of my paid billing statement and balance receipt from {day}.",
            ],
            "HOURS_DIRECTIONS": [
                "What are your office hours on {day} and are you open on Saturdays?",
                "Where is your clinic address located in {city} and is there parking in back?",
                "Just checking your clinic office hours for {day} before I drive over.",
                "Is your clinic entrance address near the pharmacy with free parking in {city}?",
                "What are your office hours past 5 PM on {day}, and what is your street address?",
                "Calling to confirm your clinic address, parking, and office hours in {city}.",
                "Are you open this holiday Monday or normal office hours starting Tuesday?",
                "What are your office hours today and where is your clinic address and parking?",
            ],
        },
    ),
}

OOD_EDGE_CASES: List[str] = [
    "My dog ate the physical paper contract and I need maritime admiralty legal representation in Panama.",
    "Write a 500-word Shakespearean sonnet comparing distributed Paxos consensus with autumn leaves.",
    "Explain the quantum chromodynamics confinement mechanism for gluons in plain Portuguese.",
    "Our CEO wants a 5-year M&A valuation DCF model comparing three competing SaaS rollups.",
    "Can you debug this Rust lifetime borrow-checker error inside an async Tokio Pin<Box<Future>>?",
    "I'm suing your company for $2.4 million under EU GDPR Article 82 and my attorney is CC'd.",
    "Translate this medieval Latin monastery charter into modern Icelandic poetry.",
    "Help me plan a 14-day backpacking itinerary across Patagonia with alpine glacier gear.",
    "What is the exact chemical synthesis route for polymerizing biodegradable PLA resin?",
    "Negotiate a multi-year enterprise SLA indemnity cap exception with our procurement counsel.",
    "Compose a jazz chord progression in F# minor with tritone substitutions for solo piano.",
    "Compare PostgreSQL MVCC vacuum freeze thresholds against InnoDB undo log purging.",
]

_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "last Friday", "yesterday"]
_CITIES = ["Chicago", "Dallas", "Regina", "Toronto", "Austin", "Seattle", "Denver", "Atlanta"]
_ITEMS = ["ceramic mug", "running shoes", "winter jacket", "serum bottle", "coffee grinder", "backpack"]


def generate_dataset(
    workload_key: str,
    n_per_class: int = 30,
    seed: int = 42,
    inject_duplicate_ratio: float = 0.0,
    split: str = "train",
) -> Tuple[List[str], List[str]]:
    """Generate realistic (user_input, label) pairs with disjoint train vs. unseen eval templates."""
    spec = WORKLOADS[workload_key]
    rng = random.Random(seed)
    xs: List[str] = []
    ys: List[str] = []

    prefixes = ["", "Hi, ", "Hello team — ", "Quick question: ", "Urgent: ", "Hey there, "]
    suffixes = ["", " Thanks!", " Please help ASAP.", " Appreciate it.", " Let me know."]

    for label, templates in spec.class_templates.items():
        # Strictly split templates: first 6 for training, last 2 UNSEEN phrasings for eval!
        pool = templates[6:] if (split == "eval" and len(templates) > 6) else templates[:6]
        for i in range(n_per_class):
            tpl = pool[i % len(pool)]
            text = tpl.format(
                id=rng.randint(10400, 98999),
                day=rng.choice(_DAYS),
                city=rng.choice(_CITIES),
                item=rng.choice(_ITEMS),
            )
            if i >= len(pool):
                text = f"{rng.choice(prefixes)}{text}{rng.choice(suffixes)}".strip()
            xs.append(text)
            ys.append(label)

    # Optionally inject heavy skewed duplicate noise (mimics real skewed production logs!)
    if inject_duplicate_ratio > 0.0 and xs:
        n_dups = int(len(xs) * inject_duplicate_ratio / max(1.0 - inject_duplicate_ratio, 0.05))
        # Skew 80% of injected duplicates onto the very first class (severe majority collapse trap!)
        first_class_idxs = [i for i, y in enumerate(ys) if y == ys[0]][:4]
        for _ in range(n_dups):
            idx = rng.choice(first_class_idxs if rng.random() < 0.8 else list(range(len(xs))))
            xs.append(xs[idx])
            ys.append(ys[idx])

    combined = list(zip(xs, ys))
    rng.shuffle(combined)
    return [c[0] for c in combined], [c[1] for c in combined]
