"""
Builds a small SYNTHETIC controlled dataset of customer-support messages and
example replies. These examples are not real emails or replies actually sent.
They are useful for offline regression tests and controlled retrieval demos.

Each record is one synthetic support scenario: {body, category, reply_sent,
agent_style}. `agent_style` varies deliberately (a "warm/detailed" agent vs
a "brisk/formal" one) so the dataset reflects that real support teams don't
all write in one voice -- and so retrieval can surface a stylistically
relevant precedent, not just a topically relevant one.

This is intentionally NOT the same distribution as the incoming test emails
in generate_incoming_emails.py -- same categories, different specific
situations -- so grounding is realistic (retrieval finds a similar past
case, not the exact answer key).

Run: python data/generate_past_emails.py [n_per_category]
"""
import json
import random
import sys
from pathlib import Path

random.seed(7)

NAMES = ["Chris Doyle", "Aisha Rahman", "Ben Torres", "Yuki Tanaka", "Grace Mbeki",
         "Owen Fitzgerald", "Sara Lindqvist", "Miguel Santos", "Priya Desai", "Tom Baxter"]

AGENT_STYLES = ["warm_detailed", "brisk_formal"]

ORDER = lambda: f"ORD-{random.randint(10000,99999)}"
AMT = lambda: f"${random.randint(10, 400)}.{random.randint(0,99):02d}"

# Each category: a few (subject/body template) variants for the INCOMING email,
# and matching reply templates per agent_style, so history has real style variance.
CATEGORY_BANK = {
    "billing_dispute": {
        "incoming": [
            "Hi, I was billed {amt} on {date} but I already paid this month. Order {order}. Can you check?",
            "You charged my card {amt} twice this cycle for order {order}. Please fix this.",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nThanks so much for flagging this, and I'm really sorry for the mix-up. "
                "I checked order {order} and can confirm there was a duplicate charge of {amt} on our end. "
                "I've submitted a refund for the extra charge -- it should land back on your card within "
                "5-7 business days. I've also flagged the billing cycle so it doesn't happen again.\n\n"
                "Really appreciate your patience here.\n\nWarmly,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nWe reviewed order {order} and confirmed a duplicate charge of {amt}. "
                "A refund has been issued and will appear within 5-7 business days.\n\nRegards,\n{agent}"
            ),
        },
    },
    "refund_request": {
        "incoming": [
            "The item from order {order} arrived damaged. I want a refund of {amt}, not a replacement.",
            "Requesting a refund for order {order}, {amt}. Product doesn't match the description.",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nI'm sorry to hear that -- that's not the experience we want you to have. "
                "I've started a refund of {amt} for order {order}; you'll see it back on your original "
                "payment method within 5-7 business days, no need to return the item.\n\n"
                "Let me know if anything else comes up.\n\nBest,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nRefund of {amt} for order {order} has been processed and will reflect "
                "within 5-7 business days. No return is required.\n\nThank you,\n{agent}"
            ),
        },
    },
    "technical_issue": {
        "incoming": [
            "The app crashes every time I log in. iPhone 14, app v6.2. Tried reinstalling.",
            "Can't upload files, it just spins forever. Using Chrome on Windows.",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nSorry for the trouble -- crashes on login are frustrating, especially when "
                "you've already tried the obvious fix. Could you try clearing the app cache under "
                "Settings > Storage, then relaunching? If it still crashes, our engineering team can dig "
                "into your account logs directly -- just reply and I'll escalate it today.\n\n"
                "Talk soon,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nPlease clear the app cache (Settings > Storage) and relaunch. If the "
                "crash persists, reply here and we will escalate to engineering.\n\nRegards,\n{agent}"
            ),
        },
    },
    "shipping_delay": {
        "incoming": [
            "Order {order} hasn't moved in tracking for 5 days. I need it by this weekend.",
            "Where is order {order}? It was supposed to arrive last week.",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nThanks for the heads up, and sorry for the stress this is causing with "
                "your timeline. I've reached out to our carrier about order {order} and will follow up "
                "with an updated status within 24 hours. If it hasn't moved by tomorrow, I'll get a "
                "replacement expedited at no extra cost so it still reaches you in time.\n\nBest,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nWe are following up with the carrier on order {order} and will update "
                "you within 24 hours. If unresolved, an expedited replacement will be arranged.\n\n"
                "Regards,\n{agent}"
            ),
        },
    },
    "cancellation": {
        "incoming": [
            "Please cancel my subscription effective immediately. Not using it enough to justify {amt}/month.",
            "I'd like to cancel my account. Please confirm once done.",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nNo problem at all -- I've gone ahead and cancelled your subscription "
                "effective immediately. You'll get a confirmation email shortly, and you won't be billed "
                "again. If you ever want to come back, we'd love to have you.\n\nAll the best,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nYour subscription has been cancelled effective immediately. A "
                "confirmation email will follow. No further charges will apply.\n\nRegards,\n{agent}"
            ),
        },
    },
    "general_complaint": {
        "incoming": [
            "This is the third time I've had to follow up on the same issue with no response. Two-year customer.",
            "Really disappointed -- I reported a problem last week and never heard back.",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nI'm really sorry -- you shouldn't have had to chase this down, especially "
                "after being with us this long. That's on us, not you. I'm personally taking ownership of "
                "this now and will have a real update for you within 24 hours.\n\nThank you for bearing "
                "with us,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nApologies for the delay in response. This has been escalated and you "
                "will receive an update within 24 hours.\n\nRegards,\n{agent}"
            ),
        },
    },
    "feature_question": {
        "incoming": [
            "Does your plan support multiple shared inboxes for different teams? Considering upgrading.",
            "Can I set up automation rules on the Pro plan, or only Enterprise?",
        ],
        "reply": {
            "warm_detailed": (
                "Hi {name},\n\nGreat question! Yes, our Pro plan supports multiple shared inboxes, so "
                "different teams can each have their own. Happy to walk you through it on a quick call, "
                "or you can check our docs linked here for the full breakdown.\n\nLet me know what's "
                "easiest,\n{agent}"
            ),
            "brisk_formal": (
                "Hello {name},\n\nYes, this is supported on the Pro plan. Documentation is linked here "
                "for full details.\n\nRegards,\n{agent}"
            ),
        },
    },
}

AGENTS = ["Jamie", "Morgan", "Priya", "Alex", "Sam"]


def build_past_dataset(n_per_category=5):
    records = []
    idx = 1
    for cat, spec in CATEGORY_BANK.items():
        for _ in range(n_per_category):
            name = random.choice(NAMES)
            order = ORDER()
            amt = AMT()
            date = f"{random.randint(1,28)}/{random.randint(1,12)}"
            agent = random.choice(AGENTS)
            style = random.choice(AGENT_STYLES)

            incoming_tmpl = random.choice(spec["incoming"])
            body = incoming_tmpl.format(amt=amt, order=order, date=date)
            reply = spec["reply"][style].format(name=name.split()[0], order=order,
                                                  amt=amt, agent=agent)
            records.append({
                "id": f"past_{idx:03d}",
                "category": cat,
                "customer_name": name,
                "body": body,
                "reply_sent": reply,
                "agent_style": style,
            })
            idx += 1
    random.shuffle(records)
    return records


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    data = build_past_dataset(n)
    out_path = Path(__file__).parent / "past_emails.jsonl"
    with open(out_path, "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(data)} synthetic email/reply examples to {out_path}")
