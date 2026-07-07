"""
Generates a synthetic customer-support email dataset.

Each record simulates an inbound email a support team (like Hiver's customers)
would receive in a shared inbox, plus a small "ground truth" spec of facts/
actions a good reply MUST cover. That ground truth is what evaluate.py checks
generated replies against -- it's the difference between "sounds nice" and
"is actually correct."

Design choice: fully scripted/templated (no LLM call) so the dataset is
free, instant, reproducible, and has a verifiable ground truth we control.
Run: python data/generate_dataset.py [n_per_category]
"""
import json
import random
import sys
from pathlib import Path

random.seed(42)

CUSTOMERS = ["Alex Chen", "Priya Nair", "Jordan Reyes", "Sam O'Neill", "Fatima Khan",
             "Liam Carter", "Nina Petrova", "Marcus Webb", "Ines Duarte", "Ravi Shah"]

ORDER_IDS = lambda: f"ORD-{random.randint(10000,99999)}"
TICKET_AMTS = lambda: f"${random.randint(15, 480)}.{random.randint(0,99):02d}"

CATEGORIES = {
    "billing_dispute": {
        "subject": "Charged twice for my subscription",
        "body": (
            "Hi team,\n\nI just noticed I was charged {amt} twice this month for my "
            "subscription (order {order}). This is the second time this has happened. "
            "Can you please refund the duplicate charge? I'm pretty frustrated, this is "
            "eating into my budget.\n\nThanks,\n{name}"
        ),
        "required_facts": ["acknowledge the duplicate charge", "mention a refund or credit",
                            "reference the order/charge", "apologize for the inconvenience"],
        "urgency": "high",
    },
    "refund_request": {
        "subject": "Requesting a refund for order {order}",
        "body": (
            "Hello,\n\nI'd like to request a refund for order {order}. The product "
            "arrived damaged and I no longer want a replacement, just my money back "
            "({amt}). Please let me know the next steps.\n\nBest,\n{name}"
        ),
        "required_facts": ["confirm refund process", "reference the order number",
                            "mention timeline for refund", "no replacement offered unless asked"],
        "urgency": "medium",
    },
    "technical_issue": {
        "subject": "App keeps crashing on login",
        "body": (
            "Hi,\n\nEvery time I try to log into the app it crashes immediately. I've "
            "tried reinstalling twice. I'm on an iPhone 14, app version 6.2. This is "
            "blocking me from using the service at all.\n\n{name}"
        ),
        "required_facts": ["acknowledge the crash/bug", "ask for or reference device/version info",
                            "offer troubleshooting step or escalation", "set expectation on follow-up"],
        "urgency": "high",
    },
    "shipping_delay": {
        "subject": "Where is my order {order}?",
        "body": (
            "Hi there,\n\nMy order {order} was supposed to arrive 5 days ago and "
            "tracking hasn't updated since. Can you tell me what's going on? I need "
            "this for an event this weekend.\n\nThanks,\n{name}"
        ),
        "required_facts": ["reference the order number", "acknowledge the delay",
                            "mention checking with carrier or providing an update",
                            "address the time sensitivity"],
        "urgency": "high",
    },
    "cancellation": {
        "subject": "Please cancel my account",
        "body": (
            "Hello,\n\nI'd like to cancel my subscription effective immediately. "
            "I haven't been using it enough to justify the cost ({amt}/month). "
            "Please confirm once it's done.\n\n{name}"
        ),
        "required_facts": ["confirm the cancellation will be processed",
                            "mention any confirmation or final step",
                            "no aggressive retention pressure"],
        "urgency": "low",
    },
    "general_complaint": {
        "subject": "Really disappointed with recent support",
        "body": (
            "Hi,\n\nI reached out last week about an issue and never heard back. "
            "This is the third time I've had to follow up on my own. I've been a "
            "customer for two years and expected better.\n\n{name}"
        ),
        "required_facts": ["apologize for the lack of follow-up", "acknowledge tenure/loyalty",
                            "commit to resolving or escalating"],
        "urgency": "medium",
    },
    "feature_question": {
        "subject": "Does your plan support multiple team inboxes?",
        "body": (
            "Hi,\n\nBefore I upgrade, I want to know if your plan supports multiple "
            "shared inboxes for different teams, and whether there's a limit. "
            "\n\nThanks,\n{name}"
        ),
        "required_facts": ["answer the question directly", "avoid making up specific numbers/limits not given",
                            "offer next step (e.g. docs, sales, trial)"],
        "urgency": "low",
    },
}


def build_dataset(n_per_category=3):
    records = []
    idx = 1
    for cat, spec in CATEGORIES.items():
        for _ in range(n_per_category):
            name = random.choice(CUSTOMERS)
            order = ORDER_IDS()
            amt = TICKET_AMTS()
            record = {
                "id": f"email_{idx:03d}",
                "category": cat,
                "urgency": spec["urgency"],
                "subject": spec["subject"].format(order=order),
                "body": spec["body"].format(name=name, order=order, amt=amt),
                "customer_name": name,
                "required_facts": spec["required_facts"],
            }
            records.append(record)
            idx += 1
    random.shuffle(records)
    return records


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    data = build_dataset(n)
    out_path = Path(__file__).parent / "incoming_emails.jsonl"
    with open(out_path, "w") as f:
        for r in data:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(data)} emails to {out_path}")
