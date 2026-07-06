"""
Reads data/emails.jsonl, generates a suggested support reply for each email
using the Anthropic API, and writes results to outputs/replies.jsonl.

Run: python generate_replies.py [path_to_emails.jsonl]
Env: ANTHROPIC_API_KEY must be set. Optional: ANTHROPIC_MODEL (default below).
"""
import json
import os
import sys
import time
from pathlib import Path

import anthropic

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")

SYSTEM_PROMPT = """You are an expert customer support agent writing email replies \
for a company that uses Hiver (shared inbox tool on top of Gmail). Write a reply to \
the customer's email below.

Rules:
- Be warm, professional, and concise (120-180 words).
- Directly address every concrete issue, question, or request in the email.
- If you don't know a specific fact (order status, exact refund amount, policy detail) \
that isn't stated in the email, don't invent one -- say you'll check/confirm it, rather \
than fabricating specifics.
- Use a real greeting with the customer's first name and a professional sign-off ("Best," \
"Thanks," etc. followed by a signature placeholder like [Your Name]).
- Do not include internal notes, placeholders like [insert X here] for things you could \
just write out, or meta-commentary about the task.
- Match tone to urgency: apologize and prioritize speed for high-urgency/frustrated emails.

Output ONLY the email reply text (subject line not needed), nothing else."""


def generate_reply(client, email):
    user_msg = f"Customer name: {email['customer_name']}\nSubject: {email['subject']}\n\n{email['body']}"
    resp = client.messages.create(
        model=MODEL,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text")
    return text.strip()


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/emails.jsonl")
    out_path = Path("outputs/replies.jsonl")
    out_path.parent.mkdir(exist_ok=True)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: set ANTHROPIC_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()

    emails = [json.loads(l) for l in open(in_path)]
    results = []
    for i, email in enumerate(emails, 1):
        print(f"[{i}/{len(emails)}] generating reply for {email['id']} ({email['category']})...")
        try:
            reply = generate_reply(client, email)
        except Exception as e:
            print(f"  !! error: {e}", file=sys.stderr)
            reply = ""
        results.append({**email, "generated_reply": reply, "model": MODEL})
        time.sleep(0.2)  # gentle on rate limits

    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(results)} replies to {out_path}")


if __name__ == "__main__":
    main()
