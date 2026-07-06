"""
Evaluates generated replies in outputs/replies.jsonl on two complementary layers:

1. RULE-BASED CHECKS (deterministic, 0 or 1 each) -- catch hard failures that an
   LLM judge can miss or be fooled by: missing greeting/sign-off, unresolved
   placeholder text, wildly wrong length, leaked internal notes, and -- most
   importantly -- whether each "required_fact" from the dataset's ground truth
   is actually addressed (checked via keyword/semantic heuristics per category).

2. LLM-JUDGE RUBRIC (0-10 each, via a second Claude call) -- scores dimensions
   that need judgment, not just presence: relevance, empathy/tone, correctness
   (no fabricated facts), actionability (clear next step), and conciseness.
   Judge must return strict JSON so scores are parseable and auditable.

Final per-response score = 40% rule-based coverage + 60% LLM-judge average,
scaled to 0-100. Rationale for the 40/60 split and why we don't use ONLY an
LLM judge is in the README (LLM judges can be charmed by fluent, sincere-sounding
text that's factually thin or skips a request -- rules act as a floor/backstop).

Run: python evaluate.py [path_to_replies.jsonl]
Env: ANTHROPIC_API_KEY must be set for the judge step. Optional: ANTHROPIC_MODEL.
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean

import anthropic

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial QA reviewer grading a customer \
support email reply. You will be given the ORIGINAL CUSTOMER EMAIL and the GENERATED \
REPLY. Score the reply on each dimension from 0-10 (10 = excellent):

- relevance: does it address what the customer actually asked/reported?
- empathy_tone: is the tone warm, professional, and matched to the customer's emotional state/urgency?
- correctness: does it avoid inventing facts (specific amounts, dates, policies) not present in the original email or otherwise reasonable to state generically?
- actionability: does the customer know what happens next / what to do?
- conciseness: is it appropriately brief without omitting anything important?

Respond with ONLY a JSON object, no other text, in this exact shape:
{"relevance": <0-10>, "empathy_tone": <0-10>, "correctness": <0-10>, "actionability": <0-10>, "conciseness": <0-10>, "notes": "<one short sentence on the biggest issue, or 'none' if excellent>"}"""


PLACEHOLDER_PATTERNS = [r"\[insert.*?\]", r"\{.*?\}", r"<.*?>", r"\bTBD\b", r"\bXXX\b"]
GREETING_PATTERNS = [r"^(hi|hello|dear|hey)\b"]
SIGNOFF_PATTERNS = [r"(best|thanks|thank you|regards|sincerely|cheers)[,!]?\s*$"]

# lightweight keyword hints per required_fact phrase -> if none of the keywords
# appear in the reply (case-insensitive), we consider the fact NOT addressed.
FACT_KEYWORDS = {
    "acknowledge the duplicate charge": ["duplicate", "charged twice", "double charge", "two charges"],
    "mention a refund or credit": ["refund", "credit", "reimburse"],
    "reference the order/charge": ["order", "charge", "#", "ord-"],
    "apologize for the inconvenience": ["sorry", "apolog", "understand your frustration"],
    "confirm refund process": ["refund", "process", "reimburse"],
    "reference the order number": ["order", "ord-"],
    "mention timeline for refund": ["day", "business day", "within", "week"],
    "no replacement offered unless asked": [],  # checked via absence heuristic below
    "acknowledge the crash/bug": ["crash", "issue", "bug", "sorry"],
    "ask for or reference device/version info": ["iphone", "version", "device", "os"],
    "offer troubleshooting step or escalation": ["try", "step", "escalate", "team", "engineer", "reinstall", "update"],
    "set expectation on follow-up": ["will follow up", "get back to you", "within", "shortly", "update you"],
    "acknowledge the delay": ["delay", "sorry", "apolog", "understand"],
    "mention checking with carrier or providing an update": ["carrier", "tracking", "check", "update", "shipment"],
    "address the time sensitivity": ["weekend", "time", "priorit", "urgent", "as soon as"],
    "confirm the cancellation will be processed": ["cancel", "process"],
    "mention any confirmation or final step": ["confirm", "email", "receive"],
    "no aggressive retention pressure": [],  # checked via absence heuristic below
    "apologize for the lack of follow-up": ["sorry", "apolog", "follow up", "follow-up"],
    "acknowledge tenure/loyalty": ["two years", "loyal", "long-time", "valued", "appreciate"],
    "commit to resolving or escalating": ["resolve", "escalate", "personally", "priority", "ensure"],
    "answer the question directly": ["yes", "no", "support", "multiple", "inbox"],
    "avoid making up specific numbers/limits not given": [],  # checked separately
    "offer next step (e.g. docs, sales, trial)": ["docs", "documentation", "sales", "trial", "team", "call", "link"],
}

RETENTION_PRESSURE_PHRASES = ["are you sure", "special offer just for you", "before you go", "reconsider",
                              "one more chance", "don't want to lose you"]
FABRICATED_NUMBER_PATTERN = re.compile(r"\b(up to \d+|limit of \d+|\d+ inboxes|\d+ users)\b", re.I)


def check_rules(email, reply):
    checks = {}
    lower = reply.lower().strip()

    checks["has_greeting"] = bool(re.search(GREETING_PATTERNS[0], lower))
    checks["has_signoff"] = bool(re.search(SIGNOFF_PATTERNS[0], lower, re.MULTILINE))
    checks["no_placeholders"] = not any(re.search(p, reply, re.I) for p in PLACEHOLDER_PATTERNS)
    word_count = len(reply.split())
    checks["reasonable_length"] = 40 <= word_count <= 260

    fact_hits = []
    for fact in email["required_facts"]:
        if fact == "no replacement offered unless asked":
            fact_hits.append("replacement" not in lower or "want" in lower)
        elif fact == "no aggressive retention pressure":
            fact_hits.append(not any(p in lower for p in RETENTION_PRESSURE_PHRASES))
        elif fact == "avoid making up specific numbers/limits not given":
            fact_hits.append(not FABRICATED_NUMBER_PATTERN.search(reply))
        else:
            kws = FACT_KEYWORDS.get(fact, [])
            fact_hits.append(any(kw in lower for kw in kws) if kws else True)
    checks["facts_covered"] = fact_hits
    checks["facts_coverage_ratio"] = sum(fact_hits) / len(fact_hits) if fact_hits else 1.0

    binary_checks = [checks["has_greeting"], checks["has_signoff"],
                      checks["no_placeholders"], checks["reasonable_length"]]
    rule_score = (sum(binary_checks) / len(binary_checks) * 0.5
                  + checks["facts_coverage_ratio"] * 0.5)
    checks["rule_score_0_1"] = round(rule_score, 3)
    checks["word_count"] = word_count
    return checks


def judge_reply(client, email, reply, retries=2):
    user_msg = (f"ORIGINAL CUSTOMER EMAIL:\nSubject: {email['subject']}\n{email['body']}\n\n"
                f"GENERATED REPLY:\n{reply}")
    for attempt in range(retries + 1):
        try:
            resp = client.messages.create(
                model=MODEL, max_tokens=300,
                system=JUDGE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
            data = json.loads(text)
            return data
        except Exception as e:
            if attempt == retries:
                print(f"  !! judge failed for {email['id']}: {e}", file=sys.stderr)
                return {"relevance": 0, "empathy_tone": 0, "correctness": 0,
                        "actionability": 0, "conciseness": 0, "notes": f"judge error: {e}"}
            time.sleep(1)


def score_record(client, record):
    email = record
    reply = record.get("generated_reply", "")
    rules = check_rules(email, reply)
    if not reply.strip():
        judge = {"relevance": 0, "empathy_tone": 0, "correctness": 0,
                  "actionability": 0, "conciseness": 0, "notes": "empty reply"}
    else:
        judge = judge_reply(client, email, reply)

    judge_dims = ["relevance", "empathy_tone", "correctness", "actionability", "conciseness"]
    judge_avg_0_10 = mean(judge.get(d, 0) for d in judge_dims)
    judge_score_0_1 = judge_avg_0_10 / 10

    final_score = round((0.4 * rules["rule_score_0_1"] + 0.6 * judge_score_0_1) * 100, 1)

    return {
        "id": email["id"],
        "category": email["category"],
        "urgency": email["urgency"],
        "final_score": final_score,
        "rule_checks": rules,
        "judge_scores": judge,
    }


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/replies.jsonl")
    out_path = Path("outputs/evaluation.jsonl")
    summary_path = Path("outputs/evaluation_summary.json")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: set ANTHROPIC_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()
    records = [json.loads(l) for l in open(in_path)]

    scored = []
    for i, r in enumerate(records, 1):
        print(f"[{i}/{len(records)}] evaluating {r['id']}...")
        scored.append(score_record(client, r))
        time.sleep(0.2)

    with open(out_path, "w") as f:
        for s in scored:
            f.write(json.dumps(s) + "\n")

    overall = round(mean(s["final_score"] for s in scored), 1) if scored else 0
    by_category = {}
    for s in scored:
        by_category.setdefault(s["category"], []).append(s["final_score"])
    by_category = {k: round(mean(v), 1) for k, v in by_category.items()}

    summary = {
        "overall_score": overall,
        "n_responses": len(scored),
        "average_score_by_category": by_category,
        "lowest_scoring": sorted(scored, key=lambda s: s["final_score"])[:3],
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote per-response scores to {out_path}")
    print(f"Wrote summary to {summary_path}")
    print(f"\nOVERALL SCORE: {overall}/100 across {len(scored)} responses")
    print("By category:", by_category)


if __name__ == "__main__":
    main()
