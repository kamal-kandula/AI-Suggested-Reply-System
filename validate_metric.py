"""
Validates that evaluate.py's score is actually measuring quality, rather
than just being a plausible-looking number.

The test: for each generated reply, construct two deliberately worse variants
and confirm the metric scores them lower, in the expected order:

  ORIGINAL  (the real generated reply)
      > DEGRADED   (same reply, but with the key resolving sentence removed --
                     still on-topic and polite, just doesn't actually solve
                     the customer's problem)
      > IRRELEVANT (a generic, pleasant-sounding reply that ignores the
                     specific email entirely -- tests whether the metric can
                     be fooled by tone alone)

If the metric is doing its job, ORIGINAL should outscore DEGRADED, and
DEGRADED should outscore IRRELEVANT, for the large majority of examples.
If it can't reliably tell "good" from "generic," the metric isn't
trustworthy regardless of how principled it looks on paper -- this is the
actual test of that, not just an assertion.

Run: python validate_metric.py [path_to_replies.jsonl]
Env: ANTHROPIC_API_KEY must be set.
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean

import anthropic

from evaluate import score_record

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")

GENERIC_IRRELEVANT_REPLY = (
    "Hi there,\n\nThank you so much for reaching out to us! We really appreciate "
    "you taking the time to get in touch. Your feedback matters a lot to our team "
    "and we're always looking for ways to improve.\n\nHave a wonderful day!\n\n"
    "Best,\nSupport Team"
)


def degrade_reply(reply):
    """Strip the reply down to its opening + closing, dropping the middle
    (where the actual resolution/answer almost always lives), to simulate a
    polite-but-substance-free version of the same reply."""
    sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
    if len(sentences) <= 3:
        # too short to meaningfully degrade -- just keep first sentence + sign-off
        return sentences[0] + "\n\nBest,\nSupport Team"
    keep = sentences[:1] + sentences[-1:]
    return " ".join(keep)


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/replies.jsonl")

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: set ANTHROPIC_API_KEY in your environment.", file=sys.stderr)
        sys.exit(1)
    if not in_path.exists():
        print(f"ERROR: {in_path} not found. Run generate_replies.py first.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()
    records = [json.loads(l) for l in open(in_path)]

    results = []
    for i, r in enumerate(records, 1):
        original_reply = r.get("generated_reply", "")
        if not original_reply.strip():
            continue
        print(f"[{i}/{len(records)}] validating on {r['id']}...")

        degraded_reply = degrade_reply(original_reply)

        original_score = score_record(client, {**r, "generated_reply": original_reply})["final_score"]
        time.sleep(0.15)
        degraded_score = score_record(client, {**r, "generated_reply": degraded_reply})["final_score"]
        time.sleep(0.15)
        irrelevant_score = score_record(client, {**r, "generated_reply": GENERIC_IRRELEVANT_REPLY})["final_score"]
        time.sleep(0.15)

        correct_order = original_score > degraded_score > irrelevant_score
        results.append({
            "id": r["id"],
            "category": r["category"],
            "original_score": original_score,
            "degraded_score": degraded_score,
            "irrelevant_score": irrelevant_score,
            "correctly_ranked": correct_order,
        })

    n = len(results)
    n_correct = sum(1 for r in results if r["correctly_ranked"])
    pass_rate = round(n_correct / n * 100, 1) if n else 0

    avg_original = round(mean(r["original_score"] for r in results), 1) if results else 0
    avg_degraded = round(mean(r["degraded_score"] for r in results), 1) if results else 0
    avg_irrelevant = round(mean(r["irrelevant_score"] for r in results), 1) if results else 0

    summary = {
        "n_examples_tested": n,
        "pass_rate_pct": pass_rate,
        "pass_rate_meaning": "% of examples where original_score > degraded_score > irrelevant_score",
        "average_original_score": avg_original,
        "average_degraded_score": avg_degraded,
        "average_irrelevant_score": avg_irrelevant,
        "failures": [r for r in results if not r["correctly_ranked"]],
    }

    out_path = Path("outputs/metric_validation.json")
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "per_example": results}, f, indent=2)

    print(f"\nWrote validation results to {out_path}")
    print(f"PASS RATE: {pass_rate}% ({n_correct}/{n} examples correctly ranked original > degraded > irrelevant)")
    print(f"Average scores -- original: {avg_original}, degraded: {avg_degraded}, irrelevant: {avg_irrelevant}")
    if pass_rate < 80:
        print("\nWARNING: pass rate below 80% -- the metric may not be reliably discriminating quality.")


if __name__ == "__main__":
    main()
