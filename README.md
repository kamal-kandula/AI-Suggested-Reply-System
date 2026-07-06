# Hiver Open Challenge — AI-generated support replies + eval

An end-to-end pipeline: synthetic support-inbox dataset → Claude-generated
reply drafts → an eval system that scores each reply on both hard
correctness checks and softer quality judgment.

## What's here

```
data/generate_dataset.py   # builds the dataset (no API call needed)
generate_replies.py        # calls Claude to draft a reply for every email
evaluate.py                # scores every generated reply, per-response + overall
tests/test_rules_offline.py# proves the rule-based checker works without an API key
```

## How to run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

python data/generate_dataset.py 3      # 3 emails per category -> data/emails.jsonl (21 emails)
python generate_replies.py             # -> outputs/replies.jsonl
python evaluate.py                     # -> outputs/evaluation.jsonl, outputs/evaluation_summary.json
```

`ANTHROPIC_MODEL` env var overrides the default model for both generation and
judging if you want to try a different one.

Sanity check the rule engine on its own, no key required:
```bash
python tests/test_rules_offline.py
```

## The dataset — how it's built

`generate_dataset.py` synthesizes 7 categories real shared inboxes actually
see (billing disputes, refund requests, technical issues, shipping delays,
cancellations, general complaints, feature questions), each with randomized
customer names/order IDs/amounts so runs aren't identical every time (seeded,
so still reproducible).

The key design choice: **each email ships with a `required_facts` list** —
a short spec of what a competent reply has to cover (e.g. for a duplicate
charge: acknowledge it, mention a refund, reference the order, apologize).
This is what turns evaluation from "does this sound like a good email" into
"does this actually solve the customer's problem," and it only exists because
I built the dataset myself rather than scraping/generating it blind.

I didn't use an LLM to generate the dataset itself, on purpose — I wanted a
dataset with a ground truth I fully control and can verify, rather than one
where "ground truth" is itself an LLM's opinion.

## The reply generator

`generate_replies.py` sends each email to Claude with a system prompt tuned
for support tone: warm, concise (120-180 words), address every concrete ask,
explicitly told not to invent facts it doesn't have (order status details,
exact policy numbers) rather than confabulate them, and to use a real
greeting/sign-off instead of leaving placeholders like `[insert X]`.

## The evaluation system — and why it's not "just ask an LLM to grade it"

A pure LLM-judge setup has a known failure mode for this exact task: a reply
that's warm, fluent, and *sounds* thorough can still skip one of the
customer's actual requests, or confidently invent a detail (a refund amount,
a policy limit) that was never stated — and a judge reading only for
"quality" can miss both, because both problems disguise themselves as good
writing. So the eval here is two layers, weighted 40/60:

**1. Rule-based checks (deterministic, on `required_facts`)** — for each
required fact, a keyword/heuristic check on whether the reply actually
addresses it, plus structural checks: real greeting, real sign-off, no
leftover placeholder text, sane length (40-260 words), no leaked internal
notes. This is the floor — it doesn't care how nice the prose is, only
whether the substance is there. It's fast, free, 100% reproducible, and
exactly why `tests/test_rules_offline.py` exists: you can verify this layer
without spending a single API call. In testing, it correctly caught a reply
that didn't address the actual required facts for its email (see that test).

**2. LLM-judge rubric (0-10 each via a second Claude call)** — relevance,
empathy/tone, correctness (penalizes fabricated specifics), actionability
(is there a clear next step), conciseness. This layer catches what rules
can't: whether the tone actually lands, whether the reply feels genuinely
helpful versus just checking boxes. The judge is forced into strict JSON
output so scores are always parseable, never free-text.

**Final score = 40% rule coverage + 60% judge average, scaled to 0-100.**
Rule-based gets real weight (not just a tiebreaker) because for a support
inbox, missing a customer's actual request is a worse failure than slightly
flat prose — but the judge still carries the majority, because "technically
covers every fact but reads like a form letter" is also a bad reply, and only
a judgment-based score can catch that.

Output includes per-response scores (`outputs/evaluation.jsonl`, with the
full rule breakdown and judge scores + notes per response) and an overall
summary (`outputs/evaluation_summary.json`: overall average, average by
category, and the 3 lowest-scoring responses so you can see failure modes at
a glance).

## AI tools used

Built with Claude (Anthropic) as the coding assistant for scaffolding and
review, and Claude's API is the engine for both reply generation and the
LLM-judge step in evaluation.

## If I had more time

- Replace keyword-based fact-coverage checks with a lighter LLM call per
  fact (more robust to paraphrasing, at the cost of API calls).
- A/B different system prompts and compare aggregate scores to actually
  validate the eval system is sensitive to real quality differences.
- Persist run history so score trends over prompt iterations are visible,
  not just a single snapshot.
