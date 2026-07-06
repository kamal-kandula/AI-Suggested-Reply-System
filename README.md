# Hiver Open Challenge — AI-generated support replies + eval

This is my submission for the 100-minute Hiver challenge: a pipeline that
takes inbound support emails, drafts a reply with Claude, and then actually
scores how good that reply is — not just "does it read nicely," but whether
it covers what the customer needed.

[YOUR NOTE: a sentence or two on how you spent the 100 minutes — e.g. "I
spent the first ~20 min deciding how to make the eval defensible rather than
just wiring up an API call, since that felt like the actual point of the
exercise."]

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

`generate_dataset.py` builds 7 categories that any shared inbox actually
sees — billing disputes, refund requests, technical issues, shipping delays,
cancellations, general complaints, feature questions. Names, order IDs, and
amounts are randomized per run (seeded, so it's still reproducible if I need
to debug something).

The decision I actually care about here: **every email carries a
`required_facts` list** — a short spec of what a competent reply has to
cover (for a duplicate charge: acknowledge it, mention a refund, reference
the order, apologize). Without this, "evaluation" is just asking an LLM if
the email sounds nice. With it, I can check whether the reply actually
solved the customer's problem.

I generated the dataset with plain templates/randomization rather than an
LLM, deliberately — I wanted ground truth I fully control and can verify by
reading it, not ground truth that's secretly just another model's opinion.
[YOUR NOTE: if you'd do this differently — e.g. pull real anonymized
examples, use a bigger/more varied category set — say so here.]

## The reply generator

`generate_replies.py` sends each email to Claude with a system prompt I
wrote for support tone specifically: warm, concise (120-180 words), address
every concrete ask, and — the part I spent the most time on — explicitly
told not to invent facts it doesn't have (order status, exact policy
numbers) instead of confidently making something up. Real greeting and
sign-off too, no leftover `[insert X]` placeholders.

## The evaluation system — and why I didn't just ask an LLM to grade it

Here's the failure mode I was actually worried about: a reply that's warm
and fluent can still quietly skip one of the customer's real requests, or
invent a specific detail (a refund amount, a policy limit) that was never in
the original email. A judge reading purely for "does this sound good" can
miss both, because both problems are disguised as good writing — that's
kind of the whole risk of grading with the same kind of model that generated
the thing. So I split the eval into two layers, weighted 40/60:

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

I gave rules real weight, not just a tiebreaker, because for a support
inbox, missing what the customer actually asked for is a worse failure than
slightly flat prose. But the judge still carries the majority of the score,
because "technically covers every fact but reads like a form letter" is
still a bad reply, and only a judgment-based score catches that.
[YOUR NOTE: if you'd weight this differently, or tested other splits, say
so — this is the single most arguable design choice in the whole thing and
worth having an opinion on if it comes up.]

Output includes per-response scores (`outputs/evaluation.jsonl`, with the
full rule breakdown and judge scores + notes per response) and an overall
summary (`outputs/evaluation_summary.json`: overall average, average by
category, and the 3 lowest-scoring responses so you can see failure modes at
a glance).

## AI tools used

I used Claude (Anthropic) to help scaffold the pipeline and think through
the eval design under the time limit — the 40/60 rule/judge split, the
`required_facts` dataset structure, and the JSON-forced judge prompt came
out of that back-and-forth. Claude's API is also literally the engine doing
the work at runtime: it drafts every reply and runs the LLM-judge scoring
step. [YOUR NOTE: name anything specific you changed, added, or disagreed
with along the way — a prompt you rewrote, a category you added, a check
you thought was wrong and fixed.]

## If I had more time

- Replace keyword-based fact-coverage checks with a lighter LLM call per
  fact — more robust to paraphrasing, at the cost of extra API calls.
- A/B different system prompts and compare aggregate scores, to actually
  validate the eval is sensitive to real quality differences and not just
  giving everything a similar score.
- Persist run history so score trends across prompt iterations are visible,
  not just a single snapshot.
[YOUR NOTE: add your own — what would you actually build next?]
