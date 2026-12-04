# AI Suggested Reply System

A retrieval-grounded customer-support reply assistant with a reproducible evaluation harness. The project separates **retrieval examples**, **controlled evaluation cases**, and **model-based quality review** so that fluent wording is not mistaken for a correct resolution.

## What the system does

1. Loads customer-support instruction/response examples into a searchable corpus.
2. Retrieves the most relevant examples for an incoming message using TF-IDF cosine similarity.
3. Supplies the retrieved examples and the new message to Claude through the Anthropic Messages API.
4. Checks the generated reply against explicit required facts and structural rules.
5. Uses a separate LLM judge to score relevance, empathy, correctness, actionability, and conciseness.
6. Tests whether the scoring metric distinguishes an original reply from degraded and irrelevant variants.

The retriever supports a lightweight TF-IDF baseline and an optional Sentence Transformers hybrid mode. Hybrid mode combines TF-IDF cosine similarity (40%) with dense embedding cosine similarity (60%). It is a local retrieval pipeline, not a production ticketing-system integration.

## Data and provenance

Two distinct data sources are supported.

### Public retrieval corpus: Bitext

Run:

```bash
python data/download_bitext_dataset.py
```

The script downloads the upstream CSV at the pinned source revision, validates the expected columns, normalizes it into `data/bitext_support.jsonl`, and writes `data/bitext_manifest.json` with record count and SHA-256 checksums.

- Source: [Bitext Customer Service Tagged Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- Publisher: Bitext Innovations
- License: CDLA-Sharing-1.0
- Upstream contents: 26,872 hybrid-generated instruction/response examples, with category and intent labels.

**Important:** Bitext describes this as hybrid synthetic training data. These are not real customer emails, verified historical tickets, or authoritative company policies. The retrieved responses are examples for style and task context only. The generator is instructed not to invent customer-specific facts.

### Controlled evaluation cases

`data/incoming_emails.jsonl` and `data/past_emails.jsonl` are locally generated, hand-templated examples. Incoming cases include explicit `required_facts` so deterministic checks can test whether important parts of a response were addressed. The paired examples are synthetic too; they are not real company correspondence.

Regenerate them when needed:

```bash
python data/generate_past_emails.py 5
python data/generate_incoming_emails.py 3
```

The controlled set is retained for repeatable tests; it is not mixed into claims about the public dataset's provenance.

## Run end to end

Requires Python 3.10+.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements-dev.txt
# Optional dense retrieval mode:
python -m pip install -r requirements-semantic.txt

# Download and normalize the public retrieval corpus
python data/download_bitext_dataset.py

# Configure the Anthropic API
export ANTHROPIC_API_KEY="your-key"
export ANTHROPIC_MODEL="claude-sonnet-4-5"
# Optional: enable dense + lexical retrieval
export RETRIEVAL_MODE="hybrid"

# Generate, score, and validate replies
python generate_replies.py
python evaluate.py
python validate_metric.py
```

On Windows PowerShell, set the environment variables with `$env:ANTHROPIC_API_KEY="your-key"` and `$env:ANTHROPIC_MODEL="claude-sonnet-4-5"`.

To use the small controlled paired examples as the retrieval corpus instead:

```bash
SUPPORT_CORPUS_PATH=data/past_emails.jsonl python generate_replies.py
```

If the normalized Bitext corpus is absent, the generator falls back to `data/past_emails.jsonl`. You can also set `SUPPORT_CORPUS_PATH` to an alternate JSONL corpus with `body`, `reply_sent`, and `category` fields.

## Evaluation design

### Deterministic checks

The rule layer checks greeting, sign-off, unresolved placeholders, response length, and coverage of each case's required facts. Fact coverage is currently keyword/heuristic-based. It is useful as a transparent regression signal, but it is not a semantic proof that the reply fully resolved the issue.

### LLM-as-judge

The judge scores five dimensions from 0–10:

- Relevance to the customer's message
- Empathy and tone
- Correctness and avoidance of invented facts
- Actionability and next steps
- Conciseness

The current aggregate is 40% rule score and 60% judge average, scaled to 0–100. These weights are an explicit project choice, not a statistically calibrated human-quality score.

### Metric discrimination check

`validate_metric.py` compares each original generated reply with two deliberately weaker variants:

- **Degraded:** removes most of the resolution content while retaining a polite opening/closing.
- **Irrelevant:** uses a generic reply that does not address the message.

It reports how often the metric ranks the original above the degraded version and the degraded version above the irrelevant version. This tests discrimination on constructed variants; it does not establish correlation with human reviewers. The judge also consumes API calls during evaluation and metric validation.

## Outputs

- `outputs/replies.jsonl`: generated reply, selected retrieval examples, and model name.
- `outputs/evaluation.jsonl`: per-case rule checks and judge scores.
- `outputs/evaluation_summary.json`: aggregate and category-level scores plus lowest-scoring cases.
- `outputs/metric_validation.json`: per-case ranking checks and pass rate.

Generated outputs are local artifacts and are not committed by the normal workflow.

## Offline tests

```bash
pytest -q
python -m compileall -q .
```

The offline test suite does not call Anthropic or download the Bitext corpus. Live generation and LLM-judge evaluation require an Anthropic API key.

## Technology

Python, scikit-learn TF-IDF, Sentence Transformers (optional hybrid mode), Anthropic Messages API, JSONL, pytest, and GitHub Actions.

## License and attribution

Project code is MIT licensed. The Bitext dataset remains under its upstream [CDLA-Sharing-1.0 license](https://cdla.dev/sharing-1-0/); its terms apply to any use or redistribution of downloaded data. Dataset attribution: © Bitext Innovations, 2024. No affiliation with or endorsement by Bitext is implied.
