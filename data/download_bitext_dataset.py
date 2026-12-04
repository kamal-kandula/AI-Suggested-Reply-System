"""Download and normalize the public Bitext support corpus.

The upstream data contains instruction/response examples, not closed support
tickets. The normalized records are therefore explicitly marked as public
instruction-response examples and must not be described as historical emails.
"""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT
REVISION = "0e8da3b"
FILENAME = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
URL = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
    f"{REVISION}/{FILENAME}"
)
OUTPUT = DATA_DIR / "bitext_support.jsonl"
SOURCE = DATA_DIR / FILENAME
EXPECTED_SOURCE_SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> None:
    if not SOURCE.exists() or sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
        temporary = SOURCE.with_suffix(SOURCE.suffix + ".part")
        request = urllib.request.Request(URL, headers={"User-Agent": "support-rag-project/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
            actual_sha256 = sha256(temporary)
            if actual_sha256 != EXPECTED_SOURCE_SHA256:
                raise ValueError(
                    "Downloaded Bitext source checksum does not match the pinned revision: "
                    f"{actual_sha256}"
                )
            temporary.replace(SOURCE)
        finally:
            temporary.unlink(missing_ok=True)

    rows = 0
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as source, OUTPUT.open(
        "w", encoding="utf-8"
    ) as target:
        reader = csv.DictReader(source)
        required = {"instruction", "response", "category", "intent"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Unexpected upstream schema; missing columns: {sorted(missing)}")
        for index, row in enumerate(reader, start=1):
            instruction = (row.get("instruction") or "").strip()
            response = (row.get("response") or "").strip()
            if not instruction or not response:
                continue
            record = {
                "id": f"bitext_{index:05d}",
                "source": "bitext",
                "record_type": "instruction_response",
                "body": instruction,
                "reply_sent": response,
                "category": (row.get("category") or "").strip(),
                "intent": (row.get("intent") or "").strip(),
                "flags": (row.get("flags") or "").strip(),
            }
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            rows += 1

    manifest = {
        "dataset": "Bitext Customer Service Tagged Training Dataset",
        "publisher": "Bitext Innovations",
        "source_url": "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "source_revision": REVISION,
        "license": "CDLA-Sharing-1.0",
        "record_count": rows,
        "source_file": SOURCE.name,
        "source_sha256": sha256(SOURCE),
        "normalized_file": OUTPUT.name,
        "normalized_sha256": sha256(OUTPUT),
        "limitations": [
            "The upstream dataset is hybrid synthetic instruction/response data.",
            "Records are not real customer emails or verified closed-ticket histories.",
            "Responses are examples, not authoritative company policy.",
        ],
    }
    (DATA_DIR / "bitext_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Normalized {rows:,} records into {OUTPUT}")
    print(f"Source SHA-256: {manifest['source_sha256']}")


if __name__ == "__main__":
    download()
