import json

from retrieval import Retriever


def test_retriever_accepts_normalized_instruction_response_records(tmp_path):
    corpus = [
        {
            "id": "a",
            "source": "public",
            "record_type": "instruction_response",
            "body": "How can I track my delayed parcel?",
            "reply_sent": "Use the tracking page to review the latest carrier status.",
            "category": "SHIPPING",
        },
        {
            "id": "b",
            "source": "public",
            "record_type": "instruction_response",
            "body": "I need to change my account password.",
            "reply_sent": "Use the password reset link on the sign-in page.",
            "category": "ACCOUNT",
        },
    ]
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in corpus), encoding="utf-8")

    matches = Retriever(path).retrieve("parcel tracking status", k=1)

    assert len(matches) == 1
    assert matches[0]["id"] == "a"
    assert matches[0]["reply_sent"].startswith("Use the tracking page")
    assert 0 <= matches[0]["similarity"] <= 1


def test_category_filter_falls_back_when_category_is_absent(tmp_path):
    rows = [
        {"id": "a", "body": "Track a delayed parcel", "reply_sent": "Check tracking", "category": "SHIPPING"},
        {"id": "b", "body": "Reset account password", "reply_sent": "Reset it online", "category": "ACCOUNT"},
    ]
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    matches = Retriever(path).retrieve("parcel tracking", k=1, same_category="DELIVERY")

    assert matches[0]["id"] == "a"
