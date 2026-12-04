from retrieval import Retriever


class FakeEncoder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.casefold()
            vectors.append([
                float(any(term in lowered for term in ("parcel", "shipment", "delivery"))),
                float(any(term in lowered for term in ("password", "account", "login"))),
            ])
        return vectors


def test_hybrid_retriever_combines_lexical_and_dense_scores(tmp_path):
    import json

    records = [
        {"id": "shipping", "category": "shipping", "body": "Where is my parcel?", "reply_sent": "I will check shipment status."},
        {"id": "account", "category": "account", "body": "I cannot sign in.", "reply_sent": "Please reset your password."},
    ]
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    retriever = Retriever(path, mode="hybrid", encoder=FakeEncoder())
    results = retriever.retrieve("shipment delivery status", k=1)

    assert results[0]["id"] == "shipping"
    assert results[0]["retrieval_mode"] == "hybrid"
    assert results[0]["similarity"] > 0
