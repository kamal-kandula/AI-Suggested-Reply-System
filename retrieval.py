"""Lexical and optional dense retrieval for support examples.

The default TF-IDF mode remains lightweight for offline tests. Install
requirements-semantic.txt and set RETRIEVAL_MODE=hybrid to combine lexical
similarity with Sentence Transformers cosine similarity.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Hybrid retrieval requires: pip install -r requirements-semantic.txt"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, vector)) for vector in vectors]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    return sum(a * b for a, b in zip(left, right))


class Retriever:
    def __init__(self, past_emails_path, mode: str | None = None, encoder: Any | None = None):
        self.records = [json.loads(line) for line in open(past_emails_path, encoding="utf-8") if line.strip()]
        if not self.records:
            raise ValueError("retrieval corpus must contain at least one record")
        if any(not record.get("body") or not record.get("reply_sent") for record in self.records):
            raise ValueError("each retrieval record must include body and reply_sent")
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(
            [f"{record.get('category', '')} {record['body']}" for record in self.records]
        )
        self.mode = (mode or os.environ.get("RETRIEVAL_MODE", "tfidf")).casefold()
        if self.mode not in {"tfidf", "hybrid"}:
            raise ValueError("mode must be 'tfidf' or 'hybrid'")
        self.encoder = encoder
        self.document_vectors = None
        if self.mode == "hybrid":
            self.encoder = self.encoder or SentenceTransformerEncoder(
                os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            )
            self.document_vectors = self.encoder.encode(
                [f"{record.get('category', '')} {record['body']}" for record in self.records]
            )

    def retrieve(self, query_text, k=3, same_category=None):
        if k <= 0:
            raise ValueError("k must be positive")
        candidate_idx = list(range(len(self.records)))
        if same_category:
            filtered = [i for i, record in enumerate(self.records) if record.get("category") == same_category]
            if filtered:
                candidate_idx = filtered

        query = self.vectorizer.transform([query_text])
        lexical_scores = cosine_similarity(query, self.matrix[candidate_idx]).flatten()
        if self.mode == "hybrid":
            query_vector = self.encoder.encode([query_text])[0]
            dense_scores = [
                _cosine(query_vector, self.document_vectors[index]) for index in candidate_idx
            ]
            combined = [0.4 * float(lexical) + 0.6 * float(dense)
                        for lexical, dense in zip(lexical_scores, dense_scores)]
        else:
            combined = [float(score) for score in lexical_scores]

        ranked = sorted(
            zip(candidate_idx, combined),
            key=lambda pair: (-pair[1], str(self.records[pair[0]].get("id", pair[0]))),
        )[:k]
        return [
            {**self.records[index], "similarity": round(score, 4), "retrieval_mode": self.mode}
            for index, score in ranked
        ]


if __name__ == "__main__":
    retriever = Retriever(Path(__file__).parent / "data" / "past_emails.jsonl")
    query = "My order still hasn't arrived and tracking hasn't updated in days"
    for match in retriever.retrieve(query, k=3):
        print(f"[{match['similarity']}] ({match.get('category')}) {match['body'][:70]}...")
