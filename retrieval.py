"""
Retrieval over the historical dataset (data/past_emails.jsonl).

Given a new incoming email, finds the top-k most similar past tickets by
TF-IDF cosine similarity over (subject + body) text, and returns their
(email, reply_sent) pairs. These become few-shot examples in the generation
prompt -- this is the "grounding" step: the model isn't just told to write a
good reply in the abstract, it's shown 2-3 real past tickets in the same
category/situation and the actual reply that was sent, so tone, structure,
and resolution style come from real precedent rather than the model's
generic instincts.

Why TF-IDF and not embeddings: this dataset is small (tens of records) and
the vocabulary is narrow (support-ticket language), so TF-IDF cosine
similarity is plenty discriminative, has zero API cost/latency, and needs no
extra dependency beyond scikit-learn. See README for the trade-off discussion
against a real embedding-based retriever or fine-tuning.

Usage:
    from retrieval import Retriever
    r = Retriever("data/past_emails.jsonl")
    matches = r.retrieve(incoming_email_text, k=3)
"""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, past_emails_path):
        self.records = [json.loads(l) for l in open(past_emails_path)]
        corpus = [r["body"] for r in self.records]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query_text, k=3, same_category=None):
        """Returns top-k past records most similar to query_text, each with
        a similarity score. If same_category is given, restricts candidates
        to that category first (simulates a real system that would at least
        filter by ticket type/tag before ranking by content similarity)."""
        candidates = self.records
        candidate_idx = list(range(len(self.records)))
        if same_category:
            candidate_idx = [i for i, r in enumerate(self.records) if r["category"] == same_category]
            if not candidate_idx:
                candidate_idx = list(range(len(self.records)))

        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.matrix[candidate_idx]).flatten()
        ranked = sorted(zip(candidate_idx, sims), key=lambda x: -x[1])[:k]
        return [
            {**self.records[i], "similarity": round(float(s), 3)}
            for i, s in ranked
        ]


if __name__ == "__main__":
    # quick manual smoke test
    r = Retriever(Path(__file__).parent / "data" / "past_emails.jsonl")
    test_query = "My order still hasn't arrived and tracking hasn't updated in days, I need it soon"
    matches = r.retrieve(test_query, k=3)
    for m in matches:
        print(f"[{m['similarity']}] ({m['category']}) {m['body'][:70]}...")
