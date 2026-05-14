from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class Document:
    doc_id: str
    text: str
    source_type: str = "pubmed_abstract"


class BM25Index:
    def __init__(self, documents: Iterable[Document], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = list(documents)
        self.doc_tokens: dict[str, list[str]] = {}
        self.doc_sets: dict[str, set[str]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.doc_term_freqs: dict[str, Counter[str]] = {}
        self.doc_store: dict[str, Document] = {}
        self.inverted_df: defaultdict[str, int] = defaultdict(int)
        self.avg_doc_len = 0.0
        self._build()

    def _build(self) -> None:
        total_len = 0
        for doc in self.documents:
            tokens = tokenize(doc.text)
            term_freq = Counter(tokens)
            self.doc_tokens[doc.doc_id] = tokens
            self.doc_sets[doc.doc_id] = set(tokens)
            self.doc_lengths[doc.doc_id] = len(tokens)
            self.doc_term_freqs[doc.doc_id] = term_freq
            self.doc_store[doc.doc_id] = doc
            total_len += len(tokens)
            for token in term_freq:
                self.inverted_df[token] += 1
        self.avg_doc_len = total_len / max(len(self.documents), 1)

    def _idf(self, token: str) -> float:
        doc_freq = self.inverted_df.get(token, 0)
        total_docs = len(self.documents)
        return math.log(1 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))

    def search(self, query: str, top_k: int) -> list[dict]:
        query_tokens = tokenize(query)
        scores: list[tuple[str, float]] = []
        for doc in self.documents:
            score = 0.0
            term_freq = self.doc_term_freqs[doc.doc_id]
            doc_len = self.doc_lengths[doc.doc_id]
            for token in query_tokens:
                tf = term_freq.get(token, 0)
                if tf == 0:
                    continue
                idf = self._idf(token)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * doc_len / max(self.avg_doc_len, 1e-6))
                score += idf * numerator / denominator
            scores.append((doc.doc_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        results: list[dict] = []
        for rank, (doc_id, score) in enumerate(scores[:top_k], start=1):
            doc = self.doc_store[doc_id]
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "score": float(score),
                    "rank": rank,
                    "text": doc.text,
                    "source_type": doc.source_type,
                }
            )
        return results
