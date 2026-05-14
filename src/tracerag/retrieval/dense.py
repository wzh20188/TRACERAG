from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from tracerag.retrieval.bm25 import Document


@dataclass
class DenseSearchResult:
    doc_id: str
    score: float
    rank: int
    text: str
    source_type: str


class DenseIndex:
    def __init__(
        self,
        documents: list[Document],
        model_name_or_path: str,
        batch_size: int = 32,
        embedding_cache_path: str | None = None,
    ):
        self.documents = documents
        self.doc_store = {doc.doc_id: doc for doc in documents}
        self.model = SentenceTransformer(model_name_or_path)
        self.batch_size = batch_size
        self.embedding_cache_path = Path(embedding_cache_path) if embedding_cache_path else None
        self.doc_embeddings = self._load_or_encode_documents()
        self.doc_id_to_index = {doc.doc_id: idx for idx, doc in enumerate(self.documents)}

    def _encode_documents(self) -> np.ndarray:
        texts = [doc.text for doc in self.documents]
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)

    def _load_or_encode_documents(self) -> np.ndarray:
        if self.embedding_cache_path and self.embedding_cache_path.exists():
            return np.load(self.embedding_cache_path).astype(np.float32)
        embeddings = self._encode_documents()
        if self.embedding_cache_path:
            self.embedding_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.embedding_cache_path, embeddings)
        return embeddings

    def search(self, query: str, top_k: int) -> list[dict]:
        query_embedding = self.encode_query(query)
        scores = self.doc_embeddings @ query_embedding
        top_indices = np.argsort(-scores)[:top_k]
        results: list[dict] = []
        for rank, index in enumerate(top_indices, start=1):
            doc = self.documents[int(index)]
            results.append(
                {
                    "doc_id": doc.doc_id,
                    "score": float(scores[int(index)]),
                    "rank": rank,
                    "text": doc.text,
                    "source_type": doc.source_type,
                }
            )
        return results

    def encode_query(self, query: str) -> np.ndarray:
        return self.model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].astype(np.float32)

    def rerank_candidates(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        query_embedding = self.encode_query(query)
        rescored: list[dict] = []
        for item in candidates:
            doc_index = self.doc_id_to_index.get(item["doc_id"])
            if doc_index is None:
                continue
            dense_score = float(self.doc_embeddings[doc_index] @ query_embedding)
            updated = dict(item)
            updated["score"] = dense_score
            rescored.append(updated)
        rescored.sort(key=lambda row: row["score"], reverse=True)
        for rank, item in enumerate(rescored[:top_k], start=1):
            item["rank"] = rank
        return rescored[:top_k]


def resolve_dense_model_path(model_name_or_path: str) -> str:
    candidate = Path(model_name_or_path)
    if candidate.exists():
        return str(candidate)
    return model_name_or_path
