from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from tracerag.retrieval.bm25 import Document


def _resolve_local_snapshot(model_name_or_path: str) -> str:
    candidate = Path(model_name_or_path)
    if candidate.exists():
        return str(candidate)
    return model_name_or_path


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class MedCPTIndex:
    def __init__(
        self,
        documents: list[Document],
        query_model_name_or_path: str,
        article_model_name_or_path: str,
        batch_size: int = 16,
        embedding_cache_path: str | None = None,
        device: str = "cuda",
    ):
        self.documents = documents
        self.doc_store = {doc.doc_id: doc for doc in documents}
        self.batch_size = batch_size
        self.embedding_cache_path = Path(embedding_cache_path) if embedding_cache_path else None
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")

        query_path = _resolve_local_snapshot(query_model_name_or_path)
        article_path = _resolve_local_snapshot(article_model_name_or_path)
        self.query_tokenizer = AutoTokenizer.from_pretrained(query_path, local_files_only=Path(query_path).exists())
        self.article_tokenizer = AutoTokenizer.from_pretrained(article_path, local_files_only=Path(article_path).exists())
        self.query_model = AutoModel.from_pretrained(query_path, local_files_only=Path(query_path).exists()).to(self.device).eval()
        self.article_model = AutoModel.from_pretrained(article_path, local_files_only=Path(article_path).exists()).to(self.device).eval()

        self.doc_embeddings = self._load_or_encode_documents()

    def _encode_texts(self, texts: list[str], tokenizer, model) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch_texts = texts[start : start + self.batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.no_grad():
                outputs = model(**encoded)
            pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            batches.append(pooled.cpu().numpy())
        return np.concatenate(batches, axis=0).astype(np.float32)

    def _load_or_encode_documents(self) -> np.ndarray:
        if self.embedding_cache_path and self.embedding_cache_path.exists():
            return np.load(self.embedding_cache_path).astype(np.float32)
        texts = [doc.text for doc in self.documents]
        embeddings = self._encode_texts(texts, self.article_tokenizer, self.article_model)
        if self.embedding_cache_path:
            self.embedding_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.embedding_cache_path, embeddings)
        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode_texts([query], self.query_tokenizer, self.query_model)[0]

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
