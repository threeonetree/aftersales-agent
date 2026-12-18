"""A gold-free, frozen-corpus retrieval target with explicit baseline settings."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi


def cjk_bigrams(text):
    tokens = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text.lower()):
        tokens.extend([part] if not re.search(r"[\u4e00-\u9fff]", part) else
                      list(part) + [part[i:i + 2] for i in range(len(part) - 1)])
    return tokens or ["__empty__"]


class FrozenRetriever:
    """BM25 baseline or optional isolated Chroma/vector + RRF, not the live UI index."""
    def __init__(self, chunks, *, strategy="bm25", tokenizer="cjk-bigram-v1", embedding=None):
        if strategy not in {"bm25", "vector", "hybrid"} or tokenizer not in {"cjk-bigram-v1", "whitespace-v1"}:
            raise ValueError("Unknown retrieval configuration")
        self.chunks = chunks
        self.strategy = strategy
        self.tokenizer = tokenizer
        self.tokenize = cjk_bigrams if tokenizer == "cjk-bigram-v1" else str.split
        self.bm25 = BM25Okapi([self.tokenize(c["text"]) or ["__empty__"] for c in chunks])
        self.vector = None
        self.by_id = {c["id"]: c for c in chunks}
        if strategy != "bm25":
            if embedding is None:
                raise ValueError("Vector retrieval requires an explicitly configured embedding client")
            from langchain_chroma import Chroma
            from langchain_core.documents import Document
            from uuid import uuid4
            self.vector = Chroma(collection_name="eval_" + uuid4().hex, embedding_function=embedding)
            try:
                for start in range(0, len(chunks), 20):
                    group = chunks[start:start + 20]
                    self.vector.add_documents([Document(page_content=c["text"], metadata={"chunk_id": c["id"]}) for c in group],
                                              ids=[c["id"] for c in group])
            except Exception:
                self.close()
                raise

    def retrieve(self, question, k=3):
        scores = self.bm25.get_scores(self.tokenize(question))
        lexical = sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunks[i]["id"]))
        if self.strategy == "bm25":
            return [self.chunks[i] for i in lexical[:k]]
        vector_ids = [d.metadata["chunk_id"] for d in self.vector.similarity_search(question, k=max(k, 10))]
        if self.strategy == "vector":
            return [self.by_id[i] for i in vector_ids[:k]]
        fused, representatives = {}, {}
        for ranking in ([self.by_id[i] for i in vector_ids], [self.chunks[i] for i in lexical[:5]]):
            for rank, chunk in enumerate(ranking):
                # Match the application's text-level RRF deduplication and k=60.
                key = chunk["text"]
                fused[key] = fused.get(key, 0) + 1 / (60 + rank + 1)
                representatives[key] = chunk
        return [representatives[key] for key in sorted(fused, key=lambda key: -fused[key])[:k]]

    def close(self):
        if self.vector is not None:
            self.vector.delete_collection()
            self.vector = None
