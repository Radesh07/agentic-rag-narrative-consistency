from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder

# Pathway integration uses HTTP server now, no direct import needed
PATHWAY_AVAILABLE = True  # Always available via HTTP

from .config import EmbeddingConfig, Paths, RetrievalConfig
from .utils import find_book_file, normalize_name


@dataclass(frozen=True)
class RetrievedChunk:
    score: float
    book_file: str
    book_key: str
    chunk_id: int
    text: str


class Retriever:
    def __init__(
        self,
        repo_root: Path,
        embed_cfg: EmbeddingConfig | None = None,
        retrieval_cfg: RetrievalConfig | None = None,
    ):
        self.paths = Paths(repo_root=repo_root)
        self.embed_cfg = embed_cfg or EmbeddingConfig()
        self.retrieval_cfg = retrieval_cfg or RetrievalConfig()

        self.meta = pd.read_csv(self.paths.metadata_csv)
        self.emb = np.load(self.paths.embeddings_npy)
        self.model = SentenceTransformer(self.embed_cfg.model_name)
        
        # Cross-encoder reranker for better precision
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def _single_query_search(self, book_key: str, query: str, top_k: int) -> dict[int, float]:
        """Search with a single query, return {global_idx: score}."""
        mask = self.meta["book_key"].astype(str) == book_key
        if not mask.any():
            return {}

        idxs = np.flatnonzero(mask.to_numpy())
        sub_emb = self.emb[idxs]

        q = self.model.encode([query], normalize_embeddings=True)
        q = np.asarray(q, dtype=np.float32)[0]

        scores = sub_emb @ q
        k = min(top_k, scores.shape[0])
        top_local = np.argpartition(-scores, kth=k - 1)[:k]

        results = {}
        for li in top_local:
            gi = int(idxs[li])
            results[gi] = float(scores[li])
        return results

    def retrieve(
        self, 
        book_name: str, 
        query: str | list[str],  # Can now accept multiple queries
        top_k: int | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.retrieval_cfg.top_k

        book_file = find_book_file(self.paths.books_dir, book_name)
        book_key = normalize_name(book_file.stem)
        mask = self.meta["book_key"].astype(str) == book_key
        if not mask.any():
            raise RuntimeError(f"No chunks indexed for book_name={book_name!r}")

        # Support multi-query retrieval
        if isinstance(query, str):
            queries = [query]
        else:
            queries = query
        
        # Combine results from all queries
        all_results: dict[int, float] = {}
        for q in queries:
            res = self._single_query_search(book_key, q, top_k * 2)
            for gi, score in res.items():
                # Take max score across queries
                all_results[gi] = max(all_results.get(gi, 0), score)
        
        # Sort by score and take top_k
        sorted_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:top_k]

        out: list[RetrievedChunk] = []
        for gi, score in sorted_results:
            row = self.meta.iloc[gi]
            out.append(
                RetrievedChunk(
                    score=score,
                    book_file=str(row["book_file"]),
                    book_key=str(row["book_key"]),
                    chunk_id=int(row["chunk_id"]),
                    text=str(row["text"]),
                )
            )
        return out

    def retrieve_and_rerank(
        self,
        book_name: str,
        query: str | list[str],
        initial_k: int = 50,  # Retrieve this many first
        final_k: int = 5      # Rerank to this many
    ) -> list[RetrievedChunk]:
        """
        Two-stage retrieval:
        1. Fast vector search for initial_k chunks
        2. Cross-encoder reranking to get final_k best chunks
        """
        # Stage 1: Fast vector retrieval
        initial_chunks = self.retrieve(book_name, query, top_k=initial_k)
        
        if not initial_chunks:
            return []
        
        # Build query string for reranking
        if isinstance(query, list):
            query_str = " ".join(query)
        else:
            query_str = query
        
        # Stage 2: Cross-encoder reranking
        pairs = [(query_str, chunk.text) for chunk in initial_chunks]
        rerank_scores = self.reranker.predict(pairs)
        
        # Sort by rerank score and take top final_k
        scored_chunks = list(zip(initial_chunks, rerank_scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # Update scores and return top final_k
        reranked = []
        for chunk, new_score in scored_chunks[:final_k]:
            reranked.append(RetrievedChunk(
                score=float(new_score),
                book_file=chunk.book_file,
                book_key=chunk.book_key,
                chunk_id=chunk.chunk_id,
                text=chunk.text
            ))
        
        return reranked


class PathwayRetriever:
    """
    Retriever that uses Pathway VectorStore HTTP server for retrieval.
    Same interface as Retriever for drop-in replacement.
    """
    def __init__(
        self,
        repo_root: Path,
        pathway_host: str = "127.0.0.1",
        pathway_port: int = 8765,
    ):
        import requests
        self.session = requests.Session()
        self.base_url = f"http://{pathway_host}:{pathway_port}"
        self.paths = Paths(repo_root=repo_root)
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    def retrieve(
        self, 
        book_name: str, 
        query: str | list[str],
        top_k: int = 20
    ) -> list[RetrievedChunk]:
        """Query Pathway VectorStoreServer via HTTP."""
        if isinstance(query, list):
            query = " ".join(query)
        
        # Query Pathway VectorStoreServer's /v1/retrieve endpoint
        import requests
        try:
            response = requests.post(
                f"{self.base_url}/v1/retrieve",
                json={"query": query, "k": top_k},
                timeout=30
            )
            results = response.json()
        except Exception as e:
            print(f"Pathway query failed: {e}, trying fallback...")
            # Fallback to old format
            try:
                response = requests.post(
                    self.base_url,
                    json={"query": query, "k": top_k},
                    timeout=30
                )
                results = response.json()
            except:
                return []
        
        book_file = find_book_file(self.paths.books_dir, book_name)
        book_key = normalize_name(book_file.stem)
        
        out = []
        for i, doc in enumerate(results):
            # Handle both new VectorStoreServer format and old format
            if isinstance(doc, dict):
                text = doc.get("text", doc.get("chunk", ""))
                score = doc.get("dist", doc.get("score", 1.0 - (i * 0.01)))
            else:
                text = str(doc)
                score = 1.0 - (i * 0.01)
            out.append(RetrievedChunk(
                score=float(score),
                book_file=str(book_file),
                book_key=book_key,
                chunk_id=i,
                text=text
            ))
        return out
    
    def retrieve_and_rerank(
        self,
        book_name: str,
        query: str | list[str],
        initial_k: int = 50,
        final_k: int = 5
    ) -> list[RetrievedChunk]:
        """Two-stage retrieval with Pathway + cross-encoder reranking."""
        initial_chunks = self.retrieve(book_name, query, top_k=initial_k)
        
        if not initial_chunks:
            return []
        
        query_str = " ".join(query) if isinstance(query, list) else query
        
        pairs = [(query_str, chunk.text) for chunk in initial_chunks]
        rerank_scores = self.reranker.predict(pairs)
        
        scored_chunks = list(zip(initial_chunks, rerank_scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        reranked = []
        for chunk, new_score in scored_chunks[:final_k]:
            reranked.append(RetrievedChunk(
                score=float(new_score),
                book_file=chunk.book_file,
                book_key=chunk.book_key,
                chunk_id=chunk.chunk_id,
                text=chunk.text
            ))
        
        return reranked


def get_retriever(repo_root: Path, use_pathway: bool = False) -> Retriever | PathwayRetriever:
    """Factory function to get the appropriate retriever."""
    if use_pathway:
        return PathwayRetriever(repo_root)
    return Retriever(repo_root)

