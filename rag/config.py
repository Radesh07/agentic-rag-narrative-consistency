from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    repo_root: Path

    @property
    def books_dir(self) -> Path:
        return self.repo_root / "Books"

    @property
    def data_dir(self) -> Path:
        return self.repo_root / ".data"

    @property
    def chunks_csv(self) -> Path:
        return self.data_dir / "chunks.csv"

    @property
    def embeddings_npy(self) -> Path:
        return self.data_dir / "chunk_embeddings.npy"

    @property
    def metadata_csv(self) -> Path:
        return self.data_dir / "chunk_metadata.csv"


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 2200
    overlap_chars: int = 300


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 25  # Increased for better evidence coverage in long novels


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-mpnet-base-v2"  # Better quality than MiniLM


@dataclass(frozen=True)
class GroqConfig:
    model: str = "llama-3.1-8b-instant"
    temperature: float = 0.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class GeminiConfig:
    model: str = "gemma-3-12b-it"
    temperature: float = 0.0
