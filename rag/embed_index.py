from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .config import EmbeddingConfig, Paths


def build_embeddings(repo_root: Path, embed_cfg: EmbeddingConfig | None = None) -> tuple[Path, Path]:
    paths = Paths(repo_root=repo_root)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    embed_cfg = embed_cfg or EmbeddingConfig()

    chunks = pd.read_csv(paths.chunks_csv)
    texts = chunks["text"].astype(str).tolist()

    model = SentenceTransformer(embed_cfg.model_name)
    emb = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
    emb = np.asarray(emb, dtype=np.float32)

    np.save(paths.embeddings_npy, emb)

    meta = chunks[["book_file", "book_key", "chunk_id", "text"]].copy()
    meta.to_csv(paths.metadata_csv, index=False)
    return paths.embeddings_npy, paths.metadata_csv
