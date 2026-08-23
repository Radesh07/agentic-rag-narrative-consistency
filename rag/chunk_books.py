from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pathway as pw

from .config import ChunkingConfig, Paths
from .utils import iter_paragraphs, normalize_name


def chunk_text(text: str, cfg: ChunkingConfig) -> list[dict]:
    # Chunk by paragraphs into sliding windows by char length.
    paras = list(iter_paragraphs(text))
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    def flush():
        nonlocal cur, cur_len
        if cur:
            chunks.append("\n\n".join(cur).strip())
        cur = []
        cur_len = 0

    for p in paras:
        if cur_len + len(p) + 2 <= cfg.max_chars:
            cur.append(p)
            cur_len += len(p) + 2
        else:
            flush()
            cur.append(p)
            cur_len = len(p)

    flush()

    # add overlap by taking tail of previous chunk
    out: list[dict] = []
    prev_tail = ""
    for idx, c in enumerate(chunks):
        if prev_tail:
            merged = (prev_tail + "\n\n" + c).strip()
        else:
            merged = c
        prev_tail = merged[-cfg.overlap_chars :] if cfg.overlap_chars > 0 else ""
        out.append({"chunk_id": idx, "text": merged})
    return out


def build_chunks(repo_root: Path, chunk_cfg: ChunkingConfig | None = None) -> Path:
    paths = Paths(repo_root=repo_root)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    chunk_cfg = chunk_cfg or ChunkingConfig()

    records: list[dict] = []
    for book_path in sorted(paths.books_dir.glob("*.txt")):
        book_text = book_path.read_text(encoding="utf-8", errors="ignore")
        book_key = normalize_name(book_path.stem)
        for c in chunk_text(book_text, chunk_cfg):
            records.append(
                {
                    "book_file": str(book_path),
                    "book_key": book_key,
                    "chunk_id": c["chunk_id"],
                    "text": c["text"],
                    "chunk_cfg": str(asdict(chunk_cfg)),
                }
            )

    if not records:
        raise RuntimeError(f"No chunks created from {paths.books_dir}")

    # Meaningful Pathway usage: represent chunks as a Pathway table and persist.
    df = pd.DataFrame.from_records(records)
    table = pw.debug.table_from_pandas(df)
    out_df = pw.debug.table_to_pandas(table)

    out_path = paths.chunks_csv
    out_df.to_csv(out_path, index=False)
    return out_path
