from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


def normalize_name(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def find_book_file(books_dir: Path, book_name: str) -> Path:
    target = normalize_name(book_name)
    candidates = list(books_dir.glob("*.txt"))
    if not candidates:
        raise FileNotFoundError(f"No .txt files found under {books_dir}")

    # best-effort normalization match
    scored: list[tuple[int, Path]] = []
    for p in candidates:
        n = normalize_name(p.stem)
        score = 0
        if n == target:
            score += 100
        if target in n or n in target:
            score += 10
        # token overlap
        tset = set(target.split())
        nset = set(n.split())
        score += len(tset & nset)
        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_path = scored[0]
    if best_score <= 0:
        raise FileNotFoundError(
            f"Could not match book_name={book_name!r} to a file in {books_dir}"
        )
    return best_path


_sentence_split_re = re.compile(r"(?<=[.!?])\s+\n*|+")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in _sentence_split_re.split(text) if p.strip()]
    # de-noise very short fragments
    return [p for p in parts if len(p) >= 12]


def iter_paragraphs(text: str) -> Iterable[str]:
    for p in re.split(r"\n\s*\n+", text):
        p = re.sub(r"\s+", " ", p).strip()
        if p:
            yield p
