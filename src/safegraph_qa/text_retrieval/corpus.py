"""Corpus loading and chunking for the vector RAG pipeline.

Fixed-size, overlapping word-window chunks of the plain-text extractions of
the documents SafeGraph was built from: WEG manual, ABB manual,
NR-06/10/12/20, and ISO Guide 73 / ISO 31000 / IEC 31010 / ISO 45001.

The ISO/IEC documents inform SafeGraph's ontology *schema* rather than its
instance-level facts, so the graph has no path to surface their content.
They are included by default because restricting the corpus to the graph's
instance-level sources is a separate methodological choice. Pass
``exclude_tags=STANDARD_TAGS`` to ``load_corpus`` for that stricter comparison.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Filenames that carry no textual hint at all. Checked first, case-sensitively;
# ordinary renames (WEG_manual.txt, weg.txt, ...) never need an entry here.
FILENAME_TAGS_FALLBACK: dict[str, str] = {
    "3GZF500730-85 Rev H ML_05_LQP_en.txt": "abb",
}

MANUFACTURER_TAGS: tuple[str, ...] = ("weg", "abb")  # checked in this order

# Matched as "nr" + code after all separators are stripped, so NR-06.txt,
# nr_06.txt, NR06.txt and NR-06-atualizada-2022-1.txt all resolve to "nr06".
NR_CODES: tuple[str, ...] = ("01", "05", "06", "07", "09", "10", "11", "12", "15", "17", "20", "26", "35")

STANDARD_CODES: dict[str, str] = {
    "31000": "iso31000",
    "31010": "iso31010",
    "45001": "iso45001",
    "guide73": "guide73",
}
STANDARD_TAGS: frozenset[str] = frozenset(STANDARD_CODES.values())

CHUNK_WORDS = 200
CHUNK_OVERLAP = 50
MIN_CHUNK_WORDS = 20


@dataclass(frozen=True)
class Chunk:
    """A retrievable window of corpus text.

    Attributes:
        chunk_id: Canonical tag plus window index, e.g. ``"weg#0007"``.
        source_file: Canonical tag of the source document, e.g. ``"weg"``.
        text: The chunk's words joined by single spaces.
    """

    chunk_id: str
    source_file: str
    text: str


def detect_tag(filename: str) -> str | None:
    """Maps a corpus filename to its canonical tag.

    Args:
        filename: Bare file name, e.g. ``"NR-06-atualizada-2022-1.txt"``.

    Returns:
        A tag such as ``"weg"``, ``"abb"``, ``"nr06"`` or ``"iso31000"``, or
        ``None`` if no known pattern matches.
    """
    if filename in FILENAME_TAGS_FALLBACK:
        return FILENAME_TAGS_FALLBACK[filename]

    lowered = filename.lower()
    tokens = set(re.split(r"[^a-z0-9]+", lowered))
    concatenated = re.sub(r"[^a-z0-9]", "", lowered)

    for manufacturer in MANUFACTURER_TAGS:
        if manufacturer in tokens:
            return manufacturer
    for code in NR_CODES:
        if f"nr{code}" in concatenated:
            return f"nr{code}"
    for code, tag in STANDARD_CODES.items():
        if code in concatenated:
            return tag
    return None


def word_windows(words: list[str], size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> Iterator[list[str]]:
    """Yields overlapping windows of ``size`` words, advancing by ``size - overlap``."""
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield words[start : start + size]
        if start + size >= len(words):
            break


def chunk_text(tag: str, text: str) -> list[Chunk]:
    """Splits one document into chunks, dropping trailing scraps under 20 words."""
    chunks = []
    for index, window in enumerate(word_windows(text.split())):
        if len(window) < MIN_CHUNK_WORDS:
            continue
        chunks.append(Chunk(chunk_id=f"{tag}#{index:04d}", source_file=tag, text=" ".join(window)))
    return chunks


def load_corpus(corpus_dir: Path, exclude_tags: Collection[str] = ()) -> list[Chunk]:
    """Chunks every recognized ``.txt`` file in ``corpus_dir``.

    Args:
        corpus_dir: Directory of plain-text extractions.
        exclude_tags: Tags to leave out, e.g. ``STANDARD_TAGS``.

    Returns:
        All chunks, in filename order. Unrecognized files are skipped with a
        warning; an empty result is logged as an error.
    """
    paths = sorted(corpus_dir.glob("*.txt")) if corpus_dir.exists() else []
    chunks: list[Chunk] = []
    unrecognized: list[str] = []

    for path in paths:
        tag = detect_tag(path.name)
        if tag is None:
            unrecognized.append(path.name)
        elif tag not in exclude_tags:
            chunks.extend(chunk_text(tag, path.read_text(errors="ignore")))

    if unrecognized:
        logger.warning(
            "%d .txt file(s) not recognized (no weg/abb/nrXX/31000/31010/45001/guide73 "
            "pattern matched) -- rename them or add an entry to FILENAME_TAGS_FALLBACK: %s",
            len(unrecognized),
            unrecognized,
        )
    if not chunks:
        logger.error(
            "No recognized corpus files found in %s. .txt files present: %s",
            corpus_dir,
            [p.name for p in paths] or "(none)",
        )
    return chunks
