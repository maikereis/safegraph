"""Builds the text-retrieval corpus: every PDF in a folder to a .txt file, in the right reading order.

Usage: python scripts/build_corpus.py [data/pdfs] [data/corpus]

``pdftotext -layout`` keeps tables intact (WEG Table 8.1 stays one row: frame, bearing, grams, hours) but
splices the two columns of a two-column page line by line, so a sentence from the left column is followed by
one from the right (the ABB manual, ISO Guide 73). Plain ``pdftotext`` keeps the reading order of columns but
breaks table rows apart. So each document is extracted with -layout first, and re-extracted in reading order
when more than ``TWO_COLUMN_SHARE`` of its long lines contain a column gap. The measurement and the mode chosen
are written to corpus_manifest.json, so the corpus can be reproduced and reported.

This replaces scripts/convert_to_txt.sh, which used -layout for everything. Rebuilding the corpus changes the
vector-RAG baseline (and its embedding cache), so do it before a run, never between runs you compare.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

TWO_COLUMN_SHARE = 0.2  # measured: 0.29 ABB manual, 0.42 ISO Guide 73; every other source <= 0.09
_COLUMN_GAP = re.compile(r"[a-z,.;)]\s{6,}[A-Za-z(]")


def two_column_share(text: str) -> float:
    """Share of long lines (> 40 characters) that contain a gap of 6+ spaces between two text runs."""
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 40]
    return sum(bool(_COLUMN_GAP.search(line)) for line in lines) / len(lines) if lines else 0.0


def extract(pdf: Path, layout: bool) -> str:
    """Text of ``pdf`` from pdftotext (poppler-utils), with or without -layout."""
    args = ["pdftotext", *(["-layout"] if layout else []), str(pdf), "-"]
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def main(pdf_dir: Path, out_dir: Path) -> int:
    """Converts every PDF; returns a process exit code."""
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs in {pdf_dir}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for pdf in pdfs:
        text = extract(pdf, layout=True)
        share = two_column_share(text)
        mode = "layout"
        if share > TWO_COLUMN_SHARE:
            text, mode = extract(pdf, layout=False), "reading-order"
        (out_dir / f"{pdf.stem}.txt").write_text(text, encoding="utf-8")
        manifest[pdf.name] = {"mode": mode, "two_column_share": round(share, 3), "characters": len(text)}
        print(f"{pdf.name:40} {mode:14} two-column share {share:.2f}")
    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]]
    sys.exit(main(args[0] if args else Path("data/pdfs"), args[1] if len(args) > 1 else Path("data/corpus")))
