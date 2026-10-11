#!/bin/bash
# Kept for old instructions: the corpus is now built by scripts/build_corpus.py, which extracts two-column PDFs
# in reading order (see its docstring). Usage: bash scripts/convert_to_txt.sh [data/pdfs] [data/corpus]
exec python3 "$(dirname "$0")/build_corpus.py" "$@"
