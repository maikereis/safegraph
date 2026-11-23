"""Validate the SafeGraph ontology against its SHACL shapes.

Usage (from the repository root):

    uv run --group shapes python scripts/validate_shapes.py
    # or: pip install pyshacl && python scripts/validate_shapes.py [GRAPH_DIR]

Exits 0 when the graph conforms, 1 otherwise, printing every violation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pyshacl
import rdflib

SHAPES = Path("data/shapes/safegraph-shapes.ttl")


def main(graph_dir: Path) -> int:
    """Loads ``graph_dir/data/ontology/*.ttl`` and validates it."""
    data = rdflib.Graph()
    files = sorted((graph_dir / "data/ontology").glob("*.ttl"))
    if not files:
        print(f"No .ttl files under {graph_dir / 'data/ontology'}", file=sys.stderr)
        return 1
    for path in files:
        data.parse(path, format="turtle")
    shapes = rdflib.Graph().parse(graph_dir / SHAPES, format="turtle")
    conforms, _, report = pyshacl.validate(data, shacl_graph=shapes, inference="rdfs")
    print(report)
    return 0 if conforms else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")))
