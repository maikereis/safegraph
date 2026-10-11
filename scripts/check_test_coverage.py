"""Reports, per test question, whether each retriever puts the facts its expectation needs into the prompt.

Usage: python scripts/check_test_coverage.py [data/questions/test_suite.json] [--corpus-dir data/corpus]
           [--embed-model bge-m3]

A question is "covered" by a retriever when every content pattern of its expectation matches the retrieved
evidence (graph facts, or the top-k chunks by embedding similarity). Patterns that test how the answer is
phrased (answer language, "do not ...", "no source gives a value") are skipped. No chat model is called, but
the vector side needs Ollama with the embedding model. Used to set the
in_graph / not_in_graph tags of the test set, and to show which questions each retriever can answer at all.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from suite_common import LEADING_NO, PT  # noqa: E402

from safegraph_qa.graph_retrieval.retrieval import GraphKnowledgeBase  # noqa: E402
from safegraph_qa.storage import load_questions  # noqa: E402
from safegraph_qa.text_retrieval.embeddings import OllamaEmbedder, build_index  # noqa: E402


def content_patterns(patterns: list[str]) -> list[str]:
    """The patterns that test facts, not phrasing."""
    return [p for p in patterns if p != PT and LEADING_NO not in p and not p.startswith("not (been )?(assessed")]


def covered(patterns: list[str], text: str) -> list[bool]:
    """Whether each pattern matches ``text``."""
    return [bool(re.search(p, text, re.IGNORECASE)) for p in patterns]


def main() -> int:
    """Prints, for every test question, whether graph facts and vector-rag chunks contain its content patterns."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("questions", type=Path, nargs="?", default=Path("data/questions/test_suite.json"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--graph-dir", type=Path, default=Path("."))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--embed-model", default="bge-m3")
    parser.add_argument("--embed-cache", type=Path, default=None, help="default: <corpus-dir>/.embeddings")
    args = parser.parse_args()
    kb = GraphKnowledgeBase.from_directory(args.graph_dir)
    index = build_index(args.corpus_dir, OllamaEmbedder(args.embed_model),
                        args.embed_cache or args.corpus_dir / ".embeddings")
    totals = {"graph": 0, "vector": 0}
    print(f"{'id':4} {'graph':6} {'vector':6} question")
    for question in load_questions(args.questions):
        patterns = content_patterns(list(question.expect.get("default", {}).get("must_include", [])))
        if not patterns:
            print(f"{question.id:4} {'n/a':6} {'n/a':6} {question.text[:80]}")
            continue
        graph_text = "\n".join(f"{f.text} {f.source}" for f in kb.retrieve(question.text).facts)
        vector_text = "\n".join(c.text for c, _ in index.retrieve(question.text, k=args.k))
        g, t = covered(patterns, graph_text), covered(patterns, vector_text)
        totals["graph"] += all(g)
        totals["vector"] += all(t)
        print(f"{question.id:4} {('yes' if all(g) else f'{sum(g)}/{len(g)}'):6} "
              f"{('yes' if all(t) else f'{sum(t)}/{len(t)}'):6} {question.text[:80]}")
    print(f"fully covered: graph {totals['graph']}, vector {totals['vector']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
