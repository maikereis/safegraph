"""Graph retrieval bounded context: SafeGraph ontology loading, retrieval, diagnostics."""

from safegraph_qa.graph_retrieval.retrieval import (
    Fact,
    GraphKnowledgeBase,
    RetrievalResult,
    load_graph,
    retrieve,
)

__all__ = ["Fact", "GraphKnowledgeBase", "RetrievalResult", "load_graph", "retrieve"]
