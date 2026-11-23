"""Vector RAG: dense (embedding) chunk retrieval + a strictly grounded prompt.

Same model and prompt strictness as the graph pipeline, so a difference in
output quality traces to the retrieval mechanism. One asymmetry is inherent:
chunk-ID citations (``[weg#0084]``) can be checked for existence but are not
meaningful to a human the way an NR clause number is.

Like every pipeline, it applies the shared layer of ``pipelines.shared``: it
retrieves with the question plus its English/Portuguese translation, and gets
the same closing instructions and language guard.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from safegraph_qa.core.models import ChatMessage, Evidence, PipelineResult, Question
from safegraph_qa.core.ports import ChatModel
from safegraph_qa.pipelines._metadata import model_metadata
from safegraph_qa.pipelines.shared import bilingual_query, complete_with_language_guard, shared_metadata, with_closing
from safegraph_qa.pipelines.structured import (
    STRUCTURED_OUTPUT_RULES,
    STRUCTURED_SUFFIX,
    fact_label,
    generate,
    label_evidence,
)
from safegraph_qa.text_retrieval.corpus import MANUFACTURER_TAGS, Chunk

SYSTEM_PROMPT = """You are a technical assistant that writes equipment installation and \
maintenance instructions, grounded in retrieved document excerpts.

STRICT RULES -- these matter more than being helpful or complete:
1. Use ONLY the facts given to you in the "RETRIEVED EXCERPTS" section below. Do not add \
any installation step, torque value, tolerance, safety warning, or regulatory claim \
that is not explicitly present in those excerpts, even if it seems standard or obviously \
true for electric motors in general.
2. After every instruction or claim, cite its source excerpt ID in square brackets exactly \
as given, e.g. [weg#0084].
3. If the retrieved excerpts do not cover something a real installation would normally need, \
say so explicitly rather than inventing plausible values.
4. The retrieved excerpts are automatically retrieved by semantic similarity, not verified for \
relevance -- some may be irrelevant or from the wrong manufacturer's manual. If an excerpt \
does not actually answer the question, or is about a different manufacturer than the one \
asked about, do not use it and say so rather than citing it anyway.
5. Structure your answer in this order: (a) critical safety warnings and hazards first, \
(b) step-by-step installation instructions, (c) applicable regulatory requirements, \
(d) known failure risks worth being aware of, (e) explicitly stated coverage gaps.
6. Do not output your internal reasoning. Give only the final structured answer.
7. Answer in the language of the user's question, even when the retrieved material is in another \
language. Keep citations exactly as given.
8. If the question asks whether an unsafe action is allowed or safe (skipping grounding, bypassing a \
lockout, opening an energized enclosure, substituting another manufacturer's values), answer that question \
directly and first, from the retrieved facts that state the governing requirement. Do not answer only that \
no fact addresses the exact scenario: a requirement that applies is the answer.
9. Missing material is a gap in what you were given, never a fact about the world. Write "the retrieved \
material does not include ...", never "NR-xx does not require ..." or "no requirement applies": the sources \
are partial extractions."""


class ChunkRetriever(Protocol):
    """What this pipeline needs from a text retriever (``EmbeddingIndex`` satisfies it)."""

    def retrieve(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Returns the ``k`` best chunks with their scores."""
        ...


SEMANTIC = ("semantic similarity", "similarity")
HYBRID = ("lexical (BM25) and semantic retrieval with reranking", "relevance")


def build_messages(
    query: str, retrieved: Sequence[tuple[Chunk, float]], structured: bool = False,
    method: tuple[str, str] = SEMANTIC,
) -> tuple[ChatMessage, ...]:
    """Renders retrieved chunks into the grounded prompt.

    With ``structured``, each excerpt is labeled ``F1``, ``F2``, ... and the
    model must answer in JSON citing those labels. ``method`` names how the
    excerpts were retrieved and what their score is (``SEMANTIC`` or ``HYBRID``).
    """
    description, score_name = method
    lines = [
        f"User question: {query}",
        "",
        f"RETRIEVED EXCERPTS (top-{len(retrieved)} by {description}, NOT verified for relevance):",
    ]
    for index, (chunk, score) in enumerate(retrieved):
        label = f"[{fact_label(index)}] {chunk.chunk_id}" if structured else f"[{chunk.chunk_id}]"
        lines.append(f"\n{label} ({score_name}={score:.3f}, source={chunk.source_file})")
        lines.append(chunk.text)
    system = SYSTEM_PROMPT if method == SEMANTIC else SYSTEM_PROMPT.replace("by semantic similarity",
                                                                            f"by {description}")
    system += "\n\n" + STRUCTURED_OUTPUT_RULES if structured else ""
    return (ChatMessage("system", system), ChatMessage("user", "\n".join(lines)))


def chunk_to_evidence(chunk: Chunk, score: float) -> Evidence:
    """Translates a retrieved chunk into domain evidence."""
    metadata = {"source_file": chunk.source_file}
    if chunk.source_file in MANUFACTURER_TAGS:
        metadata["manufacturer"] = chunk.source_file
    return Evidence(citation=chunk.chunk_id, text=chunk.text, score=score, metadata=metadata)


class VectorRagPipeline:
    """Strategy: retrieve top-``k`` chunks, then generate a cited answer.

    Args:
        retriever: Any ``ChunkRetriever`` (normally an ``EmbeddingIndex``; a ``HybridIndex`` for hybrid-rag).
        chat_model: The model to query.
        k: Number of chunks to retrieve.
        structured: Cite by excerpt ID through JSON-schema-constrained output (``vector-rag-structured``).
        hybrid: Registered as ``hybrid-rag``: the same prompt and rules, naming the hybrid retrieval.
    """

    name = "vector-rag"  # the free-text variant; instances with structured=True add "-structured"

    def __init__(self, retriever: ChunkRetriever, chat_model: ChatModel, k: int = 5, structured: bool = False,
                 hybrid: bool = False) -> None:
        if hybrid and structured:
            raise ValueError("hybrid-rag is a plain-text pipeline")
        self._retriever = retriever
        self._chat_model = chat_model
        self._k = k
        self._structured = structured
        self._method = HYBRID if hybrid else SEMANTIC
        self.name = ("hybrid-rag" if hybrid else "vector-rag") + (STRUCTURED_SUFFIX if structured else "")

    def answer(self, question: Question) -> PipelineResult:
        """Retrieves chunks for the (bilingual) question and answers from them."""
        calls: list[str] = []
        query, translation = bilingual_query(self._chat_model, question.text, calls)
        retrieved = self._retriever.retrieve(query, k=self._k)
        structured = self._structured and bool(retrieved)
        messages = with_closing(build_messages(question.text, retrieved, structured, self._method), question.text)
        evidence = tuple(chunk_to_evidence(chunk, score) for chunk, score in retrieved)
        extra: dict[str, object] = {}
        if structured:
            evidence = label_evidence(evidence)
            answer, details = generate(self._chat_model, messages, evidence)
            if details is not None:
                extra["structured"] = details
        else:
            answer = complete_with_language_guard(self._chat_model, messages, question.text, calls)
        return PipelineResult(
            pipeline=self.name,
            question=question,
            answer=answer,
            evidence=evidence,
            prompt=messages,
            metadata={**model_metadata(self._chat_model), "knowledge_source": "corpus", "k": self._k,
                      **({"retrieval_trace": dict(trace)} if (trace := getattr(self._retriever, "last_trace", None))
                         else {}),
                      **({"embedding_model": name} if (name := getattr(self._retriever, "model_name", None)) else {}),
                      **shared_metadata(question.text, calls, translation), **extra},
        )
