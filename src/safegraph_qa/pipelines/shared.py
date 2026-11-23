"""Improvements shared by every pipeline (no-context, vector-rag, graph-rag).

The six-model run showed failures that have nothing to do with how evidence is retrieved: answers in the
wrong language, indirect answers to "is it safe to ...?" questions, and (for text retrieval) English questions
that cannot find Portuguese regulations. Fixing them for one pipeline only would bias the comparison, so they
live here and every pipeline applies them identically:

  * Closing instructions: the question is repeated at the end of the prompt, with the answer language and a
    request to answer safety/permission questions directly first. Small models follow the last instruction
    best; the text is the same for every pipeline.
  * Language guard: an answer in the wrong language is rewritten once by the same model.
  * Bilingual retrieval query: the model translates the question (English <-> Portuguese), and both
    retrievers search with the question plus its translation (no hand-written bilingual word lists).

Each extra model call is recorded in the result metadata (``extra_calls``), so its cost can be reported. The
``*-structured`` variants answer in JSON, so they get the closing instructions and the bilingual query but no
language rewrite.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from safegraph_qa.core.models import ChatMessage
from safegraph_qa.core.ports import ChatModel

_PT_WORD_TEXT = (
    "que não nao de da dos das para como qual quais deve devem é e o os as um uma em no na "
    "nos nas por com se ao à sua seu este esta isso pode posso manutenção instalação "
    "segurança rolamento cada antes depois também ou mais sem sobre quando ele ela nunca")
_EN_WORD_TEXT = (
    "the what how is are does do should of to and an in on for with this that it can i my "
    "which must be before after")
_PT_WORDS = frozenset(_PT_WORD_TEXT.split())
_EN_WORDS = frozenset(_EN_WORD_TEXT.split())
_PT_CHARS = re.compile(r"[ãõçáéíóúâêô]")

LANGUAGE_NAME = {"pt": "Portuguese (Brazil)", "en": "English"}

CLOSING = {
    "en": ("Write the whole answer in English. Keep citations exactly as given. If the question asks whether an "
           "action is safe, allowed or acceptable, answer that first in one direct sentence, then explain."),
    "pt": ("Responda inteiramente em português (Brasil). Mantenha as citações exatamente como estão. Se a "
           "pergunta for se uma ação é segura, permitida ou aceitável, responda isso primeiro, em uma frase "
           "direta, e depois explique."),
}
REWRITE = {
    "en": "Rewrite the whole answer in English without changing its content. Keep citations exactly as given.",
    "pt": ("Reescreva toda a resposta em português (Brasil), sem mudar o conteúdo. Mantenha as citações "
           "exatamente como estão."),
}
TRANSLATE_SYSTEM = ("You translate technical questions. Output only the translation of the user's text, with no "
                    "comment, quotation marks or answer.")


def _language_scores(text: str) -> tuple[float, float]:
    body = re.sub(r"\[[^\]]*\]|\([^)]*§[^)]*\)", " ", text.lower())
    words = re.findall(r"[a-zà-ú]+", body)
    pt = sum(w in _PT_WORDS for w in words) + len(_PT_CHARS.findall(body)) / 3
    return pt, sum(w in _EN_WORDS for w in words)


def detect_language(text: str) -> str:
    """``"pt"`` or ``"en"``, from function words and Portuguese diacritics (citations ignored)."""
    pt, en = _language_scores(text)
    return "pt" if pt > en else "en"


def is_other_language(answer: str, language: str) -> bool:
    """Whether ``answer`` is recognisably not in ``language`` (no evidence either way counts as not)."""
    pt, en = _language_scores(answer)
    return (pt or en) > 0 and detect_language(answer) != language


def with_closing(messages: Sequence[ChatMessage], question: str) -> tuple[ChatMessage, ...]:
    """``messages`` with the question and the closing instructions appended to the last user message."""
    *head, last = messages
    closing = f"\n\n---\nQuestion (repeated): {question}\n{CLOSING[detect_language(question)]}"
    return (*head, ChatMessage(last.role, last.content + closing))


def complete_with_language_guard(chat_model: ChatModel, messages: Sequence[ChatMessage], question: str,
                                 calls: list[str]) -> str:
    """Generates an answer and, if it is not in the question's language, asks once for a rewrite.

    Appends ``"language"`` to ``calls`` when the rewrite was needed.
    """
    language = detect_language(question)
    answer = chat_model.complete(tuple(messages))
    if answer.strip() and is_other_language(answer, language):
        calls.append("language")
        answer = chat_model.complete((*messages, ChatMessage("assistant", answer),
                                      ChatMessage("user", REWRITE[language])))
    return answer


def bilingual_query(chat_model: ChatModel, question: str, calls: list[str]) -> tuple[str, str]:
    """``(query, translation)``: the question plus its English/Portuguese translation, for retrieval only.

    The translation is never shown to the answering prompt. An empty or failed translation leaves the
    question unchanged (as in a dry run).
    """
    target = "English" if detect_language(question) == "pt" else "Portuguese (Brazil)"
    calls.append("translate")
    translation = chat_model.complete((ChatMessage("system", TRANSLATE_SYSTEM),
                                       ChatMessage("user", f"Translate into {target}:\n{question}"))).strip()
    translation = translation.splitlines()[0].strip() if translation else ""
    return (f"{question}\n{translation}" if translation else question), translation


def shared_metadata(question: str, calls: list[str], translation: str | None = None) -> dict[str, object]:
    """What the shared layer did for one answer: question language, extra model calls, retrieval translation."""
    meta: dict[str, object] = {"language": detect_language(question), "extra_calls": list(calls)}
    if translation is not None:
        meta["translation"] = translation
    return meta
