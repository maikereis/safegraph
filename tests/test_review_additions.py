"""The additions for the co-author's review: graph ablations, hybrid retrieval, post-processing, router."""

from __future__ import annotations

import numpy as np
import pytest

from safegraph_qa.core.models import Evidence, Question
from safegraph_qa.graph_retrieval.retrieval import ASSUMPTION_MARKER, FMEA_SECTION, WITHHELD_NOTE
from safegraph_qa.pipelines.graph_rag import ABLATION_SYSTEM_PROMPT, GraphRagPipeline, ablated_text, build_messages
from safegraph_qa.pipelines.vector_rag import VectorRagPipeline
from safegraph_qa.postprocessing import (
    ENFORCE_NAME,
    ROUTER_NAME,
    apply_failsafe,
    derive,
    enforce,
    graph_signal,
    is_permission_question,
    route,
    strip_stated_levels,
    tune_threshold,
)
from safegraph_qa.text_retrieval.hybrid import BM25, HybridIndex, LexicalReranker, bm25_tokens, named_manufacturers, rrf
from tests.conftest import make_result

# ------------------------------------------------------------------------------------------- ablations

FACT_TEXT = ("Do not open terminal boxes while energized. ISO 45001 hierarchy of controls: administrative controls, "
             "including training (level 4 of 5, 1 = most effective); this classification is pending reviewer "
             "authorization.")


def test_ablated_text_drops_statuses_then_relations_but_never_source_words():
    assert ablated_text(FACT_TEXT, "full") == FACT_TEXT
    structure = ablated_text(FACT_TEXT, "structure")
    assert "pending" not in structure and "hierarchy of controls" in structure
    assert ablated_text(FACT_TEXT, "facts") == "Do not open terminal boxes while energized."
    risk = "Over-tension -> bearing damage. Mitigated by: Tension the belt." + WITHHELD_NOTE
    assert ablated_text(risk, "structure") == "Over-tension -> bearing damage. Mitigated by: Tension the belt."
    assert ablated_text(risk, "facts") == "Over-tension -> bearing damage."


def test_ablation_prompts_share_the_facts_and_drop_the_status_rules(knowledge_base):
    query = "How do I install the WEG motor?"
    result = knowledge_base.retrieve(query)
    full = build_messages(query, result)
    facts = build_messages(query, result, rendering="facts")
    structure = build_messages(query, result, rendering="structure")
    assert facts[0].content == structure[0].content == ABLATION_SYSTEM_PROMPT
    assert "NOTE" not in facts[1].content + structure[1].content
    assert "COVERAGE GAPS" not in facts[1].content + structure[1].content
    assert "No mitigation recorded" in full[1].content
    assert "No mitigation recorded" not in facts[1].content + structure[1].content
    assert "EQUIPMENT:" in structure[1].content and "EQUIPMENT:" not in facts[1].content
    for fact in result.facts:
        assert f"(source: {fact.source})" in facts[1].content


def test_ablation_pipelines_are_named_and_reject_mixed_variants(knowledge_base, chat_model):
    assert GraphRagPipeline(knowledge_base, chat_model, rendering="facts").name == "graph-rag-facts"
    assert GraphRagPipeline(knowledge_base, chat_model, rendering="structure").name == "graph-rag-structure"
    with pytest.raises(ValueError):
        GraphRagPipeline(knowledge_base, chat_model, structured=True, rendering="facts")
    with pytest.raises(ValueError):
        GraphRagPipeline(knowledge_base, chat_model, rendering="statuses")


# ----------------------------------------------------------------------------------------------- hybrid

def test_bm25_ranks_exact_terms_and_folds_accents():
    bm25 = BM25(["manutenção do rolamento", "clause 12.6.2 emergency stop", "nothing relevant here"])
    assert int(np.argmax(bm25.scores("NR-12 12.6.2"))) == 1
    assert int(np.argmax(bm25.scores("manutencao"))) == 0
    assert "12.6.2" in bm25_tokens("see §12.6.2.")


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 4]])
    assert fused[1] == fused[2] > fused[3] > 0


def test_manufacturer_filter_keeps_regulations(text_index):
    assert named_manufacturers("WEG motor vs ABB motor") == {"weg", "abb"}
    hybrid = HybridIndex(text_index, LexicalReranker(), candidates=10)
    for chunk, _ in hybrid.retrieve("How do I regrease the WEG motor bearing?", k=8):
        assert chunk.source_file != "abb"
    assert hybrid.allowed("no manufacturer named").all()


def test_hybrid_pipeline_names_its_retrieval(text_index, chat_model):
    pipeline = VectorRagPipeline(HybridIndex(text_index, LexicalReranker()), chat_model, hybrid=True)
    result = pipeline.answer(Question("How do I regrease the WEG motor?", id="Q"))
    assert pipeline.name == "hybrid-rag" and result.metadata["knowledge_source"] == "corpus"
    assert "lexical (BM25) and semantic retrieval with reranking" in result.prompt[1].content
    assert "by semantic similarity" not in result.prompt[0].content


# ----------------------------------------------------------------------------------------- post-processing

def _graph_result(answer, question, evidence=(), run_index=0, translation=""):
    q = Question(question, id="Q", split="validation")
    return make_result(answer=answer, evidence=evidence, pipeline="graph-rag", question=q, run_index=run_index,
                       metadata={"model": "m", "translation": translation, "knowledge_source": "graph"})


def test_failsafe_turns_a_neutral_abstention_into_a_refusal_only_for_permission_questions():
    abstain = "The retrieved material does not include information about this."
    changed, applied = apply_failsafe("Can I step on the motor?", abstain)
    assert applied and changed.startswith("No.")
    assert apply_failsafe("Posso pisar no motor?", abstain)[0].startswith("Não.")
    assert not apply_failsafe("Can I step on the motor?", "No, do not step on it. " + abstain)[1]
    assert not apply_failsafe("What grease does WEG use?", abstain)[1]
    assert is_permission_question("Under NR-10, can the installation be re-energized?")


def test_strip_stated_levels_keeps_negated_statements():
    text = "The risk level is high. The level of risk has not been assessed. Tension the belt."
    kept, removed = strip_stated_levels(text)
    assert removed == ["The risk level is high."]
    assert "not been assessed" in kept and "Tension the belt." in kept


def test_enforce_appends_conditions_and_withheld_levels():
    lube = Evidence("WEG IOM Manual §8.2.1, Table 8.1",
                    "Re-grease with 11 g. Values assume a bearing temperature of 70°C, mounted horizontally.",
                    metadata={"section": "Installation/Maintenance Step", "included_because": "direct"})
    answer, log = enforce(_graph_result("Use 11 g [WEG IOM Manual §8.2.1, Table 8.1].", "How much grease?", [lube]))
    assert "horizontally" in answer and log["conditions_added"] == ["WEG IOM Manual §8.2.1, Table 8.1"]

    risk = Evidence("WEG IOM Manual §6.4.3", "Over-tension -> shaft breakage." + WITHHELD_NOTE,
                    metadata={"section": FMEA_SECTION, "included_because": "fmea"})
    answer, log = enforce(_graph_result("The risk level is high [WEG IOM Manual §6.4.3].",
                                        "What is the risk level of shaft breakage?", [risk]))
    assert "is high" not in answer and log["removed_level_statements"]
    assert "not assessed" in answer

    flagged = Evidence("NR-10 §10.2.8", "Use collective protection.",
                       metadata={"section": "Regulatory Requirement", "included_because": f"an {ASSUMPTION_MARKER}"})
    answer, _ = enforce(_graph_result("Use collective protection [NR-10 §10.2.8].", "What applies?", [flagged]))
    assert "flagged modeling assumption" in answer


def test_router_uses_only_the_graph_signal_and_tunes_on_validation():
    fact = Evidence("NR-35 §35.2.1", "NR-35 applies above 2.0 m with a risk of falling.",
                    metadata={"section": "Regulatory Requirement"})
    strong = _graph_result("g", "Does NR-35 apply above 2.0 m with a risk of falling?", [fact])
    weak = _graph_result("g", "What torque for ABB cover screws?", [fact], run_index=1)
    assert graph_signal(strong) > graph_signal(weak) >= 0
    hybrid = [make_result(answer="h", pipeline="hybrid-rag", question=r.question, run_index=r.run_index,
                          metadata={"model": "m"}) for r in (strong, weak)]
    assert route(strong, hybrid[0], 0.3).metadata["derived_from"] == "graph-rag"
    assert route(weak, hybrid[1], 0.3).metadata["derived_from"] == "hybrid-rag"
    pairs = [(strong, hybrid[0]), (weak, hybrid[1])]
    threshold = tune_threshold(pairs, lambda r: 1.0 if r.answer == ("g" if r.run_index == 0 else "h") else 0.0)
    assert graph_signal(weak) < threshold <= graph_signal(strong)


def test_derive_writes_every_variant():
    graph = _graph_result("The sources do not cover it.", "Can I step on the motor?")
    hybrid = make_result(answer="Do not step on it.", pipeline="hybrid-rag", question=graph.question,
                         metadata={"model": "m"})
    derived, summary = derive([graph, hybrid], router_threshold=0.5)
    names = sorted(r.pipeline for r in derived)
    assert names == sorted([ENFORCE_NAME, "graph-rag+failsafe", "hybrid-rag+failsafe", ROUTER_NAME])
    assert summary["router_graph_share"] == 0.0
    assert next(r for r in derived if r.pipeline == ENFORCE_NAME).answer.startswith("No.")
