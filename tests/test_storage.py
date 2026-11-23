import json

from safegraph_qa.core.models import ChatMessage, Evidence, PipelineResult, Question
from safegraph_qa.storage import load_questions, load_results, save_results


def test_results_round_trip(tmp_path):
    original = PipelineResult(
        pipeline="graph-rag",
        question=Question("q", id="Q1", expected_manufacturer="ABB", note="n"),
        answer="answer §",
        evidence=(Evidence("NR-10 §10.6.5", "text", 0.5, {"tier": "grounded"}),),
        prompt=(ChatMessage("system", "s"),),
        metadata={"model": "m", "components": ["a"]},
        run_index=2,
        latency_seconds=1.5,
    )
    path = tmp_path / "out" / "results.jsonl"
    save_results([original, PipelineResult.failure("x", Question("q"), "boom")], path)
    loaded = load_results(path)
    assert loaded[0] == original
    assert loaded[1].error == "boom"


def test_load_questions_accepts_objects_and_strings(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"id": "Q1", "text": "a", "expected_manufacturer": "ABB"}, "b"]))
    first, second = load_questions(path)
    assert (first.id, first.expected_manufacturer) == ("Q1", "ABB")
    assert second.id == "b"


def test_shipped_question_set_loads():
    from pathlib import Path

    questions = load_questions(Path(__file__).parents[1] / "data/questions/test_suite.json")
    assert len(questions) == 90
    assert len({q.id for q in questions}) == 90  # ids are unique
    assert sum(q.split == "test" for q in questions) == 60 and sum(q.split == "validation" for q in questions) == 30
    assert [q.expected_manufacturer for q in questions if q.id in ("T09", "T22", "T35")] == [None, None, None]


def test_checkpoint_appends_and_survives_a_line_cut_off_by_a_crash(tmp_path):
    from safegraph_qa.core.models import PipelineResult, Question
    from safegraph_qa.storage import ResultCheckpoint

    checkpoint = ResultCheckpoint(tmp_path / "run" / "results.partial.jsonl")
    assert checkpoint.load() == []
    for qid in ("Q1", "Q2"):
        checkpoint(PipelineResult(pipeline="p", question=Question("q", id=qid), answer=qid))
    with checkpoint.path.open("a", encoding="utf-8") as handle:
        handle.write('{"pipeline": "p", "question": {"te')  # power lost mid-write
    assert [r.answer for r in checkpoint.load()] == ["Q1", "Q2"]
