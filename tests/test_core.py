from safegraph_qa.core.models import PipelineResult, Question, manufacturer_key


def test_question_id_defaults_to_text():
    assert Question("What is NR-12?").id == "What is NR-12?"
    assert Question("x", id="Q1").id == "Q1"


def test_failure_result_is_not_successful():
    result = PipelineResult.failure("graph-rag", Question("q"), "boom", run_index=2)
    assert not result.succeeded
    assert (result.answer, result.error, result.run_index) == ("", "boom", 2)


def test_manufacturer_key_normalizes_labels():
    assert manufacturer_key("WEG S.A.") == "weg"
    assert manufacturer_key("ABB") == "abb"
