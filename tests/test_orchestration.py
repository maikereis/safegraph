import itertools

import pytest

from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.core.ports import ChatModelUnavailableError
from safegraph_qa.orchestration.runner import PipelineRunner

QUESTIONS = [Question("q1", id="Q1"), Question("q2", id="Q2")]


class EchoPipeline:
    def __init__(self, name):
        self.name = name

    def answer(self, question):
        return PipelineResult(pipeline=self.name, question=question, answer=f"{self.name}:{question.id}")


class FailingPipeline:
    name = "broken"

    def __init__(self, error):
        self.error = error

    def answer(self, question):
        raise self.error


def fake_clock():
    ticks = itertools.count(0.0, 0.5)
    return lambda: next(ticks)


def test_runs_every_pipeline_question_and_repeat_interleaved():
    batch = PipelineRunner(clock=fake_clock()).run([EchoPipeline("a"), EchoPipeline("b")], QUESTIONS, repeats=2)
    order = [(r.question.id, r.run_index, r.pipeline) for r in batch.results]
    assert order == [("Q1", 0, "a"), ("Q1", 0, "b"), ("Q1", 1, "a"), ("Q1", 1, "b"),
                     ("Q2", 0, "a"), ("Q2", 0, "b"), ("Q2", 1, "a"), ("Q2", 1, "b")]
    assert all(r.latency_seconds == 0.5 for r in batch.results)
    assert batch.aborted_reason is None


def test_pipeline_errors_are_recorded_not_raised():
    batch = PipelineRunner().run([FailingPipeline(RuntimeError("bad")), EchoPipeline("ok")], QUESTIONS)
    failed = [r for r in batch.results if not r.succeeded]
    assert len(failed) == 2 and failed[0].error == "RuntimeError: bad"
    assert sum(r.succeeded for r in batch.results) == 2


def test_unreachable_backend_aborts_with_partial_results():
    pipelines = [EchoPipeline("ok"), FailingPipeline(ChatModelUnavailableError("down"))]
    batch = PipelineRunner().run(pipelines, QUESTIONS)
    assert batch.aborted_reason == "down"
    assert [(r.pipeline, r.succeeded) for r in batch.results] == [("ok", True), ("broken", False)]


def test_run_one_propagates_unavailable():
    with pytest.raises(ChatModelUnavailableError):
        PipelineRunner().run_one(FailingPipeline(ChatModelUnavailableError("down")), QUESTIONS[0])


def test_repeats_must_be_positive():
    with pytest.raises(ValueError):
        PipelineRunner().run([EchoPipeline("a")], QUESTIONS, repeats=0)


def test_before_repeat_runs_once_per_repeat_with_its_index():
    seen = []
    PipelineRunner(before_repeat=seen.append).run([EchoPipeline("a"), EchoPipeline("b")], QUESTIONS, repeats=2)
    assert seen == [0, 1, 0, 1]  # per question, per repeat; never per pipeline


def test_every_result_is_handed_over_as_it_is_produced_and_pauses_follow_each_run():
    seen, sleeps = [], []
    PipelineRunner(clock=fake_clock(), on_result=seen.append, pause_seconds=2.0, sleep=sleeps.append).run(
        [EchoPipeline("a")], QUESTIONS)
    assert [r.answer for r in seen] == ["a:Q1", "a:Q2"] and sleeps == [2.0, 2.0]


def test_resumed_runs_keep_done_results_in_order_and_run_only_the_rest():
    from safegraph_qa.orchestration.runner import result_key

    first = PipelineRunner(clock=fake_clock()).run([EchoPipeline("a"), EchoPipeline("b")], QUESTIONS).results
    done = {result_key(r): r for r in first[:3]}  # crashed after three answers
    seen = []
    batch = PipelineRunner(clock=fake_clock(), on_result=seen.append).run(
        [EchoPipeline("a"), EchoPipeline("b")], QUESTIONS, done=done)
    assert [result_key(r) for r in batch.results] == [result_key(r) for r in first]
    assert batch.results[:3] == first[:3] and [result_key(r) for r in seen] == [("b", "Q2", 0)]
