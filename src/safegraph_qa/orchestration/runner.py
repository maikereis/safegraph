"""Executes pipelines over questions and collects standardized results.

The runner only sees the ``QAPipeline`` interface. It adds what no individual
pipeline should own: timing, repeat numbering, and error isolation.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.core.ports import ChatModelUnavailableError, QAPipeline

logger = logging.getLogger(__name__)


@dataclass
class RunBatch:
    """Results of a runner invocation.

    Attributes:
        results: One result per (question, repeat, pipeline) actually attempted.
        aborted_reason: Set when the run stopped early because the LLM backend
            became unreachable; remaining runs were not attempted.
    """

    results: list[PipelineResult] = field(default_factory=list)
    aborted_reason: str | None = None


class PipelineRunner:
    """Runs pipelines one question at a time.

    Args:
        clock: Monotonic clock in seconds; injectable for tests.
        before_repeat: Optional callback run with the repeat index before each
            repeat's runs, e.g. to give every repeat its own sampling seed.
            The runner stays provider-agnostic: it never knows what the
            callback changes.
        on_result: Optional callback given every result as soon as it exists,
            e.g. to append it to a checkpoint file, so a crash of the machine
            loses at most the run in progress.
        pause_seconds: Idle time after each run, to give the hardware a rest
            during long runs. Not counted in any latency.
        sleep: Sleep function; injectable for tests.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.perf_counter,
        before_repeat: Callable[[int], None] | None = None,
        on_result: Callable[[PipelineResult], None] | None = None,
        pause_seconds: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock = clock
        self._before_repeat = before_repeat
        self._on_result = on_result
        self._pause = pause_seconds
        self._sleep = sleep

    def run_one(self, pipeline: QAPipeline, question: Question, run_index: int = 0) -> PipelineResult:
        """Runs one pipeline on one question, timing it and capturing errors.

        Raises:
            ChatModelUnavailableError: Propagated so callers can stop early.
        """
        started = self._clock()
        try:
            result = pipeline.answer(question)
        except ChatModelUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 -- one failing run must not sink a comparison
            logger.exception("Pipeline %r failed on question %r", pipeline.name, question.id)
            result = PipelineResult.failure(pipeline.name, question, f"{type(exc).__name__}: {exc}")
        elapsed = self._clock() - started
        return dataclasses.replace(result, run_index=run_index, latency_seconds=elapsed)

    def run(self, pipelines: Sequence[QAPipeline], questions: Sequence[Question], repeats: int = 1,
            done: Mapping[tuple[str, str, int], PipelineResult] | None = None) -> RunBatch:
        """Runs every pipeline on every question, ``repeats`` times each.

        Pipelines are interleaved per question and repeat, so all pipelines
        see the same conditions at roughly the same time.

        Args:
            pipelines: Strategies to compare.
            questions: Questions to ask each pipeline.
            repeats: Runs per (pipeline, question); several runs expose
                stochastic models whose single-sample quality is misleading.
            done: Results already obtained (from a checkpoint), keyed by
                ``result_key``; they are kept, in order, and not run again.

        Returns:
            The collected results, possibly partial if the backend went away.
        """
        if repeats < 1:
            raise ValueError("repeats must be at least 1")
        batch = RunBatch()
        done = done or {}
        for question in questions:
            for run_index in range(repeats):
                if self._before_repeat is not None:
                    self._before_repeat(run_index)
                for pipeline in pipelines:
                    previous = done.get((pipeline.name, question.id, run_index))
                    if previous is not None:
                        batch.results.append(previous)
                        continue
                    logger.info("%s | %s | run %d/%d", pipeline.name, question.id, run_index + 1, repeats)
                    try:
                        result = self.run_one(pipeline, question, run_index)
                    except ChatModelUnavailableError as exc:
                        batch.results.append(
                            PipelineResult.failure(pipeline.name, question, str(exc), run_index=run_index)
                        )
                        batch.aborted_reason = str(exc)
                        logger.error("LLM backend unreachable -- aborting remaining runs: %s", exc)
                        return batch
                    batch.results.append(result)
                    if self._on_result is not None:
                        self._on_result(result)
                    if self._pause > 0:
                        self._sleep(self._pause)
        return batch


def result_key(result: PipelineResult) -> tuple[str, str, int]:
    """Identifies one run: ``(pipeline, question id, repeat index)``."""
    return result.pipeline, result.question.id, result.run_index
