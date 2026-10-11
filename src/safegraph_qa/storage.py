"""File I/O for question sets (JSON) and run results (JSON Lines).

Results are stored one per line so long runs can be inspected while in
progress and re-evaluated later with new metrics, without new LLM calls.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from safegraph_qa.core.models import ChatMessage, Evidence, PipelineResult, Question

logger = logging.getLogger(__name__)


def load_questions(path: Path) -> list[Question]:
    """Reads a question set.

    The file is a JSON list of objects with ``text`` and optional ``id``,
    ``expected_manufacturer``, ``note``, ``category``, ``expect``, ``sources``
    and ``verified`` (see ``Question``); bare strings are also accepted.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Question(text=item) if isinstance(item, str) else Question(**item) for item in raw]


def result_to_dict(result: PipelineResult) -> dict[str, Any]:
    """Converts a result to JSON-compatible primitives."""
    return dataclasses.asdict(result)


def result_from_dict(data: dict[str, Any]) -> PipelineResult:
    """Inverse of ``result_to_dict``."""
    return PipelineResult(
        pipeline=data["pipeline"],
        question=Question(**data["question"]),
        answer=data["answer"],
        evidence=tuple(Evidence(**e) for e in data.get("evidence", ())),
        prompt=tuple(ChatMessage(**m) for m in data.get("prompt", ())),
        metadata=data.get("metadata", {}),
        run_index=data.get("run_index", 0),
        latency_seconds=data.get("latency_seconds"),
        error=data.get("error"),
    )


def save_results(results: Iterable[PipelineResult], path: Path) -> None:
    """Writes results as JSON Lines, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result_to_dict(result), ensure_ascii=False) + "\n")


class ResultCheckpoint:
    """Appends each result to a JSON Lines file the moment it exists, flushed to disk.

    If the machine crashes or restarts mid-run, every finished run is on disk;
    a line cut off by the crash is skipped when the file is read back.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, result: PipelineResult) -> None:
        """Appends ``result`` and forces it to disk."""
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result_to_dict(result), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def load(self) -> list[PipelineResult]:
        """The results saved so far (none if the file does not exist); an incomplete last line is ignored."""
        if not self.path.exists():
            return []
        results = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    results.append(result_from_dict(json.loads(line)))
                except (json.JSONDecodeError, TypeError, KeyError):
                    logger.warning("Skipping an incomplete line in %s (written during a crash?)", self.path)
        return results


def load_results(path: Path) -> list[PipelineResult]:
    """Reads results written by ``save_results``."""
    with path.open(encoding="utf-8") as handle:
        return [result_from_dict(json.loads(line)) for line in handle if line.strip()]
