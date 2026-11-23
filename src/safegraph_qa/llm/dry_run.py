"""Null-object ``ChatModel`` used for ``--dry-run``.

Lets every pipeline run its real retrieval and prompt construction without
an LLM call, without pipelines needing a ``dry_run`` flag of their own.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from safegraph_qa.core.models import ChatMessage

DRY_RUN_MODEL_NAME = "dry-run"


class DryRunChatModel:
    """A ``ChatModel`` that never calls anything and returns an empty answer."""

    @property
    def model_name(self) -> str:
        """Always ``"dry-run"``, so saved results are self-describing."""
        return DRY_RUN_MODEL_NAME

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        """Returns an empty string."""
        return ""

    def complete_json(self, messages: Sequence[ChatMessage], schema: Mapping[str, Any]) -> str:
        """Returns an empty string (a dry run generates nothing)."""
        return ""
