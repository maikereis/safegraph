"""Model metadata every pipeline records next to its answer."""

from __future__ import annotations

from typing import Any

from safegraph_qa.core.ports import ChatModel


def model_metadata(chat_model: ChatModel) -> dict[str, Any]:
    """Model name, generation settings and token usage of the call just made.

    Call it *after* ``chat_model.complete``: ``usage`` describes the most
    recent call. ``generation`` and ``usage`` are optional on the
    ``ChatModel`` port, so fakes and the dry-run model simply omit them.
    """
    metadata: dict[str, Any] = {"model": chat_model.model_name}
    settings = getattr(chat_model, "generation_settings", None)
    if settings:
        metadata["generation"] = dict(settings)
    usage = getattr(chat_model, "last_usage", None)
    if usage:
        metadata["usage"] = dict(usage)
    return metadata
