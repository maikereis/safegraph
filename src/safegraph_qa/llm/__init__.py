"""LLM access: adapters implementing the ``ChatModel`` port."""

from safegraph_qa.llm.dry_run import DryRunChatModel
from safegraph_qa.llm.ollama import OllamaChatModel

__all__ = ["DryRunChatModel", "OllamaChatModel"]
