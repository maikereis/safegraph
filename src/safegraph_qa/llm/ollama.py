"""Adapter from a local Ollama server's chat API to the ``ChatModel`` port.

Merges the two former ``ollama_client.py`` copies. The graph copy was a strict
superset of the text-RAG copy (it added the top-level ``think`` flag and the
empty-content fallbacks), and the copies had silently drifted apart, so both
pipelines now share this one implementation. A fair comparison needs both
pipelines to talk to the model the same way.

Thinking models (qwen3, qwen3.5, deepseek-r1, ...) may put their output in a
separate reasoning channel instead of ``message.content``:

* Older qwen3 templates wrap reasoning in ``<think>...</think>`` inside
  ``content``; it is stripped.
* Newer templates use a dedicated ``message.thinking`` field and can spend
  the whole budget there, leaving ``content`` empty.
* Reasoning-only releases (e.g. the Qwen3 "Thinking-2507" models, which
  some Ollama ``qwen3`` tags point to) always reason, ignore ``think: false``,
  and have the opening ``<think>`` inserted by the chat template, so
  ``content`` holds the reasoning, a lone ``</think>``, then the answer.
  Everything up to the last ``</think>`` is dropped.

Reasoning is never returned as if it were the answer: metrics would then
score the model's deliberation (which quotes sources and drafts claims)
instead of what a user would read. When generation ends inside the
reasoning -- an unclosed ``<think>``, only a ``thinking`` field, or a
reasoning model cut off by ``num_predict`` -- ``NoFinalAnswerError`` is
raised and the runner records the run as failed.

``think: false`` is sent as a *top-level* request field, because Ollama
ignores it inside ``options`` for qwen3.5 (ollama/ollama#14793, #14502).
The fallbacks below still cover models that ignore the flag anyway.

Reproducibility. Every request sends its sampling settings, ``seed``,
``num_ctx`` and ``num_predict`` explicitly instead of relying on Ollama's
defaults. Reproducibility comes from the fixed seed, not from temperature 0:
Qwen3's model card advises against greedy decoding because it can cause
endless repetition, and an uncapped repetition loop is what made a single
graph-RAG call exceed the HTTP timeout. The defaults are therefore Qwen3's
recommended non-thinking settings (temperature 0.7, top_p 0.8, top_k 20),
and ``num_predict`` caps the answer length so no call can run unbounded.

Ollama truncates an over-long prompt *silently*, which can drop the system
instructions and make a model look as if it ignored them, so each call
records token usage, flags a suspected prompt truncation, and flags an
answer cut off by ``num_predict``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

import requests

from safegraph_qa.core.models import ChatMessage
from safegraph_qa.core.ports import ChatModelUnavailableError

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_SEED = 42
# Largest graph prompt is ~26k characters (~7-8.7k tokens, two-manufacturer comparisons); 14336 leaves room
# for a capped answer without the memory cost of a 16k KV cache, which can
# push a 4B model partly onto the CPU and make every call very slow.
DEFAULT_NUM_CTX = 14336
DEFAULT_NUM_PREDICT = 2048
# Qwen3 recommended sampling for non-thinking mode (model card, "Best Practices").
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.8
DEFAULT_TOP_K = 20
# Conservative characters-per-token used only to *estimate* prompt size before
# trusting Ollama's own count; English technical text is usually ~3.5-4.
_CHARS_PER_TOKEN_ESTIMATE = 3.0
_TRUNCATION_MARGIN = 0.98
EMPTY_RESPONSE_PLACEHOLDER = "(empty response from Ollama -- see stderr warning above)"
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_CLOSE = "</think>"


class NoFinalAnswerError(RuntimeError):
    """Generation ended inside the model's reasoning; there is no answer to score."""


class ChatModelTimeoutError(ChatModelUnavailableError):
    """A single generation exceeded the HTTP timeout.

    Treated like an unreachable backend (the runner stops) because with the
    same settings every remaining call would most likely time out too, and a
    full comparison would otherwise spend hours waiting.
    """


class OllamaChatModel:
    """``ChatModel`` implementation backed by Ollama's ``/api/chat`` endpoint.

    Args:
        model: Ollama model tag, e.g. ``"qwen3:4b"``.
        url: Full URL of the chat endpoint.
        temperature: Sampling temperature. Avoid 0 for Qwen3 (repetition loops);
            use a fixed ``seed`` for reproducibility instead.
        top_p: Nucleus-sampling threshold; ``None`` uses Ollama's default.
        top_k: Top-k sampling; ``None`` uses Ollama's default.
        think: Whether to let the model run its reasoning phase.
        seed: Sampling seed; ``None`` lets Ollama choose (not reproducible).
        num_ctx: Context window in tokens; ``None`` uses Ollama's default,
            which may silently truncate long prompts.
        num_predict: Maximum answer tokens; ``None`` means unlimited, which
            lets a repetition loop run until the timeout.
        timeout_seconds: HTTP timeout per request.
        session: Optional ``requests``-compatible object exposing ``post``;
            injectable for tests.
    """

    def __init__(
        self,
        model: str = "qwen3:4b",
        url: str = DEFAULT_OLLAMA_URL,
        temperature: float = DEFAULT_TEMPERATURE,
        think: bool = False,
        seed: int | None = DEFAULT_SEED,
        num_ctx: int | None = DEFAULT_NUM_CTX,
        num_predict: int | None = DEFAULT_NUM_PREDICT,
        top_p: float | None = DEFAULT_TOP_P,
        top_k: int | None = DEFAULT_TOP_K,
        timeout_seconds: float = 300,
        session: Any = requests,
    ) -> None:
        self._model = model
        self._url = url
        self._temperature = temperature
        self._think = think
        self._seed = seed
        self._num_ctx = num_ctx
        self._num_predict = num_predict
        self._top_p = top_p
        self._top_k = top_k
        self._timeout = timeout_seconds
        self._session = session
        self._server_info: dict[str, Any] | None = None
        self._capabilities: list[str] | None = None
        self._warned_thinking = False
        self.last_usage: dict[str, Any] | None = None

    @property
    def model_name(self) -> str:
        """The Ollama model tag."""
        return self._model

    def set_seed(self, seed: int | None) -> None:
        """Changes the sampling seed for later calls (used to vary seeds per repeat)."""
        self._seed = seed

    @property
    def generation_settings(self) -> dict[str, Any]:
        """Everything needed to reproduce a call, recorded in each result's metadata.

        The Ollama version and model digest are looked up once; they are
        ``None`` if the server does not answer those endpoints.
        """
        if self._server_info is None:
            self._server_info = self._fetch_server_info()
        return {
            "model": self._model,
            "temperature": self._temperature,
            "top_p": self._top_p,
            "top_k": self._top_k,
            "seed": self._seed,
            "num_ctx": self._num_ctx,
            "num_predict": self._num_predict,
            "think": self._think,
            "capabilities": self._model_capabilities(),
            **self._server_info,
        }

    def _model_capabilities(self) -> list[str] | None:
        """The model's capabilities from ``/api/show`` (e.g. ``"thinking"``); ``None`` if unknown."""
        if self._capabilities is None:
            base = self._url.rsplit("/api/", 1)[0]
            try:
                body = self._session.post(f"{base}/api/show", json={"model": self._model}, timeout=10).json()
                capabilities = body.get("capabilities") if isinstance(body, Mapping) else None
                self._capabilities = list(capabilities) if isinstance(capabilities, list) else []
            except Exception:  # noqa: BLE001 -- metadata only; never fail a run over it
                self._capabilities = []
        return self._capabilities or None


    def _fetch_server_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"ollama_version": None, "model_digest": None}
        get = getattr(self._session, "get", None)
        if get is None:
            return info
        base = self._url.rsplit("/api/", 1)[0]
        try:
            info["ollama_version"] = get(f"{base}/api/version", timeout=10).json().get("version")
            for entry in get(f"{base}/api/tags", timeout=10).json().get("models", []):
                if entry.get("name") == self._model or entry.get("model") == self._model:
                    info["model_digest"] = entry.get("digest")
        except Exception:  # noqa: BLE001 -- metadata only; never fail a run over it
            logger.warning("Could not read Ollama version/model digest from %s", base)
        return info

    def complete_json(self, messages: Sequence[ChatMessage], schema: Mapping[str, Any]) -> str:
        """Like ``complete``, but decoding is constrained to JSON matching ``schema``.

        Uses Ollama's ``format`` parameter (grammar-constrained decoding), so
        the output is valid JSON for the schema unless it is cut off by
        ``num_predict``.
        """
        return self._chat(messages, schema)

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        """Sends the messages to Ollama and returns cleaned answer text.

        Raises:
            ChatModelUnavailableError: If the Ollama server cannot be reached.
            requests.HTTPError: If Ollama answers with an HTTP error.
        """
        return self._chat(messages, None)

    def _chat(self, messages: Sequence[ChatMessage], schema: Mapping[str, Any] | None) -> str:
        payload = self._payload(messages)
        if schema is not None:
            payload["format"] = dict(schema)
        try:
            response = self._session.post(self._url, json=payload, timeout=self._timeout)
        except requests.exceptions.Timeout as exc:
            raise ChatModelTimeoutError(
                f"Ollama did not answer within {self._timeout:.0f} s (model {self._model!r}, "
                f"num_ctx={self._num_ctx}, num_predict={self._num_predict}). Run `ollama ps` while a request is "
                "in flight: a CPU/GPU split means the model or its context does not fit in GPU memory "
                "(lower --num-ctx). If it is fully on GPU, the answer is probably long or looping "
                "(lower --num-predict, avoid --temperature 0). Raise --timeout only if generation is "
                "just slow on this machine."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise ChatModelUnavailableError(
                f"Could not reach Ollama at {self._url}. Make sure Ollama is running "
                f"(`ollama serve`) and the model is pulled (`ollama pull {self._model}`)."
            ) from exc
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError:
            logger.error("Ollama returned an error: %s", response.text)
            raise
        data = response.json()
        self.last_usage = self._usage(messages, data)
        raw_content = str((data.get("message") or {}).get("content") or "")
        if _THINK_CLOSE in raw_content and not self._think and not self._warned_thinking:
            self._warned_thinking = True
            logger.warning(
                "model=%r reasoned despite think=false (its output contains </think>); the reasoning is "
                "stripped, but it consumes --num-predict tokens and time. Consider a non-thinking (instruct) "
                "variant of the model, or --think with a larger --num-predict.", self._model,
            )
        # Only a model OBSERVED reasoning inside ``content`` (a lone </think> earlier in this
        # session) is assumed to have been cut off mid-reasoning. Ollama's "thinking" capability
        # is not evidence: the non-thinking qwen3 instruct build reports it too, and treating
        # its long-but-genuine answers as reasoning discarded them.
        if (data.get("done_reason") == "length" and _THINK_CLOSE not in raw_content
                and "<think>" not in raw_content and self._warned_thinking and not self._think):
            raise NoFinalAnswerError(
                f"model={self._model!r} reasons inside its answer and was cut off at "
                f"num_predict={self._num_predict} before finishing its reasoning, so there is no final answer. "
                "Raise --num-predict or use a non-thinking variant of the model."
            )
        return extract_answer(data, self._model)

    def _usage(self, messages: Sequence[ChatMessage], data: Mapping[str, Any]) -> dict[str, Any]:
        """Token usage plus a truncation flag for one call.

        ``prompt_eval_count`` can be *lower* than the prompt size when Ollama
        reuses a cached prefix, so a low count does not prove nothing was cut;
        the character-based estimate covers that case.
        """
        prompt_tokens = data.get("prompt_eval_count")
        estimated = round(sum(len(m.content) for m in messages) / _CHARS_PER_TOKEN_ESTIMATE)
        suspected = False
        if self._num_ctx:
            suspected = estimated > self._num_ctx or (
                isinstance(prompt_tokens, int) and prompt_tokens >= _TRUNCATION_MARGIN * self._num_ctx
            )
        if suspected:
            logger.warning(
                "Prompt may have been truncated: ~%d estimated tokens, Ollama evaluated %s, num_ctx=%s. "
                "Raise --num-ctx before interpreting this answer.",
                estimated, prompt_tokens, self._num_ctx,
            )
        done_reason = data.get("done_reason")
        if done_reason == "length":
            logger.warning("Answer was cut off at num_predict=%s tokens; it may be missing sections.",
                           self._num_predict)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": data.get("eval_count"),
            "estimated_prompt_tokens": estimated,
            "done_reason": done_reason,
            "context_truncation_suspected": suspected,
            "answer_cut_off": done_reason == "length",
        }

    def _payload(self, messages: Sequence[ChatMessage]) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": self._think,
            "options": self._options(),
        }

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": self._temperature}
        if self._seed is not None:
            options["seed"] = self._seed
        if self._num_ctx is not None:
            options["num_ctx"] = self._num_ctx
        if self._num_predict is not None:
            options["num_predict"] = self._num_predict
        if self._top_p is not None:
            options["top_p"] = self._top_p
        if self._top_k is not None:
            options["top_k"] = self._top_k
        return options


def extract_answer(data: Mapping[str, Any], model: str) -> str:
    """Pulls the final answer text out of an Ollama ``/api/chat`` response body.

    Args:
        data: Decoded JSON response.
        model: Model tag, used in messages.

    Returns:
        The answer with reasoning removed: closed ``<think>...</think>``
        blocks, and everything before a lone ``</think>``. An empty response
        becomes ``EMPTY_RESPONSE_PLACEHOLDER``.

    Raises:
        NoFinalAnswerError: If generation ended inside the reasoning (an
            unclosed ``<think>``, or text only in the ``thinking`` field).
    """
    message = data.get("message") or {}
    raw_content = (message.get("content") or "").strip()
    content = _THINK_TAG_RE.sub("", raw_content)
    if _THINK_CLOSE in content:
        content = content.rsplit(_THINK_CLOSE, 1)[1]
    content = content.strip()
    if content and "<think>" not in content:
        return content

    if "<think>" in raw_content:
        raise NoFinalAnswerError(
            f"model={model!r} opened <think> but never closed it: generation ended inside its reasoning "
            "(see done_reason / --num-predict)."
        )
    thinking = (message.get("thinking") or "").strip()
    if thinking:
        raise NoFinalAnswerError(
            f"model={model!r} returned only reasoning (the 'thinking' field) and no answer. "
            "Raise --num-predict, or shorten the prompt."
        )
    logger.warning("model=%r returned an empty response.", model)
    return EMPTY_RESPONSE_PLACEHOLDER
