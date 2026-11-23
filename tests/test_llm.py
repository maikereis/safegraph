import pytest
import requests

from safegraph_qa.core.models import ChatMessage
from safegraph_qa.core.ports import ChatModelUnavailableError
from safegraph_qa.llm.dry_run import DryRunChatModel
from safegraph_qa.llm.ollama import EMPTY_RESPONSE_PLACEHOLDER, OllamaChatModel, extract_answer


class FakeResponse:
    def __init__(self, body, status_ok=True):
        self._body = body
        self._ok = status_ok
        self.text = "error body"

    def raise_for_status(self):
        if not self._ok:
            raise requests.exceptions.HTTPError("500")

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def post(self, url, json, timeout):
        self.calls.append((url, json, timeout))
        if self.error:
            raise self.error
        return self.response


MESSAGES = [ChatMessage("system", "s"), ChatMessage("user", "u")]


def test_sends_think_flag_at_top_level():
    session = FakeSession(FakeResponse({"message": {"content": "ok"}}))
    model = OllamaChatModel(model="m", url="http://x/api/chat", temperature=0.5, session=session)
    assert model.complete(MESSAGES) == "ok"
    url, payload, _ = session.calls[0]
    assert url == "http://x/api/chat"
    assert payload["think"] is False and "think" not in payload["options"]
    assert payload["options"]["temperature"] == 0.5
    assert payload["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_connection_error_becomes_unavailable():
    session = FakeSession(error=requests.exceptions.ConnectionError())
    with pytest.raises(ChatModelUnavailableError, match="ollama pull m"):
        OllamaChatModel(model="m", session=session).complete(MESSAGES)


def test_http_error_propagates():
    session = FakeSession(FakeResponse({}, status_ok=False))
    with pytest.raises(requests.exceptions.HTTPError):
        OllamaChatModel(session=session).complete(MESSAGES)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"content": "<think>hmm</think>\nAnswer"}, "Answer"),
        # Thinking-2507 style: the template opens <think>, the output only closes it
        ({"content": "We are given a user question...\nLet's plan.\n</think>\n\nFinal answer [S1]"},
         "Final answer [S1]"),
        ({"content": "Plain answer, no reasoning"}, "Plain answer, no reasoning"),
        ({"content": None}, EMPTY_RESPONSE_PLACEHOLDER),
    ],
)
def test_extract_answer_returns_only_the_final_answer(message, expected):
    assert extract_answer({"message": message}, "m") == expected


@pytest.mark.parametrize(
    "message",
    [
        {"content": "<think>never closed"},
        {"content": "", "thinking": "reasoning only"},
        {"content": "<think>a</think> answer then <think>again, unclosed"},
    ],
)
def test_reasoning_is_never_returned_as_the_answer(message):
    from safegraph_qa.llm.ollama import NoFinalAnswerError

    with pytest.raises(NoFinalAnswerError):
        extract_answer({"message": message}, "m")


def test_dry_run_model_returns_empty_answer():
    model = DryRunChatModel()
    assert model.complete(MESSAGES) == "" and model.model_name == "dry-run"


class FakeSessionWithGet(FakeSession):
    def get(self, url, timeout):
        body = {"version": "0.12.3"} if url.endswith("/api/version") else {
            "models": [{"name": "m", "digest": "sha256:abc"}]}
        return FakeResponse(body)


def test_sends_seed_and_num_ctx_and_omits_them_when_unset():
    session = FakeSession(FakeResponse({"message": {"content": "ok"}}))
    OllamaChatModel(model="m", seed=7, num_ctx=4096, session=session).complete(MESSAGES)
    OllamaChatModel(model="m", seed=None, num_ctx=None, session=session).complete(MESSAGES)
    # each option can be switched off individually
    OllamaChatModel(model="m", seed=None, num_ctx=None, num_predict=None, top_p=None, top_k=None,
                    session=session).complete(MESSAGES)
    assert session.calls[1][1]["options"] == {"temperature": 0.7, "num_predict": 2048, "top_p": 0.8, "top_k": 20}
    assert session.calls[2][1]["options"] == {"temperature": 0.7}
    assert session.calls[0][1]["options"] == {
        "temperature": 0.7, "seed": 7, "num_ctx": 4096, "num_predict": 2048, "top_p": 0.8, "top_k": 20}
    assert session.calls[1][1]["options"] == {"temperature": 0.7, "num_predict": 2048, "top_p": 0.8, "top_k": 20}


def test_records_usage_and_flags_suspected_truncation(caplog):
    body = {"message": {"content": "ok"}, "prompt_eval_count": 4090, "eval_count": 12, "done_reason": "stop"}
    model = OllamaChatModel(model="m", num_ctx=4096, session=FakeSession(FakeResponse(body)))
    model.complete(MESSAGES)
    assert model.last_usage["prompt_tokens"] == 4090 and model.last_usage["completion_tokens"] == 12
    assert model.last_usage["context_truncation_suspected"] is True
    assert "may have been truncated" in caplog.text


def test_estimate_flags_truncation_even_when_ollama_reports_few_tokens():
    long_messages = [ChatMessage("system", "x" * 30_000), ChatMessage("user", "u")]
    body = {"message": {"content": "ok"}, "prompt_eval_count": 50}  # e.g. a cached prefix
    model = OllamaChatModel(model="m", num_ctx=4096, session=FakeSession(FakeResponse(body)))
    model.complete(long_messages)
    assert model.last_usage["context_truncation_suspected"] is True


def test_generation_settings_include_server_version_and_digest():
    model = OllamaChatModel(model="m", url="http://x/api/chat", seed=3, session=FakeSessionWithGet())
    settings = model.generation_settings
    assert settings["seed"] == 3 and settings["num_ctx"] == 14336 and settings["think"] is False
    assert settings["num_predict"] == 2048 and settings["top_p"] == 0.8 and settings["top_k"] == 20
    assert settings["ollama_version"] == "0.12.3" and settings["model_digest"] == "sha256:abc"
    model.set_seed(4)
    assert model.generation_settings["seed"] == 4


def test_timeout_stops_the_run_with_guidance():
    from safegraph_qa.llm.ollama import ChatModelTimeoutError

    session = FakeSession(error=requests.exceptions.ReadTimeout())
    with pytest.raises(ChatModelUnavailableError) as info:
        OllamaChatModel(model="m", timeout_seconds=5, session=session).complete(MESSAGES)
    assert isinstance(info.value, ChatModelTimeoutError)
    assert "ollama ps" in str(info.value) and "--num-ctx" in str(info.value)


def test_answer_cut_off_at_num_predict_is_flagged(caplog):
    body = {"message": {"content": "partial"}, "eval_count": 2048, "done_reason": "length"}
    model = OllamaChatModel(model="m", session=FakeSession(FakeResponse(body)))
    model.complete(MESSAGES)
    assert model.last_usage["answer_cut_off"] is True
    assert "cut off" in caplog.text



class ShowAwareSession(FakeSession):
    """Answers /api/show with the given capabilities and chat calls with the given response."""

    def __init__(self, response, capabilities):
        super().__init__(response)
        self.capabilities = capabilities

    def post(self, url, json, timeout):
        if url.endswith("/api/show"):
            return FakeResponse({"capabilities": self.capabilities})
        return super().post(url, json, timeout)


def test_cut_off_counts_as_mid_reasoning_only_after_reasoning_was_observed():
    from safegraph_qa.llm.ollama import NoFinalAnswerError

    reasoned = FakeResponse({"message": {"content": "thinking...</think>Answer"}, "done_reason": "stop"})
    cut = FakeResponse({"message": {"content": "We are given a user question..."}, "done_reason": "length"})
    model = OllamaChatModel(model="m", session=FakeSession(reasoned))
    assert model.complete(MESSAGES) == "Answer"
    model._session = FakeSession(cut)
    with pytest.raises(NoFinalAnswerError, match="cut off"):
        model.complete(MESSAGES)


def test_thinking_capability_alone_does_not_discard_a_long_answer():
    body = {"message": {"content": "A long but genuine answer [S1]"}, "done_reason": "length"}
    model = OllamaChatModel(model="m", session=ShowAwareSession(FakeResponse(body), ["completion", "thinking"]))
    assert model.complete(MESSAGES) == "A long but genuine answer [S1]"
    assert model.last_usage["answer_cut_off"] is True


def test_non_reasoning_model_cut_off_keeps_its_partial_answer():
    body = {"message": {"content": "Partial answer [S1]"}, "done_reason": "length"}
    model = OllamaChatModel(model="m", session=ShowAwareSession(FakeResponse(body), ["completion"]))
    assert model.complete(MESSAGES) == "Partial answer [S1]"
    assert model.last_usage["answer_cut_off"] is True


def test_warns_once_when_a_model_reasons_despite_think_false(caplog):
    body = {"message": {"content": "reasoning</think>Answer"}, "done_reason": "stop"}
    model = OllamaChatModel(model="m", session=FakeSession(FakeResponse(body)))
    assert model.complete(MESSAGES) == "Answer"
    model.complete(MESSAGES)
    assert caplog.text.count("reasoned despite think=false") == 1


def test_complete_json_sends_the_schema_as_format():
    session = FakeSession(FakeResponse({"message": {"content": '{"claims": []}'}}))
    schema = {"type": "object"}
    assert OllamaChatModel(model="m", session=session).complete_json(MESSAGES, schema) == '{"claims": []}'
    assert session.calls[0][1]["format"] == schema
    assert "format" not in OllamaChatModel(model="m", session=session)._payload(MESSAGES)
