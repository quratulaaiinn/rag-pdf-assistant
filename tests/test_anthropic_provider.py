import json

import anthropic
import httpx2
import pytest

from llm.anthropic_provider import MAX_TOKENS, AnthropicProvider
from llm.base import LLMError, ToolCall
from schemas import LLMAnswer
from tools import TOOL_DEFINITIONS

TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "search_documents", "input": {"query": "revenue", "top_k": 3}}


def message(*content, stop_reason="end_turn"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "test-model", "content": list(content),
            "stop_reason": stop_reason, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}


def text(value):
    return {"type": "text", "text": value}


@pytest.fixture
def api():
    """A real Anthropic client whose HTTP calls go to canned replies instead of the network."""
    state = {"replies": [], "bodies": []}

    def handler(request):
        state["bodies"].append(json.loads(request.content))
        reply = state["replies"].pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx2.Response(status, json=body)

    provider = AnthropicProvider(api_key="test-key", model="test-model")
    provider.client = anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    state["provider"] = provider
    return state


def test_tool_call_round_trip(api):
    provider = api["provider"]
    api["replies"] = [
        (200, message(text("Let me search."), TOOL_USE, stop_reason="tool_use")),
        (200, message(text("Done."))),
    ]
    messages = provider.start_conversation("How did revenue change?")

    calls = provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS, require_tool=True)
    assert calls == [ToolCall(name="search_documents", arguments={"query": "revenue", "top_k": 3}, id="toolu_1")]

    result = {"chunks": [{"chunk_id": "d:2:0", "text": "Revenue grew."}]}
    provider.add_tool_results(messages, [(calls[0], result)])
    assert provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS) == []

    first, second = api["bodies"]
    assert (first["model"], first["max_tokens"], first["system"]) == ("test-model", MAX_TOKENS, "find text")
    assert first["messages"] == [{"role": "user", "content": "How did revenue change?"}]
    assert first["tools"] == [{
        "name": "search_documents",
        "description": TOOL_DEFINITIONS[0]["description"],
        "input_schema": TOOL_DEFINITIONS[0]["parameters"],
    }]
    # The assistant turn goes back unchanged; the tool result follows in the next user message.
    assistant, tool_results = second["messages"][1], second["messages"][2]
    assert assistant["role"] == "assistant"
    assert [block["type"] for block in assistant["content"]] == ["text", "tool_use"]
    assert assistant["content"][1]["id"] == "toolu_1"
    assert tool_results == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": json.dumps(result), "is_error": False}],
    }


def test_error_results_are_flagged(api):
    messages = []
    call = ToolCall(name="search_documents", arguments={}, id="toolu_1")

    api["provider"].add_tool_results(messages, [(call, {"error": "Invalid arguments"})])

    assert messages[0]["content"][0]["is_error"] is True


def test_first_turn_requires_a_tool_and_later_turns_do_not(api):
    provider = api["provider"]
    api["replies"] = [(200, message(TOOL_USE, stop_reason="tool_use")), (200, message(text("Done.")))]
    messages = provider.start_conversation("q")

    provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS, require_tool=True)
    provider.add_tool_results(messages, [(ToolCall("search_documents", {}, "toolu_1"), {"chunks": []})])
    provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS, require_tool=False)

    assert [body["tool_choice"] for body in api["bodies"]] == [{"type": "any"}, {"type": "auto"}]


def test_structured_final_answer(api):
    raw = '{"answer": "Revenue grew.", "answer_found": true, "cited_chunk_ids": ["d:2:0"]}'
    api["replies"] = [(200, message(text(raw)))]

    assert api["provider"].generate("answer rules", "Context: ...", LLMAnswer) == raw

    body = api["bodies"][0]
    assert body["system"] == "answer rules"
    assert body["messages"] == [{"role": "user", "content": "Context: ..."}]
    assert "tools" not in body
    output_format = body["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    assert output_format["schema"]["additionalProperties"] is False
    assert output_format["schema"]["required"] == ["answer", "answer_found", "cited_chunk_ids"]


def test_empty_final_answer_raises(api):
    api["replies"] = [(200, message())]

    with pytest.raises(LLMError, match="no text"):
        api["provider"].generate("answer rules", "Context: ...", LLMAnswer)


@pytest.mark.parametrize("api_key, model, message_", [("", "m", "ANTHROPIC_API_KEY"), ("k", "", "ANTHROPIC_MODEL")])
def test_missing_settings(api_key, model, message_):
    with pytest.raises(LLMError, match=message_):
        AnthropicProvider(api_key=api_key, model=model)


def error_body(kind, text_):
    return {"type": "error", "error": {"type": kind, "message": text_}}


@pytest.mark.parametrize(
    "reply, expected",
    [
        ((401, error_body("authentication_error", "invalid x-api-key")), "API key"),
        ((403, error_body("permission_error", "not allowed")), "API key"),
        ((429, error_body("rate_limit_error", "slow down")), "rate limit"),
        (httpx2.ReadTimeout("timed out"), "timed out"),
        (httpx2.ConnectError("no route"), "network"),
        ((529, error_body("overloaded_error", "Overloaded")), r"\(529\)"),
    ],
)
def test_sdk_errors_become_clear_llm_errors(api, reply, expected):
    api["replies"] = [reply]

    with pytest.raises(LLMError, match=expected):
        api["provider"].request_tool_calls("find text", [], TOOL_DEFINITIONS)
