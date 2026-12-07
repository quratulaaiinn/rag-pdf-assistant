import json

import httpx2
import openai
import pytest

from llm.base import LLMError, ToolCall
from llm.openai_provider import OpenAIProvider
from schemas import LLMAnswer
from tools import TOOL_DEFINITIONS

FUNCTION_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "search_documents",
    "arguments": '{"query": "revenue", "top_k": 3}',
    "status": "completed",
}


def response(*output):
    return {"id": "resp_1", "object": "response", "created_at": 0, "model": "test-model", "status": "completed", "output": list(output)}


def text_message(text):
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


@pytest.fixture
def api():
    """A real OpenAI client whose HTTP calls go to canned replies instead of the network."""
    state = {"replies": [], "bodies": []}

    def handler(request):
        state["bodies"].append(json.loads(request.content))
        reply = state["replies"].pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx2.Response(status, json=body)

    provider = OpenAIProvider(api_key="test-key", model="test-model")
    provider.client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    state["provider"] = provider
    return state


def test_tool_call_round_trip(api):
    provider = api["provider"]
    api["replies"] = [(200, response(FUNCTION_CALL)), (200, response(text_message("Done.")))]
    messages = provider.start_conversation("How did revenue change?")

    calls = provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS, require_tool=True)
    assert calls == [ToolCall(name="search_documents", arguments={"query": "revenue", "top_k": 3}, id="call_1")]

    result = {"chunks": [{"chunk_id": "d:2:0", "text": "Revenue grew."}]}
    provider.add_tool_results(messages, [(calls[0], result)])
    assert provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS) == []

    first, second = api["bodies"]
    assert first["model"] == "test-model"
    assert first["instructions"] == "find text"
    assert first["input"] == [{"role": "user", "content": "How did revenue change?"}]
    assert first["tools"] == [{
        "type": "function",
        "name": "search_documents",
        "description": TOOL_DEFINITIONS[0]["description"],
        "parameters": TOOL_DEFINITIONS[0]["parameters"],
        "strict": False,
    }]
    # The model's function_call item goes back unchanged, followed by our output for the same call_id.
    assert second["input"][1]["type"] == "function_call"
    assert second["input"][1]["call_id"] == "call_1"
    assert second["input"][2] == {"type": "function_call_output", "call_id": "call_1", "output": json.dumps(result)}


def test_first_turn_requires_a_tool_and_later_turns_do_not(api):
    provider = api["provider"]
    api["replies"] = [(200, response(FUNCTION_CALL)), (200, response(text_message("Done.")))]
    messages = provider.start_conversation("q")

    provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS, require_tool=True)
    provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS, require_tool=False)

    assert [body["tool_choice"] for body in api["bodies"]] == ["required", "auto"]


def test_invalid_json_arguments_become_empty_arguments(api):
    api["replies"] = [(200, response({**FUNCTION_CALL, "arguments": "{not json"}))]

    calls = api["provider"].request_tool_calls("find text", [], TOOL_DEFINITIONS)

    assert calls[0].arguments == {}


def test_structured_final_answer(api):
    raw = '{"answer": "Revenue grew.", "answer_found": true, "cited_chunk_ids": ["d:2:0"]}'
    api["replies"] = [(200, response(text_message(raw)))]

    assert api["provider"].generate("answer rules", "Context: ...", LLMAnswer) == raw

    body = api["bodies"][0]
    assert body["instructions"] == "answer rules"
    assert body["input"] == "Context: ..."
    assert "tools" not in body
    text_format = body["text"]["format"]
    assert (text_format["type"], text_format["name"], text_format["strict"]) == ("json_schema", "LLMAnswer", True)
    assert text_format["schema"]["additionalProperties"] is False
    assert text_format["schema"]["required"] == ["answer", "answer_found", "cited_chunk_ids"]


def test_empty_final_answer_raises(api):
    api["replies"] = [(200, response())]

    with pytest.raises(LLMError, match="no text"):
        api["provider"].generate("answer rules", "Context: ...", LLMAnswer)


@pytest.mark.parametrize("api_key, model, message", [("", "m", "OPENAI_API_KEY"), ("k", "", "OPENAI_MODEL")])
def test_missing_settings(api_key, model, message):
    with pytest.raises(LLMError, match=message):
        OpenAIProvider(api_key=api_key, model=model)


def error_body(message):
    return {"error": {"message": message, "type": "error", "code": None}}


@pytest.mark.parametrize(
    "reply, message",
    [
        ((401, error_body("Incorrect API key provided.")), "API key"),
        ((429, error_body("Rate limit reached.")), "rate limit"),
        (httpx2.ReadTimeout("timed out"), "timed out"),
        (httpx2.ConnectError("no route"), "network"),
        ((500, error_body("Server error.")), r"\(500\)"),
    ],
)
def test_sdk_errors_become_clear_llm_errors(api, reply, message):
    api["replies"] = [reply]

    with pytest.raises(LLMError, match=message):
        api["provider"].request_tool_calls("find text", [], TOOL_DEFINITIONS)
