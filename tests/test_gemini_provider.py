from types import SimpleNamespace
from unittest.mock import Mock

import httpx2
import pytest
from google.genai import errors, types

from llm.base import LLMError, ToolCall
from llm.gemini_provider import GeminiProvider
from schemas import LLMAnswer
from tools import TOOL_DEFINITIONS

REQUEST = httpx2.Request("POST", "https://generativelanguage.googleapis.com")


def api_error(code, status, message):
    return errors.ClientError(code, {"error": {"code": code, "status": status, "message": message}})


def provider_with(generate_content):
    provider = GeminiProvider(api_key="test-key", model="test-model")
    provider.client = Mock()
    provider.client.models.generate_content = generate_content
    return provider


def test_generate_requests_structured_json_and_returns_text():
    raw = '{"answer": "A", "answer_found": true, "cited_chunk_ids": []}'
    generate_content = Mock(return_value=SimpleNamespace(text=raw))
    provider = provider_with(generate_content)

    assert provider.generate("system rules", "user question", LLMAnswer) == raw
    kwargs = generate_content.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["contents"] == "user question"
    assert kwargs["config"].system_instruction == "system rules"
    assert kwargs["config"].response_mime_type == "application/json"
    assert kwargs["config"].response_schema is LLMAnswer


def test_empty_response_raises():
    provider = provider_with(Mock(return_value=SimpleNamespace(text=None)))

    with pytest.raises(LLMError, match="no text"):
        provider.generate("system", "user", LLMAnswer)


@pytest.mark.parametrize("api_key, model, message", [("", "m", "GEMINI_API_KEY"), ("k", "", "GEMINI_MODEL")])
def test_missing_settings(api_key, model, message):
    with pytest.raises(LLMError, match=message):
        GeminiProvider(api_key=api_key, model=model)


@pytest.mark.parametrize(
    "error, message",
    [
        (api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."), "API key"),
        (api_error(403, "PERMISSION_DENIED", "Permission denied."), "API key"),
        (api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded."), "rate limit"),
        (errors.ServerError(504, {"error": {"code": 504, "status": "DEADLINE_EXCEEDED", "message": "late"}}), "timed out"),
        (httpx2.ReadTimeout("timed out", request=REQUEST), "timed out"),
        (httpx2.ConnectError("no route", request=REQUEST), "network"),
        (errors.ServerError(500, {"error": {"code": 500, "status": "INTERNAL", "message": "boom"}}), r"\(500\): boom"),
    ],
)
def test_sdk_errors_become_clear_llm_errors(error, message):
    provider = provider_with(Mock(side_effect=error))

    with pytest.raises(LLMError, match=message):
        provider.generate("system", "user", LLMAnswer)


def model_turn(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def test_start_conversation():
    provider = GeminiProvider(api_key="test-key", model="test-model")

    assert provider.start_conversation("question") == [types.Content(role="user", parts=[types.Part(text="question")])]


def test_request_tool_calls_declares_tools_with_afc_disabled():
    function_call = types.FunctionCall(id="call-1", name="search_documents", args={"query": "revenue", "top_k": 3.0})
    response = model_turn(types.Part(function_call=function_call))
    generate_content = Mock(return_value=response)
    provider = provider_with(generate_content)
    messages = provider.start_conversation("question")

    calls = provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS)

    assert calls == [ToolCall(name="search_documents", arguments={"query": "revenue", "top_k": 3.0}, id="call-1")]
    config = generate_content.call_args.kwargs["config"]
    assert config.system_instruction == "find text"
    assert config.automatic_function_calling.disable is True
    assert config.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO
    assert config.tool_config.function_calling_config.allowed_function_names is None
    assert config.response_schema is None
    declaration = config.tools[0].function_declarations[0]
    assert declaration.name == "search_documents"
    assert declaration.parameters_json_schema == TOOL_DEFINITIONS[0]["parameters"]
    # The model's own turn is kept as received, after the user turn.
    assert messages[-1] is response.candidates[0].content


def test_require_tool_uses_mode_any_with_our_tool_names():
    function_call = types.FunctionCall(id="call-1", name="search_documents", args={"query": "exponential backoff"})
    generate_content = Mock(return_value=model_turn(types.Part(function_call=function_call)))
    provider = provider_with(generate_content)

    provider.request_tool_calls("find text", provider.start_conversation("q"), TOOL_DEFINITIONS, require_tool=True)

    calling = generate_content.call_args.kwargs["config"].tool_config.function_calling_config
    assert calling.mode == types.FunctionCallingConfigMode.ANY
    assert calling.allowed_function_names == ["search_documents"]


def test_request_tool_calls_returns_empty_when_model_answers_in_text():
    provider = provider_with(Mock(return_value=model_turn(types.Part(text="Done."))))
    messages = provider.start_conversation("question")

    assert provider.request_tool_calls("find text", messages, TOOL_DEFINITIONS) == []
    assert len(messages) == 2


def test_request_tool_calls_without_candidates_raises():
    provider = provider_with(Mock(return_value=types.GenerateContentResponse(candidates=[])))

    with pytest.raises(LLMError, match="no response"):
        provider.request_tool_calls("find text", provider.start_conversation("q"), TOOL_DEFINITIONS)


def test_request_tool_calls_maps_sdk_errors():
    provider = provider_with(Mock(side_effect=api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded.")))

    with pytest.raises(LLMError, match="rate limit"):
        provider.request_tool_calls("find text", provider.start_conversation("q"), TOOL_DEFINITIONS)


def test_add_tool_results_sends_function_responses_as_user_turn():
    provider = GeminiProvider(api_key="test-key", model="test-model")
    messages = []
    call = ToolCall(name="search_documents", arguments={"query": "revenue"}, id="call-1")

    provider.add_tool_results(messages, [(call, {"chunks": [{"chunk_id": "d:2:0", "text": "Revenue grew."}]})])

    assert messages[0].role == "user"
    response = messages[0].parts[0].function_response
    assert (response.id, response.name) == ("call-1", "search_documents")
    assert response.response == {"chunks": [{"chunk_id": "d:2:0", "text": "Revenue grew."}]}
