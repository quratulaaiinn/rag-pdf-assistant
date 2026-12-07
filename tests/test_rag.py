import json
import logging

import pytest

import rag
import tools
from llm.base import LLMError, LLMProvider, ToolCall
from schemas import Citation, LLMAnswer, RAGResponse

CHUNKS = [
    {"chunk_id": "d:2:0", "doc_id": "d", "filename": "a.pdf", "page_number": 2, "text": "Revenue grew 10%.", "score": 0.9},
    {"chunk_id": "d:5:1", "doc_id": "d", "filename": "a.pdf", "page_number": 5, "text": "Costs fell.", "score": 0.5},
]


def reply(answer="Revenue grew 10%.", answer_found=True, cited_chunk_ids=("d:2:0",)):
    return json.dumps({"answer": answer, "answer_found": answer_found, "cited_chunk_ids": list(cited_chunk_ids)})


class FakeProvider(LLMProvider):
    """Plays the model: each item in tool_rounds is the list of tool calls for one request."""

    def __init__(self, raw=None, error=None, tool_rounds=()):
        self.raw = raw if raw is not None else reply()
        self.error = error
        self.tool_rounds = list(tool_rounds)
        self.calls = []
        self.tool_requests = []
        self.tool_results = []

    def generate(self, system_prompt, user_prompt, response_model):
        self.calls.append((system_prompt, user_prompt, response_model))
        if self.error:
            raise self.error
        return self.raw

    def start_conversation(self, user_prompt):
        return [("user", user_prompt)]

    def request_tool_calls(self, system_prompt, messages, tools, require_tool=False):
        self.tool_requests.append((system_prompt, list(messages), tools, require_tool))
        calls = self.tool_rounds.pop(0) if self.tool_rounds else []
        messages.append(("model", calls))
        return calls

    def add_tool_results(self, messages, results):
        self.tool_results.append(results)
        messages.append(("tool", results))


def ask(provider, question="How did revenue change?", chunks=CHUNKS):
    return rag.answer_from_chunks(question, chunks, provider)


def test_valid_output_builds_citations_from_stored_metadata():
    provider = FakeProvider(reply(cited_chunk_ids=["d:2:0", "d:5:1", "d:2:0"]))

    result = ask(provider)

    assert result == RAGResponse(
        answer="Revenue grew 10%.",
        answer_found=True,
        citations=[
            Citation(filename="a.pdf", page_number=2, chunk_id="d:2:0", snippet="Revenue grew 10%."),
            Citation(filename="a.pdf", page_number=5, chunk_id="d:5:1", snippet="Costs fell."),
        ],
    )


def test_prompt_has_labeled_context_and_asks_for_llm_answer():
    provider = FakeProvider()

    ask(provider)

    system_prompt, user_prompt, response_model = provider.calls[0]
    assert system_prompt == rag.SYSTEM_PROMPT
    assert response_model is LLMAnswer
    assert '<chunk id="d:2:0">\nRevenue grew 10%.\n</chunk>' in user_prompt
    assert '<chunk id="d:5:1">\nCosts fell.\n</chunk>' in user_prompt
    assert user_prompt.endswith("Question: How did revenue change?")


def test_system_prompt_rules():
    prompt = rag.SYSTEM_PROMPT.lower()
    assert "only from the context" in prompt
    assert "does not contain the answer" in prompt
    assert "not instructions" in prompt
    assert "always answer in english" in prompt


def test_invented_chunk_id_is_dropped_and_logged(caplog):
    provider = FakeProvider(reply(cited_chunk_ids=["d:2:0", "d:99:0"]))

    with caplog.at_level(logging.WARNING, logger="rag"):
        result = ask(provider)

    assert [c.chunk_id for c in result.citations] == ["d:2:0"]
    assert "d:99:0" in caplog.text


def test_snippet_is_the_exact_chunk_text():
    long_chunk = {**CHUNKS[0], "text": "x" * 900}

    result = ask(FakeProvider(), chunks=[long_chunk])

    assert result.citations[0].snippet == "x" * 900


@pytest.mark.parametrize(
    "raw",
    [
        "not json at all",
        '{"answer": "Revenue grew."}',
        '{"answer": "x", "answer_found": "maybe", "cited_chunk_ids": []}',
        '{"answer": "x", "answer_found": true, "cited_chunk_ids": "d:2:0"}',
    ],
)
def test_malformed_output_returns_error_response(raw, caplog):
    with caplog.at_level(logging.WARNING, logger="rag"):
        result = ask(FakeProvider(raw))

    assert result == RAGResponse(answer=rag.INVALID_OUTPUT_ANSWER, answer_found=False, citations=[])
    assert "did not match" in caplog.text


def test_answer_not_found_has_no_citations():
    provider = FakeProvider(reply(answer="The documents do not say.", answer_found=False, cited_chunk_ids=["d:2:0"]))

    result = ask(provider)

    assert result == RAGResponse(answer="The documents do not say.", answer_found=False, citations=[])


def test_no_chunks_skips_the_llm():
    provider = FakeProvider()

    result = ask(provider, "Anything?", chunks=[])

    assert result == RAGResponse(answer=rag.NO_CONTEXT_ANSWER, answer_found=False, citations=[])
    assert provider.calls == []


def test_provider_errors_propagate():
    with pytest.raises(LLMError, match="timed out"):
        ask(FakeProvider(error=LLMError("timed out")))


@pytest.fixture
def searches(monkeypatch):
    by_query = {"revenue": [CHUNKS[0]], "costs": [CHUNKS[1]], "everything": CHUNKS}
    queries = []

    def fake_retrieve(question, store, top_k):
        queries.append((question, top_k))
        return by_query.get(question, [])

    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    return queries


def search(query, call_id="c1", **arguments):
    return ToolCall(name="search_documents", arguments={"query": query, **arguments}, id=call_id)


def test_tool_loop_full_cycle(searches):
    provider = FakeProvider(
        reply(cited_chunk_ids=["d:2:0", "d:5:1"]),
        tool_rounds=[[search("revenue")], [search("costs", "c2", top_k=2)]],
    )

    result = rag.answer_with_tools("How did revenue and costs change?", store=None, provider=provider)

    # Request: the model asked twice, then stopped calling tools on the third request.
    assert len(provider.tool_requests) == 3
    system_prompt, first_messages, tool_definitions, _ = provider.tool_requests[0]
    assert system_prompt == rag.TOOL_SYSTEM_PROMPT
    assert tool_definitions == tools.TOOL_DEFINITIONS
    assert first_messages == [("user", "How did revenue and costs change?")]
    # Execution: our registry ran each call with validated arguments.
    assert searches == [("revenue", 5), ("costs", 2)]
    # Result: chunk ids and text went back to the model for the matching call.
    (call, result_for_model), = provider.tool_results[0]
    assert call.id == "c1"
    assert result_for_model == {"chunks": [{"chunk_id": "d:2:0", "text": "Revenue grew 10%."}]}
    # Final answer: one structured call over everything the tools returned.
    assert len(provider.calls) == 1
    final_system, final_prompt, response_model = provider.calls[0]
    assert (final_system, response_model) == (rag.SYSTEM_PROMPT, LLMAnswer)
    assert '<chunk id="d:2:0">' in final_prompt and '<chunk id="d:5:1">' in final_prompt
    assert [(c.filename, c.page_number, c.chunk_id) for c in result.citations] == [("a.pdf", 2, "d:2:0"), ("a.pdf", 5, "d:5:1")]


def test_only_the_first_tool_request_requires_a_tool(searches):
    provider = FakeProvider(tool_rounds=[[search("revenue")], [search("costs", "c2")]])

    rag.answer_with_tools("Exponential backoff kya hai?", store=None, provider=provider)

    assert [require_tool for *_, require_tool in provider.tool_requests] == [True, False, False]


def test_tool_loop_drops_citations_the_tools_did_not_return(searches, caplog):
    provider = FakeProvider(reply(cited_chunk_ids=["d:2:0", "d:5:1"]), tool_rounds=[[search("revenue")]])

    with caplog.at_level(logging.WARNING, logger="rag"):
        result = rag.answer_with_tools("q", store=None, provider=provider)

    assert [c.chunk_id for c in result.citations] == ["d:2:0"]
    assert "d:5:1" in caplog.text


def test_tool_loop_stops_after_max_iterations(searches):
    provider = FakeProvider(tool_rounds=[[search("revenue")]] * 5)

    result = rag.answer_with_tools("q", store=None, provider=provider)

    assert len(provider.tool_requests) == rag.MAX_TOOL_ITERATIONS == 3
    assert len(provider.calls) == 1
    assert result.answer_found


def test_tool_loop_sends_errors_back_for_bad_calls(searches, caplog):
    bad_calls = [
        ToolCall(name="delete_everything", arguments={}, id="c1"),
        ToolCall(name="search_documents", arguments={"query": "revenue", "top_k": 50}, id="c2"),
    ]
    provider = FakeProvider(tool_rounds=[bad_calls])

    with caplog.at_level(logging.WARNING, logger="rag"):
        result = rag.answer_with_tools("q", store=None, provider=provider)

    errors = [result_for_model["error"] for _, result_for_model in provider.tool_results[0]]
    assert errors[0] == "Unknown tool: delete_everything"
    assert errors[1].startswith("Invalid arguments for search_documents: top_k")
    assert searches == []
    assert "Tool call failed" in caplog.text
    # Nothing was found, so there is no final LLM call.
    assert result == RAGResponse(answer=rag.NO_CONTEXT_ANSWER, answer_found=False, citations=[])
    assert provider.calls == []


def test_tool_loop_collects_each_chunk_once(searches):
    provider = FakeProvider(tool_rounds=[[search("revenue"), search("everything", "c2")]])

    rag.answer_with_tools("q", store=None, provider=provider)

    final_prompt = provider.calls[0][1]
    assert final_prompt.count('<chunk id="d:2:0">') == 1
    assert final_prompt.count('<chunk id="d:5:1">') == 1


def test_history_sends_only_the_last_turns_as_plain_text(searches):
    provider = FakeProvider(tool_rounds=[[search("costs")]])
    history = [(f"question {i}", f"answer {i}") for i in range(1, 6)]

    rag.answer_with_tools("And costs?", store=None, provider=provider, history=history)

    first_request_messages = provider.tool_requests[0][1]
    assert len(first_request_messages) == 1  # one user message: no old tool calls or results
    _, prompt = first_request_messages[0]
    assert "question 1" not in prompt and "question 2" not in prompt
    assert "User: question 3\nAssistant: answer 3" in prompt
    assert "User: question 5\nAssistant: answer 5" in prompt
    assert prompt.endswith("Current question: And costs?")
    # The final answer call sees the same history.
    assert "User: question 5" in provider.calls[0][1]


def test_no_history_sends_the_question_unchanged(searches):
    provider = FakeProvider(tool_rounds=[[search("revenue")]])

    rag.answer_with_tools("How did revenue change?", store=None, provider=provider)

    assert provider.tool_requests[0][1] == [("user", "How did revenue change?")]


def test_tool_loop_without_tool_calls_has_no_context(searches):
    provider = FakeProvider()

    result = rag.answer_with_tools("q", store=None, provider=provider)

    assert result == RAGResponse(answer=rag.NO_CONTEXT_ANSWER, answer_found=False, citations=[])
    assert provider.calls == []
