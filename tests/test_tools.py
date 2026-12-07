import pytest

import tools

CHUNKS = [
    {"chunk_id": "d:2:0", "doc_id": "d", "filename": "a.pdf", "page_number": 2, "text": "Revenue grew 10%.", "score": 0.9},
]


@pytest.fixture
def retrieve_calls(monkeypatch):
    calls = []

    def fake_retrieve(question, store, top_k):
        calls.append((question, top_k))
        return CHUNKS

    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    return calls


def test_registry_maps_name_to_function():
    assert tools.TOOL_REGISTRY == {"search_documents": tools.search_documents}
    assert [t["name"] for t in tools.TOOL_DEFINITIONS] == list(tools.TOOL_REGISTRY)


def test_parameter_schema_comes_from_pydantic_model():
    schema = tools.TOOL_DEFINITIONS[0]["parameters"]

    assert schema == tools.SearchDocumentsArgs.model_json_schema()
    assert schema["required"] == ["query"]
    assert schema["properties"]["top_k"]["default"] == 5
    assert schema["properties"]["top_k"]["minimum"] == 1
    assert schema["properties"]["top_k"]["maximum"] == 10


def test_execute_returns_ids_and_text_to_model_and_full_chunks_to_app(retrieve_calls):
    result, chunks = tools.execute_tool("search_documents", {"query": "revenue", "top_k": 3}, store=None)

    assert result == {"chunks": [{"chunk_id": "d:2:0", "text": "Revenue grew 10%."}]}
    assert chunks == CHUNKS
    assert retrieve_calls == [("revenue", 3)]


def test_top_k_defaults_to_5_and_accepts_whole_floats(retrieve_calls):
    tools.execute_tool("search_documents", {"query": "revenue"}, store=None)
    # Gemini sends numbers as floats, e.g. 3.0.
    tools.execute_tool("search_documents", {"query": "revenue", "top_k": 3.0}, store=None)

    assert retrieve_calls == [("revenue", 5), ("revenue", 3)]


@pytest.mark.parametrize(
    "arguments, field",
    [
        ({"query": "revenue", "top_k": 0}, "top_k"),
        ({"query": "revenue", "top_k": 11}, "top_k"),
        ({"query": "revenue", "top_k": "many"}, "top_k"),
        ({"query": ""}, "query"),
        ({"query": "   "}, "query"),
        ({}, "query"),
    ],
)
def test_invalid_arguments_return_error_without_searching(retrieve_calls, arguments, field):
    result, chunks = tools.execute_tool("search_documents", arguments, store=None)

    assert result["error"].startswith("Invalid arguments for search_documents")
    assert field in result["error"]
    assert chunks == []
    assert retrieve_calls == []


def test_unknown_tool_returns_error(retrieve_calls):
    result, chunks = tools.execute_tool("delete_everything", {}, store=None)

    assert result == {"error": "Unknown tool: delete_everything"}
    assert chunks == []
    assert retrieve_calls == []
