from pydantic import BaseModel, ConfigDict, Field, ValidationError

from retrieval import retrieve
from vector_store import VectorStore


class SearchDocumentsArgs(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, description="What to look for in the uploaded PDFs.")
    top_k: int = Field(default=5, ge=1, le=10, description="How many chunks to return, from 1 to 10.")


def search_documents(arguments: dict, store: VectorStore) -> list[dict]:
    args = SearchDocumentsArgs.model_validate(arguments)
    return retrieve(args.query, store, args.top_k)


TOOL_REGISTRY = {"search_documents": search_documents}

TOOL_DEFINITIONS = [
    {
        "name": "search_documents",
        "description": "Search the user's uploaded PDFs. Returns the most relevant text chunks with their chunk ids.",
        "parameters": SearchDocumentsArgs.model_json_schema(),
    }
]


def execute_tool(name: str, arguments: dict, store: VectorStore) -> tuple[dict, list[dict]]:
    """Return (result to send back to the model, chunks found). Bad calls become an error result, never an exception."""
    function = TOOL_REGISTRY.get(name)
    if function is None:
        return {"error": f"Unknown tool: {name}"}, []
    try:
        chunks = function(arguments, store)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'arguments'}: {err['msg']}" for err in e.errors())
        return {"error": f"Invalid arguments for {name}: {problems}"}, []
    return {"chunks": [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in chunks]}, chunks
