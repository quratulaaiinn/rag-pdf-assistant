from pydantic import BaseModel


class LLMAnswer(BaseModel):
    answer: str
    answer_found: bool
    cited_chunk_ids: list[str]


class Citation(BaseModel):
    filename: str
    page_number: int
    chunk_id: str
    snippet: str  # the exact text of the cited chunk


class RAGResponse(BaseModel):
    answer: str
    answer_found: bool
    citations: list[Citation]
