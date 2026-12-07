import pymupdf
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import embeddings
import ingestion
import llm.base
import rag
import vector_store
from llm.base import LLMError
from schemas import Citation, RAGResponse
from vector_store import ChromaStore


class FakeProvider:
    model = "test-model"


def citation(page_number, chunk_id, text):
    return Citation(filename="a.pdf", page_number=page_number, chunk_id=chunk_id, snippet=text)


@pytest.fixture
def app(monkeypatch, tmp_path):
    """Runs app.py with a temporary Chroma store and fake provider/answers: no model download, no LLM."""
    st.cache_resource.clear()
    store = ChromaStore(tmp_path)
    state = {"store": store, "providers": [], "questions": [], "provider_error": None, "answer": None}

    def fake_create_provider(name):
        state["providers"].append(name)
        if state["provider_error"]:
            raise LLMError(state["provider_error"])
        return FakeProvider()

    def fake_answer(question, store_, provider, history=()):
        state["questions"].append((question, list(history)))
        if isinstance(state["answer"], Exception):
            raise state["answer"]
        return state["answer"]

    monkeypatch.setattr(vector_store, "create_store", lambda: store)
    monkeypatch.setattr(embeddings, "get_model", lambda: "model")
    monkeypatch.setattr(llm.base, "create_provider", fake_create_provider)
    monkeypatch.setattr(rag, "answer_with_tools", fake_answer)
    state["at"] = AppTest.from_file("../app.py", default_timeout=30)
    yield state
    st.cache_resource.clear()


@pytest.fixture
def embed_calls(monkeypatch):
    calls = []

    def fake_embed(texts):
        calls.append(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(ingestion, "embed_documents", fake_embed)
    return calls


def make_pdf(*page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def upload(at, *files):
    at.file_uploader[0].set_value([(name, data, "application/pdf") for name, data in files]).run()
    assert not at.exception


def add_document(store):
    chunk = {"chunk_id": "d:2:0", "doc_id": "d", "filename": "a.pdf", "page_number": 2, "text": "Revenue grew."}
    store.add_chunks([chunk], [[1.0, 0.0, 0.0]])


def ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception


def test_starts_with_gemini_and_no_documents(app):
    at = app["at"].run()

    assert not at.exception
    assert at.sidebar.selectbox[0].value == "gemini"
    assert at.sidebar.caption[0].value == "Model: test-model"
    assert "No documents indexed yet." in [c.value for c in at.sidebar.caption]
    assert app["providers"] == ["gemini"]


def test_question_without_documents_shows_message_and_skips_llm(app):
    at = app["at"].run()

    ask(at, "What is this?")

    assert at.info[0].value == "No documents indexed yet. Upload a PDF in the sidebar first."
    assert app["questions"] == []


def test_lists_indexed_documents(app):
    add_document(app["store"])

    at = app["at"].run()

    assert "a.pdf" in [m.value for m in at.sidebar.markdown]


def test_upload_indexes_once_and_lists_the_document(app, embed_calls):
    at = app["at"].run()

    upload(at, ("notes.pdf", make_pdf("Page one", "", "Page three")))

    assert at.sidebar.success[0].value == "notes.pdf: indexed 2 chunks, 1 pages without text skipped."
    assert "notes.pdf" in [m.value for m in at.sidebar.markdown]
    # Later reruns (any click) must not index the same upload again.
    at.sidebar.selectbox[0].set_value("openai").run()
    assert len(embed_calls) == 1


def test_same_pdf_under_another_name_is_not_reindexed(app, embed_calls):
    data = make_pdf("Page one")
    at = app["at"].run()

    upload(at, ("notes.pdf", data), ("copy.pdf", data))

    assert at.sidebar.success[0].value == "notes.pdf: indexed 1 chunks."
    assert at.sidebar.info[0].value == "copy.pdf is already indexed."
    assert len(embed_calls) == 1
    assert [d["filename"] for d in app["store"].list_documents()] == ["notes.pdf"]


def test_unreadable_upload_shows_error(app, embed_calls):
    at = app["at"].run()

    upload(at, ("broken.pdf", b"not a pdf"))

    assert at.sidebar.error[0].value == "broken.pdf is not a readable PDF"
    assert embed_calls == []


def test_provider_without_key_shows_error_instead_of_crashing(app):
    app["provider_error"] = "OPENAI_API_KEY is not set in .env"
    add_document(app["store"])
    at = app["at"].run()

    assert not at.exception
    assert at.sidebar.error[0].value == "OPENAI_API_KEY is not set in .env"
    ask(at, "What is this?")
    assert at.main.error[0].value == "The selected provider is not set up. Add its API key and model to .env."
    assert app["questions"] == []


def test_switching_provider(app):
    at = app["at"].run()

    at.sidebar.selectbox[0].set_value("anthropic").run()

    assert app["providers"][-1] == "anthropic"


def test_answer_with_citations_grouped_by_page(app):
    add_document(app["store"])
    app["answer"] = RAGResponse(
        answer="Revenue grew 10%.",
        answer_found=True,
        citations=[citation(2, "d:2:0", "Revenue grew 10%."), citation(2, "d:2:1", "Mostly in Q4."), citation(5, "d:5:0", "Costs fell.")],
    )
    at = app["at"].run()

    ask(at, "How did revenue change?")

    assert "Revenue grew 10%." in [m.value for m in at.main.markdown]
    assert [e.label for e in at.expander] == ["a.pdf, page 2", "a.pdf, page 5"]
    assert [t.value for t in at.expander[0].text] == ["Revenue grew 10%.", "Mostly in Q4."]
    assert [t.value for t in at.expander[1].text] == ["Costs fell."]


def test_follow_up_sends_earlier_turns_as_history(app):
    add_document(app["store"])
    app["answer"] = RAGResponse(answer="First answer.", answer_found=True, citations=[])
    at = app["at"].run()

    ask(at, "First question?")
    ask(at, "And then?")

    assert app["questions"] == [("First question?", []), ("And then?", [("First question?", "First answer.")])]


def test_answer_not_found_is_shown_as_warning(app):
    add_document(app["store"])
    app["answer"] = RAGResponse(answer="The documents do not say.", answer_found=False, citations=[])
    at = app["at"].run()

    ask(at, "Who won the match?")

    assert at.warning[0].value == "The documents do not say."
    assert len(at.expander) == 0


def test_llm_error_is_shown_and_not_kept_in_history(app):
    add_document(app["store"])
    app["answer"] = LLMError("Gemini rate limit or free-tier quota reached. Wait a minute and try again.")
    at = app["at"].run()

    ask(at, "First question?")
    assert at.main.error[0].value == "Gemini rate limit or free-tier quota reached. Wait a minute and try again."

    app["answer"] = RAGResponse(answer="Second answer.", answer_found=True, citations=[])
    ask(at, "Second question?")
    assert app["questions"][-1] == ("Second question?", [])
