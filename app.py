from collections import defaultdict

import streamlit as st

import config
from embeddings import get_model
from ingestion import index_pdf
from llm.base import LLMError, create_provider
from rag import answer_with_tools
from schemas import RAGResponse
from vector_store import create_store

PROVIDERS = ["gemini", "openai", "anthropic"]


@st.cache_resource
def load_embedding_model():
    return get_model()


@st.cache_resource
def load_store():
    return create_store()


def show_answer(response: RAGResponse) -> None:
    if response.answer_found:
        st.markdown(response.answer)
    else:
        st.warning(response.answer)
    # One expander per cited page, holding the exact text of each cited chunk on it.
    pages = defaultdict(list)
    for citation in response.citations:
        pages[(citation.filename, citation.page_number)].append(citation)
    for (filename, page_number), citations in pages.items():
        with st.expander(f"{filename}, page {page_number}"):
            for citation in citations:
                st.text(citation.snippet)


st.set_page_config(page_title="PDF Assistant")
st.title("PDF Assistant")

load_embedding_model()
try:
    store = load_store()
except Exception as e:
    st.error(f"Could not open the {config.VECTOR_BACKEND} vector store: {e}")
    st.stop()

st.session_state.setdefault("turns", [])
st.session_state.setdefault("upload_status", {})

with st.sidebar:
    default = PROVIDERS.index(config.LLM_PROVIDER) if config.LLM_PROVIDER in PROVIDERS else 0
    provider_name = st.selectbox("LLM provider", PROVIDERS, index=default)
    try:
        provider = create_provider(provider_name)
        st.caption(f"Model: {provider.model}")
    except LLMError as e:
        provider = None
        st.error(str(e))

    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    for upload in uploads or []:
        # Streamlit reruns the script on every interaction; index each upload only once.
        if upload.file_id in st.session_state.upload_status:
            continue
        with st.spinner(f"Indexing {upload.name}..."):
            try:
                result = index_pdf(upload.getvalue(), upload.name, store)
            except ValueError as e:
                status = ("error", str(e))
            else:
                if result["already_indexed"]:
                    status = ("info", f"{upload.name} is already indexed.")
                else:
                    skipped = f", {result['skipped_pages']} pages without text skipped" if result["skipped_pages"] else ""
                    status = ("success", f"{upload.name}: indexed {result['chunks']} chunks{skipped}.")
        st.session_state.upload_status[upload.file_id] = status
    for kind, message in st.session_state.upload_status.values():
        getattr(st, kind)(message)

    st.subheader("Indexed documents")
    documents = store.list_documents()
    for document in documents:
        st.write(document["filename"])
    if not documents:
        st.caption("No documents indexed yet.")

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        show_answer(turn["response"])

question = st.chat_input("Ask a question about your PDFs")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if provider is None:
            st.error("The selected provider is not set up. Add its API key and model to .env.")
        elif not documents:
            st.info("No documents indexed yet. Upload a PDF in the sidebar first.")
        else:
            history = [(turn["question"], turn["response"].answer) for turn in st.session_state.turns]
            try:
                with st.spinner("Searching your documents..."):
                    response = answer_with_tools(question, store, provider, history)
            except LLMError as e:
                st.error(str(e))
            else:
                show_answer(response)
                st.session_state.turns.append({"question": question, "response": response})
