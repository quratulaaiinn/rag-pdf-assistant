from embeddings import embed_documents
from ingestion import chunk_pages
from retrieval import retrieve
from vector_store import ChromaStore


def test_retrieve_finds_the_right_page(tmp_path):
    pages = [
        {"doc_id": "d", "filename": "report.pdf", "page_number": 1, "text": "The office cat sleeps on the windowsill."},
        {"doc_id": "d", "filename": "report.pdf", "page_number": 2, "text": "Quarterly revenue grew by ten percent."},
    ]
    chunks = chunk_pages(pages, chunk_size=200, overlap=20)
    store = ChromaStore(tmp_path)
    store.add_chunks(chunks, embed_documents([c["text"] for c in chunks]))

    results = retrieve("How much did revenue increase?", store, top_k=2)

    assert [r["page_number"] for r in results] == [2, 1]
    assert results[0]["filename"] == "report.pdf"
    assert results[0]["chunk_id"] == "d:2:0"
