import hashlib

import pymupdf

import config
from embeddings import embed_documents
from vector_store import VectorStore


def document_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_pdf(data: bytes, filename: str, store: VectorStore) -> dict:
    doc_id = document_id(data)
    if store.has_document(doc_id):
        return {"doc_id": doc_id, "already_indexed": True, "chunks": 0, "skipped_pages": 0}
    pages, skipped = extract_pages(data, filename)
    chunks = chunk_pages(pages)
    store.add_chunks(chunks, embed_documents([c["text"] for c in chunks]))
    return {"doc_id": doc_id, "already_indexed": False, "chunks": len(chunks), "skipped_pages": skipped}


def extract_pages(data: bytes, filename: str) -> tuple[list[dict], int]:
    """Return (one record per page with text, number of pages skipped for having no text)."""
    if not data:
        raise ValueError(f"{filename} is empty")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise ValueError(f"{filename} is not a readable PDF") from e

    with doc:
        if doc.needs_pass:
            raise ValueError(f"{filename} is encrypted")
        doc_id = document_id(data)
        pages = []
        skipped = 0
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if not text:
                skipped += 1
                continue
            pages.append({"doc_id": doc_id, "filename": filename, "page_number": page_number, "text": text})

    if not pages:
        raise ValueError(f"{filename} has no extractable text (scanned PDFs are not supported)")
    return pages, skipped


def chunk_pages(pages: list[dict], chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size")

    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        index = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Back up to whitespace so a word is not split; hard cut only when the window has none.
            if end < len(text):
                cut = end
                while cut > start and not text[cut].isspace():
                    cut -= 1
                if cut > start:
                    end = cut

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": f"{page['doc_id']}:{page['page_number']}:{index}",
                    "doc_id": page["doc_id"],
                    "filename": page["filename"],
                    "page_number": page["page_number"],
                    "text": chunk_text,
                })
                index += 1
            if end == len(text):
                break

            # Step back by the overlap, then forward to the next word start; always make progress.
            start = max(end - overlap, start + 1)
            while start < end and not text[start - 1].isspace():
                start += 1
    return chunks
