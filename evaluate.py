import argparse
import json
import sys
import tempfile
from pathlib import Path

import config
from embeddings import embed_documents
from ingestion import chunk_pages, document_id, extract_pages
from retrieval import retrieve
from vector_store import ChromaStore, VectorStore, create_store

QUESTIONS_FILE = Path(__file__).resolve().parent / "eval_questions.json"
KS = (1, 3, 5)


def load_questions(path: Path) -> tuple[Path, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("pdf"), str) or not isinstance(data.get("questions"), list):
        raise ValueError(f'{path.name} needs a "pdf" path and a "questions" list')
    if not data["questions"]:
        raise ValueError(f"{path.name} has no questions")
    for item in data["questions"]:
        valid = (
            isinstance(item, dict)
            and isinstance(item.get("question"), str) and item["question"].strip()
            and isinstance(item.get("page"), int) and item["page"] >= 1
        )
        if not valid:
            raise ValueError(f'Each question needs a non-empty "question" and a "page" number >= 1, got: {item}')
    # The PDF path is relative to the questions file, so the run does not depend on the current folder.
    return path.parent / data["pdf"], data["questions"]


def first_hit_rank(results: list[dict], doc_id: str, page: int) -> int | None:
    for rank, result in enumerate(results, start=1):
        if result["doc_id"] == doc_id and result["page_number"] == page:
            return rank
    return None


def hit_rate_and_mrr(ranks: list[int | None], k: int) -> tuple[float, float]:
    hits = [rank for rank in ranks if rank is not None and rank <= k]
    return len(hits) / len(ranks), sum(1 / rank for rank in hits) / len(ranks)


def run(store: VectorStore, pdf_path: Path, questions: list[dict], chunk_size: int, overlap: int) -> dict:
    data = pdf_path.read_bytes()
    doc_id = document_id(data)
    store.delete_document(doc_id)
    # Results from other documents would change the ranks, so only the evaluated PDF may be indexed.
    if store.list_documents():
        raise ValueError("The vector store is not empty. For pgvector, point DATABASE_URL at an empty database.")

    try:
        pages, skipped = extract_pages(data, pdf_path.name)
        chunks = chunk_pages(pages, chunk_size, overlap)
        store.add_chunks(chunks, embed_documents([c["text"] for c in chunks]))
        ranks, retrieved_pages = [], []
        for item in questions:
            results = retrieve(item["question"], store, max(KS))
            ranks.append(first_hit_rank(results, doc_id, item["page"]))
            retrieved_pages.append([r["page_number"] for r in results])
    finally:
        store.delete_document(doc_id)
    return {"chunks": len(chunks), "skipped_pages": skipped, "ranks": ranks, "retrieved_pages": retrieved_pages}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieval evaluation: hit rate@k and MRR for the questions in eval_questions.json.")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--backend", choices=["chroma", "pgvector"], default=config.VECTOR_BACKEND)
    args = parser.parse_args(argv)
    overlap = config.CHUNK_OVERLAP

    try:
        pdf_path, questions = load_questions(QUESTIONS_FILE)
        if args.backend == "chroma":
            # A fresh temporary Chroma folder per run, never data/chroma.
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                result = run(ChromaStore(Path(folder)), pdf_path, questions, args.chunk_size, overlap)
        else:
            result = run(create_store("pgvector"), pdf_path, questions, args.chunk_size, overlap)
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"PDF: {pdf_path.name} ({result['chunks']} chunks, {result['skipped_pages']} pages without text skipped)")
    print(f"Backend: {args.backend}, chunk size: {args.chunk_size}, overlap: {overlap}, questions: {len(questions)}")
    print()
    print("k   hit rate   MRR")
    for k in KS:
        hit_rate, mrr = hit_rate_and_mrr(result["ranks"], k)
        print(f"{k:<3} {hit_rate:<10.3f} {mrr:.3f}")

    failed = [(item, pages) for item, rank, pages in zip(questions, result["ranks"], result["retrieved_pages"]) if rank is None]
    print()
    print(f"Failed (answer page not in the top {max(KS)}): {len(failed)}")
    for item, pages in failed:
        print(f"  page {item['page']}: {item['question']}  -> retrieved pages {pages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
