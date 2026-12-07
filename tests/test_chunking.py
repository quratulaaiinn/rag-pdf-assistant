import pytest

from ingestion import chunk_pages

WORDS = [f"word{i}" for i in range(200)]
LONG_TEXT = " ".join(WORDS)


def page(text, page_number=1, doc_id="abc", filename="a.pdf"):
    return {"doc_id": doc_id, "filename": filename, "page_number": page_number, "text": text}


def test_chunks_respect_size_and_do_not_split_words():
    chunks = chunk_pages([page(LONG_TEXT)], chunk_size=50, overlap=10)

    assert len(chunks) > 1
    for chunk in chunks:
        assert 0 < len(chunk["text"]) <= 50
        assert all(word in WORDS for word in chunk["text"].split())


def test_no_overlap_covers_text_exactly_once():
    chunks = chunk_pages([page(LONG_TEXT)], chunk_size=50, overlap=0)

    words = [w for chunk in chunks for w in chunk["text"].split()]
    assert words == WORDS


def test_overlap_repeats_words_between_neighbours():
    chunks = chunk_pages([page(LONG_TEXT)], chunk_size=50, overlap=15)

    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt["text"].split()[0] in prev["text"].split()
    words = [w for chunk in chunks for w in chunk["text"].split()]
    assert set(words) == set(WORDS)


def test_short_page_is_one_chunk():
    chunks = chunk_pages([page("  Just a short page.  ")], chunk_size=100, overlap=10)

    assert [c["text"] for c in chunks] == ["Just a short page."]


def test_word_longer_than_chunk_is_hard_cut():
    chunks = chunk_pages([page("x" * 25)], chunk_size=10, overlap=2)

    assert all(len(c["text"]) <= 10 for c in chunks)
    assert chunks[0]["text"] == "x" * 10


def test_ids_and_metadata_per_page():
    pages = [page(LONG_TEXT, page_number=1), page("Second page text.", page_number=3)]
    chunks = chunk_pages(pages, chunk_size=60, overlap=10)

    first = [c for c in chunks if c["page_number"] == 1]
    third = [c for c in chunks if c["page_number"] == 3]
    assert [c["chunk_id"] for c in first] == [f"abc:1:{i}" for i in range(len(first))]
    assert [c["chunk_id"] for c in third] == ["abc:3:0"]
    for chunk in chunks:
        assert chunk["doc_id"] == "abc"
        assert chunk["filename"] == "a.pdf"
        assert chunk["text"] in pages[0 if chunk["page_number"] == 1 else 1]["text"]


def test_chunk_ids_are_unique():
    chunks = chunk_pages([page(LONG_TEXT), page(LONG_TEXT, page_number=2)], chunk_size=40, overlap=10)

    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("size, overlap", [(50, 50), (50, 60), (50, -1), (0, 0)])
def test_invalid_size_or_overlap_raises(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([page("text")], chunk_size=size, overlap=overlap)
