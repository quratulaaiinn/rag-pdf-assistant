import json

import pymupdf
import pytest

import config
import evaluate
from ingestion import document_id
from vector_store import ChromaStore

PAGES = [
    "Photosynthesis lets green plants turn sunlight, water and carbon dioxide into sugar and oxygen.",
    "Exponential backoff means a client waits longer after each failed request before retrying.",
    "The Eiffel Tower in Paris was finished in 1889 and is about 330 metres tall.",
]


def make_pdf(path):
    doc = pymupdf.open()
    for text in PAGES:
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 770), text)
    doc.save(path)
    doc.close()


@pytest.fixture
def questions_file(tmp_path, monkeypatch):
    def write(content):
        path = tmp_path / "eval_questions.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        monkeypatch.setattr(evaluate, "QUESTIONS_FILE", path)
        return path

    return write


def test_first_hit_rank_matches_document_and_page():
    results = [
        {"doc_id": "other", "page_number": 4},
        {"doc_id": "d", "page_number": 2},
        {"doc_id": "d", "page_number": 4},
    ]
    assert evaluate.first_hit_rank(results, "d", 4) == 3
    assert evaluate.first_hit_rank(results, "d", 9) is None


def test_hit_rate_and_mrr():
    ranks = [1, 2, 4, None]

    assert evaluate.hit_rate_and_mrr(ranks, 1) == (0.25, 0.25)
    assert evaluate.hit_rate_and_mrr(ranks, 3) == (0.5, pytest.approx((1 + 1 / 2) / 4))
    assert evaluate.hit_rate_and_mrr(ranks, 5) == (0.75, pytest.approx((1 + 1 / 2 + 1 / 4) / 4))


def test_load_questions_resolves_pdf_next_to_the_file(questions_file):
    path = questions_file({"pdf": "sample.pdf", "questions": [{"question": "What?", "page": 2}]})

    pdf, questions = evaluate.load_questions(path)

    assert pdf == path.parent / "sample.pdf"
    assert questions == [{"question": "What?", "page": 2}]


@pytest.mark.parametrize(
    "content",
    [
        {"questions": [{"question": "What?", "page": 1}]},
        {"pdf": "sample.pdf", "questions": []},
        {"pdf": "sample.pdf", "questions": [{"question": "", "page": 1}]},
        {"pdf": "sample.pdf", "questions": [{"question": "What?", "page": 0}]},
        {"pdf": "sample.pdf", "questions": [{"question": "What?", "page": "2"}]},
        {"pdf": "sample.pdf", "questions": ["What?"]},
    ],
)
def test_load_questions_rejects_bad_files(questions_file, content):
    with pytest.raises(ValueError):
        evaluate.load_questions(questions_file(content))


def test_full_run_on_a_fresh_temporary_index(questions_file, tmp_path, monkeypatch, capsys):
    make_pdf(tmp_path / "sample.pdf")
    questions_file({
        "pdf": "sample.pdf",
        "questions": [
            {"question": "How do plants make sugar from sunlight?", "page": 1},
            {"question": "What does a client do after a failed request?", "page": 2},
            {"question": "When was the Eiffel Tower finished?", "page": 3},
            {"question": "Which page is about volcanoes?", "page": 9},
        ],
    })
    used_paths = []
    real_chroma = evaluate.ChromaStore
    monkeypatch.setattr(evaluate, "ChromaStore", lambda path: used_paths.append(path) or real_chroma(path))

    assert evaluate.main(["--chunk-size", "300", "--backend", "chroma"]) == 0

    output = capsys.readouterr().out
    assert used_paths and used_paths[0] != config.CHROMA_DIR
    assert "Backend: chroma, chunk size: 300" in output
    assert "1   0.750      0.750" in output  # three questions hit at rank 1, the page-9 question never can
    assert "Failed (answer page not in the top 5): 1" in output
    assert "page 9: Which page is about volcanoes?  -> retrieved pages [" in output


def test_run_refuses_a_store_with_other_documents(tmp_path):
    make_pdf(tmp_path / "sample.pdf")
    store = ChromaStore(tmp_path / "store")
    other = {"chunk_id": "x:1:0", "doc_id": "x", "filename": "other.pdf", "page_number": 1, "text": "Other text."}
    store.add_chunks([other], [[1.0] + [0.0] * 383])

    with pytest.raises(ValueError, match="not empty"):
        evaluate.run(store, tmp_path / "sample.pdf", [{"question": "q", "page": 1}], 300, 50)


def test_run_removes_the_evaluated_pdf_afterwards(tmp_path):
    make_pdf(tmp_path / "sample.pdf")
    store = ChromaStore(tmp_path / "store")

    evaluate.run(store, tmp_path / "sample.pdf", [{"question": "Eiffel Tower", "page": 3}], 300, 50)

    assert not store.has_document(document_id((tmp_path / "sample.pdf").read_bytes()))


def test_pgvector_backend_uses_the_store_factory(questions_file, tmp_path, monkeypatch):
    make_pdf(tmp_path / "sample.pdf")
    questions_file({"pdf": "sample.pdf", "questions": [{"question": "Eiffel Tower", "page": 3}]})
    backends = []
    # No database here: a temporary Chroma store stands in for pgvector to check the option is wired up.
    monkeypatch.setattr(evaluate, "create_store", lambda backend: backends.append(backend) or ChromaStore(tmp_path / "store"))

    assert evaluate.main(["--backend", "pgvector", "--chunk-size", "300"]) == 0
    assert backends == ["pgvector"]


def test_missing_questions_file_is_a_clear_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "QUESTIONS_FILE", tmp_path / "eval_questions.json")

    assert evaluate.main([]) == 1
    assert "eval_questions.json" in capsys.readouterr().err


def test_chunk_size_not_above_overlap_is_a_clear_error(questions_file, tmp_path, capsys):
    make_pdf(tmp_path / "sample.pdf")
    questions_file({"pdf": "sample.pdf", "questions": [{"question": "q", "page": 1}]})

    assert evaluate.main(["--chunk-size", str(config.CHUNK_OVERLAP)]) == 1
    assert "overlap" in capsys.readouterr().err
