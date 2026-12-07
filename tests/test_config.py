import importlib

import dotenv
import pytest

import config

ENV_KEYS = ["DATA_DIR", "CHUNK_SIZE", "CHUNK_OVERLAP", "EMBEDDING_MODEL", "TOP_K", "VECTOR_BACKEND", "DATABASE_URL", "LLM_PROVIDER"]


@pytest.fixture
def reload_config(monkeypatch):
    # Ignore any local .env so tests only see what they set.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield lambda: importlib.reload(config)
    monkeypatch.undo()
    importlib.reload(config)


def test_defaults(reload_config):
    cfg = reload_config()
    assert cfg.CHUNK_SIZE == 1000
    assert cfg.CHUNK_OVERLAP == 200
    assert cfg.EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.TOP_K == 5
    assert cfg.DATA_DIR == cfg.BASE_DIR / "data"
    assert cfg.CHROMA_DIR == cfg.DATA_DIR / "chroma"
    assert cfg.VECTOR_BACKEND == "chroma"
    assert cfg.DATABASE_URL == ""
    assert cfg.LLM_PROVIDER == "gemini"


def test_backend_and_provider_from_env(reload_config, monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "pgvector")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db:5432/rag")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    cfg = reload_config()
    assert cfg.VECTOR_BACKEND == "pgvector"
    assert cfg.DATABASE_URL == "postgresql://u:p@db:5432/rag"
    assert cfg.LLM_PROVIDER == "anthropic"


def test_env_overrides(reload_config, monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    monkeypatch.setenv("EMBEDDING_MODEL", "some/other-model")
    monkeypatch.setenv("TOP_K", "3")
    cfg = reload_config()
    assert cfg.DATA_DIR == tmp_path
    assert cfg.CHUNK_SIZE == 500
    assert cfg.CHUNK_OVERLAP == 50
    assert cfg.EMBEDDING_MODEL == "some/other-model"
    assert cfg.TOP_K == 3


@pytest.mark.parametrize(
    "size, overlap, top_k",
    [("100", "100", "5"), ("100", "-1", "5"), ("0", "0", "5"), ("100", "10", "0")],
)
def test_invalid_values_raise(reload_config, monkeypatch, size, overlap, top_k):
    monkeypatch.setenv("CHUNK_SIZE", size)
    monkeypatch.setenv("CHUNK_OVERLAP", overlap)
    monkeypatch.setenv("TOP_K", top_k)
    with pytest.raises(ValueError):
        reload_config()
