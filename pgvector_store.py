import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

import config
from vector_store import VectorStore


class PgVectorStore(VectorStore):
    def __init__(self, dimension: int, database_url: str = config.DATABASE_URL):
        if not database_url:
            raise ValueError("DATABASE_URL is not set in .env")
        self.conn = psycopg.connect(database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # Must run after the extension exists: it looks up the vector type in the database.
        register_vector(self.conn)
        self.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding vector({int(dimension)}) NOT NULL
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Need exactly one embedding per chunk")
        with self.conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, filename, page_number, text, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id, filename = EXCLUDED.filename, page_number = EXCLUDED.page_number,
                    text = EXCLUDED.text, embedding = EXCLUDED.embedding
                """,
                [
                    (c["chunk_id"], c["doc_id"], c["filename"], c["page_number"], c["text"], Vector(e))
                    for c, e in zip(chunks, embeddings)
                ],
            )

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        # <=> is cosine distance, so the HNSW index built with vector_cosine_ops is used.
        query = Vector(query_embedding)
        rows = self.conn.execute(
            """
            SELECT chunk_id, doc_id, filename, page_number, text, 1 - (embedding <=> %s) AS score
            FROM chunks ORDER BY embedding <=> %s LIMIT %s
            """,
            (query, query, top_k),
        ).fetchall()
        keys = ("chunk_id", "doc_id", "filename", "page_number", "text", "score")
        return [dict(zip(keys, row)) for row in rows]

    def has_document(self, doc_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM chunks WHERE doc_id = %s LIMIT 1", (doc_id,)).fetchone() is not None

    def delete_document(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))

    def list_documents(self) -> list[dict]:
        rows = self.conn.execute("SELECT doc_id, min(filename) FROM chunks GROUP BY doc_id ORDER BY 2").fetchall()
        return [{"doc_id": doc_id, "filename": filename} for doc_id, filename in rows]
