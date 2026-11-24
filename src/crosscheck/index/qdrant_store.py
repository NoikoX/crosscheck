"""Qdrant connection and collection layout.

Two collections per chunking strategy:
  chunks_<strategy>  one point per chunk, named vectors "dense" (OpenAI) and "bm25" (sparse)
  docs_<strategy>    the document registry: one payload-only point per document
"""

import uuid

from qdrant_client import QdrantClient, models

from crosscheck.config import Secrets

DENSE = "dense"
SPARSE = "bm25"

# Fixed namespace so a document always maps to the same registry point ID.
REGISTRY_NAMESPACE = uuid.UUID("0b7d4c9e-3f21-4e8a-b6d5-91a2c7e4f013")


class IndexMismatchError(RuntimeError):
    """An existing collection was built with a different embedding model or size."""


def connect(secrets: Secrets, timeout: int = 10) -> QdrantClient:
    return QdrantClient(url=secrets.qdrant_url, timeout=timeout)


def chunks_collection(strategy: str) -> str:
    return f"chunks_{strategy}"


def registry_collection(strategy: str) -> str:
    return f"docs_{strategy}"


def registry_point_id(doc_id: str) -> str:
    return str(uuid.uuid5(REGISTRY_NAMESPACE, doc_id))


def copy_collection(
    source: QdrantClient, src: str, target: QdrantClient, dst: str, batch: int = 256
) -> int:
    """Copy a collection (vectors, payloads, metadata, payload indexes), e.g. the corpus
    index into the golden index.

    Re-uses already computed embeddings instead of paying to embed again. The
    target collection is replaced. Returns the number of points copied.
    """
    info = source.get_collection(src)
    if target.collection_exists(dst):
        target.delete_collection(dst)
    target.create_collection(
        dst,
        vectors_config=info.config.params.vectors,
        sparse_vectors_config=info.config.params.sparse_vectors,
        metadata=info.config.metadata,
    )
    for field_name, schema in (info.payload_schema or {}).items():
        target.create_payload_index(dst, field_name, schema.data_type)

    offset, copied = None, 0
    while True:
        points, offset = source.scroll(
            src, limit=batch, offset=offset, with_payload=True, with_vectors=True
        )
        if points:
            target.upsert(
                dst,
                [
                    models.PointStruct(id=p.id, vector=p.vector or {}, payload=p.payload)
                    for p in points
                ],
            )
            copied += len(points)
        if offset is None:
            return copied


def save_example_questions(client: QdrantClient, index_name: str, questions: list[str]) -> None:
    """Store a few questions this index can answer; the page offers them as examples.
    Qdrant merges collection metadata, so the embedding-model record stays."""
    client.update_collection(
        chunks_collection(index_name), metadata={"example_questions": questions}
    )


def load_example_questions(client: QdrantClient, index_name: str) -> list[str]:
    meta = client.get_collection(chunks_collection(index_name)).config.metadata or {}
    return list(meta.get("example_questions", []))


def check_embedding_model(
    client: QdrantClient, collection: str, embedding_model: str, dimensions: int
) -> None:
    """Raise unless `collection` was built with this embedding model and size.

    Vectors from different models live in unrelated spaces: a query embedded
    with one model searched against another model's vectors returns plausible
    looking but meaningless results, with no error. So both indexing and search check.
    """
    expected = {"embedding_model": embedding_model, "dimensions": dimensions}
    meta = client.get_collection(collection).config.metadata or {}
    found = {k: meta.get(k) for k in expected}
    if found != expected:
        raise IndexMismatchError(f"'{collection}' was built with {found}, expected {expected}")


def ensure_collections(
    client: QdrantClient,
    strategy: str,
    embedding_model: str,
    dimensions: int,
    index_name: str | None = None,
) -> None:
    """Create both collections if missing; refuse to reuse one built with another model.

    index_name defaults to the strategy.
    """
    chunks = chunks_collection(index_name or strategy)
    expected = {"embedding_model": embedding_model, "dimensions": dimensions}
    if client.collection_exists(chunks):
        check_embedding_model(client, chunks, embedding_model, dimensions)
    else:
        client.create_collection(
            chunks,
            vectors_config={
                DENSE: models.VectorParams(size=dimensions, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            metadata={**expected, "chunking_strategy": strategy},
        )
        # Indexes for the filters the registry uses (delete by doc_id, drop old versions).
        client.create_payload_index(chunks, "doc_id", models.PayloadSchemaType.KEYWORD)
        client.create_payload_index(chunks, "version", models.PayloadSchemaType.INTEGER)

    registry = registry_collection(index_name or strategy)
    if not client.collection_exists(registry):
        client.create_collection(registry, vectors_config={})
        client.create_payload_index(registry, "content_hash", models.PayloadSchemaType.KEYWORD)
