import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

from config import QdrantConfig
from embeddings import BM25Embedder


logger = logging.getLogger(__name__)

# Payload field used to find (and delete) every point of one document.
DOCUMENT_FIELD = "document_name"

# Metadata keys that hold the per-type counter set by file_parsing.py.
_ITEM_ID_KEYS = ("chunk_id", "table_id", "picture_id")


class QdrantVectorStore:
    """Thin wrapper around a single Qdrant collection."""

    def __init__(self, config: QdrantConfig | None = None) -> None:

        self.config = config or QdrantConfig()

        if not self.config.url or not self.config.collection_name:
            raise ValueError(
                "QDRANT_URL and QDRANT_COLLECTION_NAME must be set"
            )

        self.collection_name = self.config.collection_name

        self.client = QdrantClient(
            url=self.config.url,
            api_key=self.config.api_key,
            timeout=self.config.timeout,
            prefer_grpc=self.config.prefer_grpc,
        )

        self.sparse_name = self.config.sparse_vector_name
        self.bm25 = BM25Embedder(self.config.bm25_model)

        self._ensure_collection()

    # --------------------------------------------------------
    # Client access
    # --------------------------------------------------------

    def get_client(self) -> QdrantClient:
        return self.client

    # --------------------------------------------------------
    # Collection setup
    # --------------------------------------------------------

    def _ensure_collection(self) -> None:
        """Create the collection if needed; fail loudly on a size mismatch."""

        if not self.client.collection_exists(self.collection_name):

            logger.info(
                "Creating Qdrant collection '%s' (size=%s, cosine)",
                self.collection_name,
                self.config.vector_size,
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.config.vector_size,
                    distance=models.Distance.COSINE,
                ),
                sparse_vectors_config=self._sparse_config(),
            )

        else:

            existing = self.client.get_collection(
                self.collection_name
            ).config.params.vectors

            # A single unnamed vector config exposes .size directly.
            existing_size = getattr(existing, "size", None)

            if (
                existing_size is not None
                and existing_size != self.config.vector_size
            ):
                raise ValueError(
                    f"Collection '{self.collection_name}' has vector size "
                    f"{existing_size}, but QDRANT_VECTOR_SIZE is "
                    f"{self.config.vector_size}. Use the same embedding "
                    "model that built the collection."
                )

        # Collections created before BM25 support have no sparse vector.
        info = self.client.get_collection(self.collection_name)
        sparse = info.config.params.sparse_vectors or {}

        if self.sparse_name not in sparse:

            logger.info(
                "Adding sparse vector '%s' to collection '%s'",
                self.sparse_name,
                self.collection_name,
            )

            try:
                self.client.update_collection(
                    collection_name=self.collection_name,
                    sparse_vectors_config=self._sparse_config(),
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Collection '{self.collection_name}' has no "
                    f"'{self.sparse_name}' sparse vector and Qdrant would not "
                    "add one. Delete the collection (or set a new "
                    "QDRANT_COLLECTION_NAME), clear the rows in "
                    "rag_document_history, and re-ingest."
                ) from exc

        # Needed so delete_document() can filter by document.
        # Safe to call repeatedly.
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name=DOCUMENT_FIELD,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def stamp_embedding_model(self, model_name: str) -> None:
        """
        Record the embedding model on the collection so the retrieval
        server can verify it queries with the same model. Idempotent.
        """

        self.client.update_collection(
            collection_name=self.collection_name,
            metadata={"embedding_model": model_name},
        )

    def _sparse_config(self) -> dict[str, models.SparseVectorParams]:
        # IDF is computed by Qdrant, so BM25 scores stay correct as the
        # collection grows.
        return {
            self.sparse_name: models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }

    # --------------------------------------------------------
    # Writes
    # --------------------------------------------------------

    @staticmethod
    def _point_id(metadata: dict) -> str:
        """
        Same document + same chunk always gives the same ID,
        so re-ingesting overwrites instead of duplicating.
        """
 
        document = metadata.get(DOCUMENT_FIELD)
 
        item_id = None
        for key in _ITEM_ID_KEYS:
            if metadata.get(key) is not None:
                item_id = metadata[key]
                break
 
        if document is None or item_id is None:
            raise ValueError(
                f"metadata needs '{DOCUMENT_FIELD}' and one of {_ITEM_ID_KEYS}"
            )
 
        key = f"{document}|{metadata.get('type')}|{item_id}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))

    def store_embedding(
        self,
        embedding: list[float],
        text: str,
        metadata: dict[str, Any],
    ) -> None:
        """
        Upsert one embedding. Signature matches the `store_embedding`
        callable expected by file_parsing.embed_and_store.
        """

        if len(embedding) != self.config.vector_size:
            raise ValueError(
                f"Embedding has {len(embedding)} dims, expected "
                f"{self.config.vector_size}"
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=self._point_id(metadata),
                    vector={
                        # "" is the collection's default (dense) vector.
                        "": embedding,
                        self.sparse_name: self.bm25.embed_document(text),
                    },
                    payload={"text": text, **metadata},
                )
            ],
        )

    def delete_document(self, document_name: str) -> None:
        """Remove every point belonging to a document (for UPDATE/RETRY)."""

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key=DOCUMENT_FIELD,
                            match=models.MatchValue(value=document_name),
                        )
                    ]
                )
            ),
        )

        logger.info("Deleted existing points for '%s'", document_name)
