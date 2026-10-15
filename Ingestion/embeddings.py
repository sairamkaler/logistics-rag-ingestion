import logging

from fastembed import SparseTextEmbedding
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


class LocalEmbeddingModel:
    """
    Local sentence-transformers embedder.

    Exposes embed_query(text), which is what
    file_parsing.embed_and_store expects.
    """

    def __init__(self, model_name: str) -> None:

        logger.info("Loading embedding model: %s", model_name)

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # Method was renamed in newer sentence-transformers releases.
        get_dim = getattr(
            self.model,
            "get_embedding_dimension",
            None,
        ) or self.model.get_sentence_embedding_dimension
        self.dimension = get_dim()

        logger.info(
            "Embedding model ready (dimension=%s, max_seq_length=%s)",
            self.dimension,
            self.model.max_seq_length,
        )

    def embed_query(self, text: str) -> list[float]:
        # Normalised vectors -> cosine distance in Qdrant behaves as expected.
        return self.model.encode(
            text,
            normalize_embeddings=True,
        ).tolist()


class BM25Embedder:
    """
    BM25 sparse embedder (fastembed). Produces Qdrant SparseVector objects.

    Documents and queries are embedded differently: query vectors carry no
    term-frequency saturation, so use embed_query() at search time. IDF is
    applied by Qdrant itself (Modifier.IDF on the collection), so there is
    no vocabulary to keep in sync as documents are added.
    """

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:

        logger.info("Loading BM25 model: %s", model_name)

        self.model_name = model_name
        self.model = SparseTextEmbedding(model_name=model_name)

    def embed_document(self, text: str) -> models.SparseVector:
        embedding = list(self.model.embed([text]))[0]
        return models.SparseVector(**embedding.as_object())

    def embed_query(self, text: str) -> models.SparseVector:
        embedding = list(self.model.query_embed(text))[0]
        return models.SparseVector(**embedding.as_object())
