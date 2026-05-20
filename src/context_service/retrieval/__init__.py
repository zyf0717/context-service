"""Vector, keyword, and hybrid retrieval logic."""

DEFAULT_RETRIEVAL_QUERY = "stable content hashing"

from context_service.retrieval.hybrid_search import retrieve_chunks
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk
from context_service.retrieval.vector_search import retrieve_similar_chunks

__all__ = [
    "DEFAULT_RETRIEVAL_QUERY",
    "RetrievalMode",
    "RetrievedChunk",
    "retrieve_chunks",
    "retrieve_similar_chunks",
]
