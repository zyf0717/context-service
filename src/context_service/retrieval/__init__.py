"""Vector, keyword, and hybrid retrieval logic."""

DEFAULT_RETRIEVAL_QUERY = "stable content hashing"

from context_service.retrieval.vector_search import RetrievedChunk
from context_service.retrieval.vector_search import retrieve_similar_chunks

__all__ = ["DEFAULT_RETRIEVAL_QUERY", "RetrievedChunk", "retrieve_similar_chunks"]
