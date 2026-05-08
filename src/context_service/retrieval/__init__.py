"""Vector, keyword, and hybrid retrieval logic."""

from context_service.retrieval.vector_search import RetrievedChunk
from context_service.retrieval.vector_search import retrieve_similar_chunks

__all__ = ["RetrievedChunk", "retrieve_similar_chunks"]
