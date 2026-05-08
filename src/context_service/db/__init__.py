"""Database base classes and session helpers."""

from context_service.db.base import Base
from context_service.db.models import Chunk
from context_service.db.models import Document
from context_service.db.models import Embedding
from context_service.db.models import SourceFile
from context_service.db.session import dispose_engine
from context_service.db.session import get_engine
from context_service.db.session import get_session_factory
from context_service.db.session import initialize_database
from context_service.db.session import session_scope

__all__ = [
    "Base",
    "Chunk",
    "Document",
    "Embedding",
    "SourceFile",
    "dispose_engine",
    "get_engine",
    "get_session_factory",
    "initialize_database",
    "session_scope",
]
