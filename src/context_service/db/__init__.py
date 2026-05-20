"""Database base classes and session helpers."""

from context_service.db.base import Base
from context_service.db.bootstrap import ensure_database_exists
from context_service.db.bootstrap import ensure_vector_extension
from context_service.db.bootstrap import get_admin_database_url
from context_service.db.bootstrap import initialize_database_resources
from context_service.db.bootstrap import ping_database
from context_service.db.bootstrap import run_database_migrations
from context_service.db.bootstrap import verify_database_runtime
from context_service.db.models import Chunk
from context_service.db.models import ChunkSearchIndex
from context_service.db.models import Document
from context_service.db.models import DocumentEntity
from context_service.db.models import Embedding
from context_service.db.models import Entity
from context_service.db.models import EntityAlias
from context_service.db.models import SourceFile
from context_service.db.search_index import rebuild_chunk_search_index
from context_service.db.session import dispose_engine
from context_service.db.session import get_engine
from context_service.db.session import get_session_factory
from context_service.db.session import initialize_database
from context_service.db.session import session_scope

__all__ = [
    "Base",
    "Chunk",
    "ChunkSearchIndex",
    "Document",
    "DocumentEntity",
    "Embedding",
    "Entity",
    "EntityAlias",
    "SourceFile",
    "dispose_engine",
    "ensure_database_exists",
    "ensure_vector_extension",
    "get_engine",
    "get_admin_database_url",
    "get_session_factory",
    "initialize_database",
    "initialize_database_resources",
    "ping_database",
    "rebuild_chunk_search_index",
    "run_database_migrations",
    "session_scope",
    "verify_database_runtime",
]
