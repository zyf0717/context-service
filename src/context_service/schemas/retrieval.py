from pydantic import ConfigDict
from pydantic import BaseModel
from pydantic import Field


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=50)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    chunk_index: int
    content: str
    content_hash: str
    citation_label: str | None
    distance: float
    document_id: str
    embedding_model: str
    mime_type: str
    source_file_id: str
    source_uri: str
    title: str | None


class RetrievalResponse(BaseModel):
    query: str
    limit: int
    results: list[RetrievalResult]
