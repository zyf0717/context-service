from fastapi import APIRouter

from context_service.config.settings import get_settings
from context_service.db import session_scope
from context_service.retrieval import retrieve_chunks
from context_service.schemas.health import HealthResponse
from context_service.schemas.retrieval import RetrievalRequest
from context_service.schemas.retrieval import RetrievalResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def healthcheck() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service=settings.service_name,
        environment=settings.environment,
    )


@router.post("/retrieve", response_model=RetrievalResponse, tags=["retrieval"])
def retrieve(request: RetrievalRequest) -> RetrievalResponse:
    settings = get_settings()
    with session_scope() as session:
        results = retrieve_chunks(
            session,
            request.query,
            limit=request.limit,
            mode=request.mode,
            debug=request.debug,
            settings=settings,
        )

    return RetrievalResponse(
        query=request.query,
        limit=request.limit,
        mode=request.mode,
        results=results,
    )
