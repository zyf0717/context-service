from contextlib import asynccontextmanager

from fastapi import FastAPI

from context_service.api.router import router
from context_service.config.settings import get_settings
from context_service.db import dispose_engine
from context_service.db import verify_database_runtime
from context_service.logging import configure_logging
from context_service.logging import get_logger
from context_service.pipeline.runtime_embedding import verify_embedding_runtime


def create_app(*, enable_db_lifecycle: bool = True) -> FastAPI:
    settings = get_settings()
    configure_logging(settings)
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info("Starting context service", extra={"environment": settings.environment})
        embedding_runtime = verify_embedding_runtime(settings)
        for warning in embedding_runtime["warnings"]:
            logger.warning(str(warning), extra=embedding_runtime)
        logger.info("Embedding runtime verified", extra=embedding_runtime)
        if enable_db_lifecycle and settings.database_check_on_startup:
            verify_database_runtime(settings)
        try:
            yield
        finally:
            logger.info("Stopping context service")
            if enable_db_lifecycle:
                dispose_engine()

    application = FastAPI(
        title=settings.service_name,
        version=settings.version,
        docs_url="/docs",
        lifespan=lifespan,
        redoc_url="/redoc",
    )
    application.include_router(router, prefix=settings.api_prefix)
    return application


app = create_app()
