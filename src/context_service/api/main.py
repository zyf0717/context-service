from fastapi import FastAPI

from context_service.api.router import router
from context_service.config.settings import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.service_name,
        version=settings.version,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    application.include_router(router, prefix=settings.api_prefix)
    return application


app = create_app()

