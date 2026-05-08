from __future__ import annotations

import typer
import uvicorn

from context_service.config.settings import get_settings

app = typer.Typer(help="Context service operations.")


@app.command()
def serve(
    host: str | None = typer.Option(default=None),
    port: int | None = typer.Option(default=None),
) -> None:
    settings = get_settings()
    uvicorn.run(
        "context_service.api.main:app",
        host=host or settings.host,
        port=port or settings.port,
        reload=settings.environment == "development",
    )


@app.command("show-config")
def show_config() -> None:
    settings = get_settings()
    typer.echo(settings.model_dump_json(indent=2))


if __name__ == "__main__":
    app()

