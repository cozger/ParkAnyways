"""FastAPI application factory — wires together routes, config, and static files.

Run with: uvicorn parking.web.app:create_app --factory --host 0.0.0.0 --port 8080
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from parking.config import Config

# Shared config instance
_config = Config()


def get_config() -> Config:
    return _config


@asynccontextmanager
async def lifespan(app: FastAPI):
    _config.ensure_dirs()
    yield


def create_app(config: Config | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    global _config
    if config is not None:
        _config = config

    app = FastAPI(
        title="Parking Enforcement Monitor",
        lifespan=lifespan,
    )

    # Override the Config dependency to return our shared instance
    app.dependency_overrides[Config] = get_config

    # Static files
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Routes
    from .api import router as api_router
    from .pages import router as pages_router

    app.include_router(api_router)
    app.include_router(pages_router)

    return app
