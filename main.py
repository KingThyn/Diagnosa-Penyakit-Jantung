"""FastAPI application entrypoint integrating ML inference and database persistence."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.database import Base, create_db_engine, create_session_factory
from app.ml_service import HeartDiseasePredictor
from app.routers import diagnoses, patients
from app.schemas import HealthResponse
from app.database import engine, Base
from app import db_models  # Pastikan model ter-import agar terdeteksi

Base.metadata.create_all(bind=engine)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    engine = create_db_engine(active_settings.database_url)
    session_factory = create_session_factory(engine)
    predictor = HeartDiseasePredictor(
        model_path=active_settings.model_path,
        scaler_path=active_settings.scaler_path,
        threshold=active_settings.risk_threshold,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        # Ensure database tables exist and load ML artifacts once at server startup.
        import app.db_models  # noqa: F401 - register ORM models before create_all

        Base.metadata.create_all(bind=engine)
        predictor.load()
        fastapi_app.state.settings = active_settings
        fastapi_app.state.engine = engine
        fastapi_app.state.session_factory = session_factory
        fastapi_app.state.predictor = predictor
        try:
            yield
        finally:
            engine.dispose()

    fastapi_app = FastAPI(
        title=active_settings.app_title,
        version=active_settings.app_version,
        lifespan=lifespan,
    )

    origins = active_settings.cors_origin_list()
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check() -> HealthResponse:
        """Report server availability and loaded ML artifact status."""
        return HealthResponse(
            status="ok" if predictor.is_loaded else "degraded",
            model_loaded=predictor.is_loaded,
            model_name=predictor.model_name,
            threshold=active_settings.risk_threshold,
        )

    fastapi_app.include_router(patients.router)
    fastapi_app.include_router(diagnoses.router)
    return fastapi_app


app = create_app()
