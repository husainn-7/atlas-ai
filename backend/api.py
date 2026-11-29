
from fastapi import FastAPI

from fastapi.middleware.trustedhost import (
    TrustedHostMiddleware,
)

from core.config import (
    APP_NAME,
    APP_VERSION,
    APP_DESCRIPTION,
    PRIMARY_MODEL,
    LIGHTWEIGHT_MODEL,
    AGENT_NAMES,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
)

from backend.research_service import ResearchService

from backend.research_routes import create_research_router

from backend.data_service import DataService

from backend.data_routes import create_data_router

from backend.memory_routes import create_memory_router

from backend.configuration_routes import create_configuration_router


from backend.security import (
    RequestBodyLimitMiddleware,
    BrowserOriginMiddleware,
    SecurityHeadersMiddleware,
    RequestConcurrencyMiddleware,
)


def create_app() -> FastAPI:

    app = FastAPI(
        title=APP_NAME,

        description=APP_DESCRIPTION,

        version=APP_VERSION,

        docs_url="/docs",

        redoc_url="/redoc",

        openapi_url="/openapi.json",
    )

    app.add_middleware(
        TrustedHostMiddleware,

        allowed_hosts=[
            "127.0.0.1",
            "localhost",
            "testserver",
        ],
    )

    @app.get("/", tags=["System"])
    def root():

        return {
            "application": APP_NAME,
            "version": APP_VERSION,
            "status": "online",
            "documentation": "/docs",
        }

    @app.get("/api/v1/health", tags=["System"])
    def health():

        return {
            "status": "healthy",
            "application": APP_NAME,
            "version": APP_VERSION,
            "api_version": "v1",
        }

    @app.get("/api/v1/system/info", tags=["System"])
    def system_info():

        return {
            "application": APP_NAME,
            "description": APP_DESCRIPTION,
            "version": APP_VERSION,
            "primary_model": PRIMARY_MODEL,
            "lightweight_model": LIGHTWEIGHT_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimensions": EMBEDDING_DIMENSION,
            "agent_count": len(AGENT_NAMES),
            "agents": list(AGENT_NAMES),
            "storage": "SQLite",
            "vector_store": "FAISS",
            "inference_mode": "local",
            "independently_verified": False,
        }

    @app.get(
        "/api/v1/system/capabilities",
        tags=["System"],
    )
    def capabilities():

        return {
            "structured_research": True,
            "multi_agent_research": True,
            "workflow_recovery": True,
            "document_intelligence": True,
            "semantic_retrieval": True,
            "retrieval_augmented_generation": True,
            "academic_search": True,
            "evidence_assessment": True,
            "persistent_research_memory": True,
            "json_export": True,
            "markdown_export": True,
            "automatic_research_saving": False,
            "automatic_external_search": False,
            "independent_factual_verification": False,
        }

    research_service = ResearchService()

    data_service = DataService(
        research_service=research_service
    )

    app.include_router(
        create_research_router(
            research_service
        )
    )

    app.include_router(
        create_data_router(
            data_service
        )
    )

    app.include_router(
        create_memory_router()
    )

    from backend.document_routes import create_document_router

    app.include_router(create_document_router(data_service))

    app.include_router(create_configuration_router())

    app.add_middleware(RequestBodyLimitMiddleware)
    app.add_middleware(BrowserOriginMiddleware)
    app.add_middleware(RequestConcurrencyMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    return app


app = create_app()
