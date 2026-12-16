"""Dependências compartilhadas pelos routers (injeção de dependência do FastAPI)."""
from fastapi import HTTPException, Request, status

from app.services.model_service import ModelService


def get_model_service(request: Request) -> ModelService:
    """
    Devolve o ModelService criado no startup (guardado em app.state).
    Se o modelo não estiver carregado, responde 503 (Service Unavailable).
    """
    svc: ModelService = request.app.state.model_service
    if not svc.is_ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modelo não carregado")
    return svc
