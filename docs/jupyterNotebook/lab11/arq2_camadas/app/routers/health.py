"""
Rotas operacionais (observabilidade). Não exigem API key.

  /health      -> LIVENESS : o processo está de pé?        (reinicia se falhar)
  /ready       -> READINESS: pode receber tráfego?          (tira do balanceador se falhar)
  /model/info  -> metadados do modelo em produção
"""
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.database import get_db

router = APIRouter(tags=["ops"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request, db: Session = Depends(get_db)):
    checks = {"model": request.app.state.model_service.is_ready, "database": False}
    try:
        db.execute(text("SELECT 1"))   # consulta trivial só para testar a conexão
        checks["database"] = True
    except Exception:
        pass
    if not all(checks.values()):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=checks)
    return {"status": "ready", **checks}


@router.get("/model/info")
def model_info(request: Request):
    """Quais features, classes, métricas e hash do modelo que está rodando agora."""
    return request.app.state.model_service.metadata


@router.get("/monitoring/last")
def last_monitoring(request: Request):
    """Último snapshot gerado pelo scheduler (gatilho por tempo)."""
    return request.app.state.last_monitoring
