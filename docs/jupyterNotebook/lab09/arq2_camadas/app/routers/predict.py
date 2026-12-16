"""
GATILHOS 1 e 2:  requisição HTTP síncrona  e  lote.

  POST /predict            -> 1 amostra,   resposta imediata
  POST /predict/batch      -> N amostras (JSON), resposta imediata
  POST /predict/batch/csv  -> upload de arquivo CSV, resposta imediata

Endpoints são `def` (síncronos): o FastAPI os executa em um pool de threads,
então o predict() (CPU/bloqueante) não trava o event loop.
"""
import io

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.security import require_api_key
from app.db.database import get_db
from app.dependencies import get_model_service
from app.schemas.prediction import BatchRequest, BatchResponse, IrisFeatures, PredictionResult
from app.services.model_service import ModelService
from app.services.prediction_service import predict_and_store

# dependencies=[...] aplica a API key a TODAS as rotas deste router
router = APIRouter(prefix="/predict", tags=["predict"], dependencies=[Depends(require_api_key)])


@router.post("", response_model=PredictionResult)
def predict_one(
    sample: IrisFeatures,
    db: Session = Depends(get_db),
    svc: ModelService = Depends(get_model_service),
):
    """Gatilho HTTP clássico: cliente espera a resposta (baixa latência)."""
    record = predict_and_store(db, svc, [sample], source="http")[0]
    return record  # response_model filtra os campos e serializa


@router.post("/batch", response_model=BatchResponse)
def predict_batch(
    body: BatchRequest,
    db: Session = Depends(get_db),
    svc: ModelService = Depends(get_model_service),
):
    """Até 1000 amostras em UMA chamada (menos overhead de rede/HTTP)."""
    records = predict_and_store(db, svc, body.items, source="batch")
    return BatchResponse(count=len(records), results=records)


@router.post("/batch/csv", response_model=BatchResponse)
def predict_csv(
    file: UploadFile = File(..., description="CSV com colunas: sepal_length,sepal_width,petal_length,petal_width"),
    db: Session = Depends(get_db),
    svc: ModelService = Depends(get_model_service),
):
    """Upload de CSV. Valida colunas e CADA linha antes de chamar o modelo."""
    try:
        df = pd.read_csv(io.BytesIO(file.file.read()))
    except Exception:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Arquivo CSV ilegível")

    missing = set(svc.metadata["features"]) - set(df.columns)
    if missing:
        raise HTTPException(422, f"Colunas ausentes: {sorted(missing)}")
    if not 0 < len(df) <= 1000:
        raise HTTPException(422, "O CSV deve ter de 1 a 1000 linhas")

    try:   # reaproveita a MESMA validação do JSON (limites, tipos)
        samples = [IrisFeatures(**r) for r in df[svc.metadata["features"]].to_dict("records")]
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False))

    records = predict_and_store(db, svc, samples, source="csv")
    return BatchResponse(count=len(records), results=records)
