"""Consulta ao histórico gravado no banco (leitura)."""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.security import require_api_key
from app.db import crud
from app.db.database import get_db
from app.schemas.prediction import PredictionRecord

router = APIRouter(prefix="/predictions", tags=["history"], dependencies=[Depends(require_api_key)])


@router.get("", response_model=list[PredictionRecord])
def list_predictions(
    limit: int = Query(20, ge=1, le=200, description="Quantos registros"),
    source: str | None = Query(None, description="Filtra por gatilho: http|batch|csv|async|webhook"),
    db: Session = Depends(get_db),
):
    return crud.list_predictions(db, limit=limit, source=source)


@router.get("/{prediction_id}", response_model=PredictionRecord)
def get_prediction(prediction_id: int, db: Session = Depends(get_db)):
    rec = crud.get_prediction(db, prediction_id)
    if rec is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Predição não encontrada")
    return rec
