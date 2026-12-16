"""
PredictionService: regra de negócio  =  "prever + registrar no banco".

É a ÚNICA função chamada por TODOS os gatilhos (HTTP, batch, background,
webhook). Assim a lógica não é duplicada: muda aqui, muda para todos.
"""
import time

from sqlalchemy.orm import Session

from app.db import crud
from app.db.models import Prediction
from app.schemas.prediction import IrisFeatures
from app.services.model_service import ModelService


def predict_and_store(
    db: Session,
    model_service: ModelService,
    samples: list[IrisFeatures],
    source: str,
) -> list[Prediction]:
    """
    Args:
        db            : sessão do banco (quem chama é responsável por criá-la)
        model_service : serviço que contém o modelo carregado
        samples       : amostras já VALIDADAS pelo Pydantic
        source        : de qual gatilho veio (http | batch | csv | async | webhook)
    Returns:
        Lista de registros Prediction já salvos (com id e created_at).
    """
    rows = [s.model_dump() for s in samples]

    t0 = time.perf_counter()
    outputs = model_service.predict(rows)                   # 1) inferência em lote
    latency_ms = (time.perf_counter() - t0) * 1000 / len(rows)  # latência média por amostra

    records = [                                             # 2) monta linhas do banco
        Prediction(
            **row,
            predicted_class=out["predicted_class"],
            probabilities=out["probabilities"],
            model_version=out["model_version"],
            source=source,
            latency_ms=round(latency_ms, 3),
        )
        for row, out in zip(rows, outputs)
    ]
    return crud.add_predictions(db, records)                # 3) persiste (1 transação)
