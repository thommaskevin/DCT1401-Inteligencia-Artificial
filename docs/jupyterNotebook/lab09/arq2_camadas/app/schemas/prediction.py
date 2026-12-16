"""
Schemas Pydantic = CONTRATO da API (o que entra e o que sai em JSON).

Diferença importante:
  - schemas (Pydantic) -> formato na REDE (JSON), validação de entrada
  - models  (SQLAlchemy) -> formato no BANCO (tabelas)
Separá-los permite evoluir um sem quebrar o outro.
"""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class IrisFeatures(BaseModel):
    """Uma amostra de entrada. Os limites (gt/le) rejeitam dados absurdos."""

    sepal_length: float = Field(..., gt=0, le=20, description="Comprimento da sépala (cm)")
    sepal_width: float = Field(..., gt=0, le=20, description="Largura da sépala (cm)")
    petal_length: float = Field(..., gt=0, le=20, description="Comprimento da pétala (cm)")
    petal_width: float = Field(..., gt=0, le=20, description="Largura da pétala (cm)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"sepal_length": 6.3, "sepal_width": 2.9,
                        "petal_length": 5.6, "petal_width": 1.8}
        }
    )


class PredictionResult(BaseModel):
    """Saída de UMA inferência. from_attributes: aceita objetos ORM (Prediction) direto."""

    model_config = ConfigDict(from_attributes=True)

    predicted_class: str
    probabilities: dict[str, float]
    model_version: str


class PredictionRecord(PredictionResult):
    """Registro salvo no banco. from_attributes permite converter direto do ORM."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    source: str
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class BatchRequest(BaseModel):
    """Lote de amostras (limite evita requisições gigantes que travam a API)."""

    items: list[IrisFeatures] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    count: int
    results: list[PredictionResult]


class JobCreated(BaseModel):
    job_id: str
    status: str
    status_url: str


class JobStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: str                       # pending | running | done | error
    created_at: datetime
    finished_at: datetime | None = None
    result: list[PredictionResult] | None = None
    error: str | None = None


class WebhookPayload(BaseModel):
    """Corpo enviado por um sistema externo (evento 'novas amostras chegaram')."""

    event_id: str = Field(..., description="Identificador do evento (rastreio/idempotência)")
    samples: list[IrisFeatures] = Field(..., min_length=1, max_length=1000)
