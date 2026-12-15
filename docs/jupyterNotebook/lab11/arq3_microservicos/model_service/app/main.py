"""
MICROSERVIÇO 1/2  -  MODEL SERVICE  (só inferência)
==============================================================================
Responsabilidade ÚNICA: receber features e devolver previsões.
  - NÃO conhece banco de dados, usuários, autenticação de clientes finais.
  - É uma API INTERNA (não exposta à internet), chamada apenas pelo gateway.

Vantagens da separação:
  - Escala independente (ex.: 5 réplicas do modelo, 1 do gateway).
  - Pode ser trocado/atualizado (novo modelo) sem mexer no resto.
  - O time de ML publica o modelo; o time de backend cuida do negócio.

Executar localmente (da raiz do projeto):
    ARTIFACTS_DIR=artifacts uvicorn app.main:app --port 9000 --app-dir arq3_microservicos/model_service
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

# No Docker, a pasta artifacts é montada como volume em /artifacts
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/artifacts"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Carrega o modelo uma vez no startup; fica em app.state
    app.state.model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    app.state.meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    yield


app = FastAPI(title="Model Service (interno)", lifespan=lifespan)


# ----------------------------- contrato interno ------------------------------
class Instance(BaseModel):
    sepal_length: float = Field(..., gt=0, le=20)
    sepal_width: float = Field(..., gt=0, le=20)
    petal_length: float = Field(..., gt=0, le=20)
    petal_width: float = Field(..., gt=0, le=20)


class InferRequest(BaseModel):
    instances: list[Instance] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    predicted_class: str
    probabilities: dict[str, float]


class InferResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


# --------------------------------- rotas -------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/model")
def model_info(request: Request):
    """Metadados do modelo (o gateway usa para expor /model/info)."""
    return request.app.state.meta


@app.post("/v1/infer", response_model=InferResponse)
def infer(body: InferRequest, request: Request):
    """Rota versionada (/v1/): permite lançar /v2/ sem quebrar clientes antigos."""
    meta = request.app.state.meta
    try:
        X = pd.DataFrame([i.model_dump() for i in body.instances])[meta["features"]]
        probas = request.app.state.model.predict_proba(X)
    except Exception as exc:
        raise HTTPException(500, f"Erro na inferência: {exc}")

    preds = [
        Prediction(
            predicted_class=meta["classes"][int(p.argmax())],
            probabilities={c: round(float(v), 4) for c, v in zip(meta["classes"], p)},
        )
        for p in probas
    ]
    return InferResponse(model_version=meta["model_version"], predictions=preds)
