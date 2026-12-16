"""
==============================================================================
 ARQUITETURA 1  -  API MÍNIMA  (um único arquivo)
==============================================================================
Quando usar: prova de conceito, protótipo, demo, aula :)
Gatilho:     requisição HTTP síncrona (cliente envia -> API responde na hora)

Fluxo:
    Cliente --POST /predict--> [FastAPI] --valida--> [Pipeline sklearn] --> JSON

Executar (na raiz do projeto, depois de rodar training/train.py):
    uvicorn arq1_minima.main:app --reload
Documentação automática (Swagger):  http://127.0.0.1:8000/docs
"""
from pathlib import Path

import joblib
import json
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1) Carregar o modelo UMA VEZ, quando o processo sobe (e não a cada request!).
#    Carregar a cada request seria lento (I/O em disco + desserialização).
# ---------------------------------------------------------------------------
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
model = joblib.load(ARTIFACTS / "model.joblib")                    # Pipeline treinado
metadata = json.loads((ARTIFACTS / "metadata.json").read_text())   # contrato do modelo

app = FastAPI(title="Iris API - Arquitetura 1 (mínima)", version=metadata["model_version"])


# ---------------------------------------------------------------------------
# 2) Schemas (Pydantic): descrevem e VALIDAM o JSON de entrada e de saída.
#    Se o cliente mandar texto ou número negativo, o FastAPI responde 422
#    automaticamente, sem que o modelo seja chamado.
# ---------------------------------------------------------------------------
class IrisInput(BaseModel):
    sepal_length: float = Field(..., gt=0, le=20, description="Comprimento da sépala (cm)")
    sepal_width: float = Field(..., gt=0, le=20, description="Largura da sépala (cm)")
    petal_length: float = Field(..., gt=0, le=20, description="Comprimento da pétala (cm)")
    petal_width: float = Field(..., gt=0, le=20, description="Largura da pétala (cm)")

    # Exemplo que aparece no Swagger (/docs) com o botão "Try it out"
    model_config = {
        "json_schema_extra": {
            "example": {"sepal_length": 5.1, "sepal_width": 3.5,
                        "petal_length": 1.4, "petal_width": 0.2}
        }
    }


class IrisOutput(BaseModel):
    predicted_class: str
    probabilities: dict[str, float]
    model_version: str


# ---------------------------------------------------------------------------
# 3) Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Liveness: 'o processo está vivo?'. Usado por Docker/Kubernetes."""
    return {"status": "ok"}


@app.post("/predict", response_model=IrisOutput)
def predict(payload: IrisInput):
    """Recebe UMA flor, devolve a espécie prevista e as probabilidades."""
    # DataFrame com as colunas NA MESMA ORDEM do treino (contrato do metadata.json)
    X = pd.DataFrame([payload.model_dump()])[metadata["features"]]

    proba = model.predict_proba(X)[0]          # vetor de probabilidades por classe
    idx = int(proba.argmax())                  # índice da classe mais provável

    return IrisOutput(
        predicted_class=metadata["classes"][idx],
        probabilities={c: round(float(p), 4) for c, p in zip(metadata["classes"], proba)},
        model_version=metadata["model_version"],
    )
