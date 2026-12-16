"""
MICROSERVIÇO 2/2  -  GATEWAY  (API pública + banco de dados)
==============================================================================
Responsabilidades:
  - Expor a API para clientes externos (validação, API key).
  - Chamar o Model Service via HTTP (httpx) para obter a previsão.
  - Persistir cada predição no banco (PostgreSQL no docker-compose).
  - Traduzir falhas do serviço interno em respostas HTTP claras (503/504).

    Cliente --> [Gateway :8000] --HTTP--> [Model Service :9000]
                     |
                     +--SQL--> [PostgreSQL :5432]

Executar localmente (da raiz do projeto, com o model_service já rodando na 9000):
    MODEL_SERVICE_URL=http://localhost:9000 DATABASE_URL=sqlite:///./gw.db \
    uvicorn app.main:app --port 8000 --app-dir arq3_microservicos/gateway
"""
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

# ------------------------------- configuração --------------------------------
MODEL_SERVICE_URL = os.getenv("MODEL_SERVICE_URL", "http://model-service:9000")
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./gateway.db")
API_KEY = os.getenv("API_KEY", "dev-key")
HTTP_TIMEOUT = float(os.getenv("MODEL_SERVICE_TIMEOUT", "3.0"))  # segundos

# ---------------------------------- banco ------------------------------------
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class PredictionRow(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),
                                                 default=lambda: datetime.now(timezone.utc))
    features: Mapped[dict] = mapped_column(JSON)
    predicted_class: Mapped[str] = mapped_column(String(50))
    probabilities: Mapped[dict] = mapped_column(JSON)
    model_version: Mapped[str] = mapped_column(String(20))
    latency_ms: Mapped[float] = mapped_column(Float)   # latência da chamada ao model-service


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# --------------------------------- ciclo de vida -----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    # UM cliente HTTP reutilizável (mantém conexões abertas = "keep-alive" => mais rápido)
    app.state.http = httpx.AsyncClient(base_url=MODEL_SERVICE_URL, timeout=HTTP_TIMEOUT)
    yield
    await app.state.http.aclose()


app = FastAPI(title="Gateway - Arquitetura 3 (microserviços)", lifespan=lifespan)


def require_api_key(x_api_key: str | None = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(401, "API key inválida")


# --------------------------------- schemas -----------------------------------
class Features(BaseModel):
    sepal_length: float = Field(..., gt=0, le=20)
    sepal_width: float = Field(..., gt=0, le=20)
    petal_length: float = Field(..., gt=0, le=20)
    petal_width: float = Field(..., gt=0, le=20)


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    predicted_class: str
    probabilities: dict[str, float]
    model_version: str


# ---------------------------------- rotas ------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready(request: Request):
    """Pronto = o gateway E o serviço de modelo (dependência) respondem."""
    try:
        r = await request.app.state.http.get("/health")
        r.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(503, "model-service indisponível")
    return {"status": "ready"}


@app.get("/model/info", dependencies=[Depends(require_api_key)])
async def model_info(request: Request):
    r = await request.app.state.http.get("/v1/model")
    return r.json()


@app.post("/predict", response_model=Out, dependencies=[Depends(require_api_key)])
async def predict(sample: Features, request: Request, db: Session = Depends(get_db)):
    """
    Fluxo:  valida -> chama model-service -> salva no banco -> responde.
    `async def` + httpx.AsyncClient: enquanto espera a rede, o servidor atende
    outras requisições (I/O não bloqueia).
    """
    t0 = time.perf_counter()
    try:
        resp = await request.app.state.http.post("/v1/infer", json={"instances": [sample.model_dump()]})
        resp.raise_for_status()
    except httpx.TimeoutException:
        raise HTTPException(504, "model-service demorou demais (timeout)")     # Gateway Timeout
    except httpx.HTTPError:
        raise HTTPException(503, "model-service indisponível")                  # Service Unavailable
    latency = (time.perf_counter() - t0) * 1000

    data = resp.json()
    pred = data["predictions"][0]

    row = PredictionRow(
        features=sample.model_dump(),
        predicted_class=pred["predicted_class"],
        probabilities=pred["probabilities"],
        model_version=data["model_version"],
        latency_ms=round(latency, 2),
    )
    db.add(row)
    db.commit()
    return row


@app.get("/predictions", response_model=list[Out], dependencies=[Depends(require_api_key)])
def history(limit: int = 20, db: Session = Depends(get_db)):
    return list(db.scalars(select(PredictionRow).order_by(PredictionRow.id.desc()).limit(min(limit, 200))))
