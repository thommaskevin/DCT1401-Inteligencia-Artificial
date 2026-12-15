"""
Modelos ORM = tabelas do banco.

  predictions : log de TODA inferência feita (auditoria + monitoramento)
  jobs        : controle das tarefas assíncronas (gatilho de background)
"""
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    # Entradas (features)
    sepal_length: Mapped[float] = mapped_column(Float)
    sepal_width: Mapped[float] = mapped_column(Float)
    petal_length: Mapped[float] = mapped_column(Float)
    petal_width: Mapped[float] = mapped_column(Float)

    # Saídas
    predicted_class: Mapped[str] = mapped_column(String(50), index=True)
    probabilities: Mapped[dict] = mapped_column(JSON)

    # Rastreabilidade: QUAL modelo gerou e POR QUAL gatilho chegou
    model_version: Mapped[str] = mapped_column(String(20))
    source: Mapped[str] = mapped_column(String(20), index=True)  # http|batch|csv|async|webhook
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # UUID
    status: Mapped[str] = mapped_column(String(10), default="pending")  # pending|running|done|error
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    payload: Mapped[list] = mapped_column(JSON)            # entradas enviadas
    result: Mapped[list | None] = mapped_column(JSON, nullable=True)  # saídas
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
