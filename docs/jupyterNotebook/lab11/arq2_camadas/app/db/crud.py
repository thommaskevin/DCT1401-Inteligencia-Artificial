"""
CRUD = Create / Read / Update / Delete.

Funções pequenas que SÓ falam com o banco. Nenhuma regra de negócio aqui:
isso facilita testar e trocar o banco depois.
"""
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Job, Prediction


def add_predictions(db: Session, rows: list[Prediction]) -> list[Prediction]:
    db.add_all(rows)
    db.commit()  # uma única transação para o lote inteiro
    return rows


def list_predictions(db: Session, limit: int = 50, source: str | None = None) -> list[Prediction]:
    stmt = select(Prediction).order_by(Prediction.id.desc()).limit(limit)
    if source:
        stmt = stmt.where(Prediction.source == source)
    return list(db.scalars(stmt))


def get_prediction(db: Session, prediction_id: int) -> Prediction | None:
    return db.get(Prediction, prediction_id)


def class_distribution(db: Session, minutes: int = 60) -> dict[str, int]:
    """Quantas previsões de cada classe nos últimos N minutos (usado pelo scheduler)."""
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    stmt = (
        select(Prediction.predicted_class, func.count())
        .where(Prediction.created_at >= since)
        .group_by(Prediction.predicted_class)
    )
    return {cls: n for cls, n in db.execute(stmt).all()}


# ---- Jobs -------------------------------------------------------------------
def create_job(db: Session, job_id: str, payload: list[dict]) -> Job:
    job = Job(id=job_id, status="pending", payload=payload)
    db.add(job)
    db.commit()
    return job


def get_job(db: Session, job_id: str) -> Job | None:
    return db.get(Job, job_id)
