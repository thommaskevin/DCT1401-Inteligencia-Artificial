"""
GATILHO 3: tarefa em segundo plano (fire-and-forget + polling).

Quando usar: processamentos longos (modelos pesados, lotes grandes) em que o
cliente NÃO deve ficar com a conexão aberta esperando.

Fluxo:
    POST /predict/async  -> cria Job(pending) -> responde 202 + job_id  (rápido)
          └─> BackgroundTasks executa run_job() DEPOIS de responder
    GET  /jobs/{job_id}  -> cliente consulta: pending | running | done | error

IMPORTANTE: a sessão do banco da requisição é FECHADA quando a resposta sai.
Por isso a tarefa de fundo abre a SUA PRÓPRIA sessão (SessionLocal()).

LIMITAÇÃO (diga isso em aula!): BackgroundTasks roda DENTRO do mesmo processo.
Se a API reiniciar, a tarefa se perde. Para algo crítico use fila + workers
(Celery/RQ/Arq com Redis ou RabbitMQ).
"""
from datetime import datetime, timezone

from app.db.database import SessionLocal
from app.db.models import Job
from app.schemas.prediction import IrisFeatures
from app.services.model_service import ModelService
from app.services.prediction_service import predict_and_store


def run_job(job_id: str, model_service: ModelService) -> None:
    db = SessionLocal()                       # sessão própria desta tarefa
    try:
        job = db.get(Job, job_id)
        job.status = "running"
        db.commit()

        samples = [IrisFeatures(**p) for p in job.payload]
        records = predict_and_store(db, model_service, samples, source="async")

        job.result = [
            {"predicted_class": r.predicted_class,
             "probabilities": r.probabilities,
             "model_version": r.model_version}
            for r in records
        ]
        job.status = "done"
    except Exception as exc:                  # qualquer falha vira status 'error'
        db.rollback()
        job = db.get(Job, job_id)
        job.status = "error"
        job.error = str(exc)[:500]
    finally:
        job.finished_at = datetime.now(timezone.utc)
        db.commit()
        db.close()
