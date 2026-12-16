"""
GATILHO 5: tempo (scheduler / cron).

Uma corrotina que roda em loop DENTRO da API, acordando a cada N segundos para:
  1) HOT RELOAD : se um novo model.joblib foi publicado, recarrega sem reiniciar.
  2) MONITORAMENTO: calcula a distribuição de classes previstas na última hora
     (se de repente 100% das previsões virarem 'setosa', algo mudou nos dados:
     isso é um indício de DATA DRIFT).

Alternativas em produção: APScheduler, Celery Beat, cron do SO, Kubernetes CronJob,
Airflow. Aqui usamos asyncio puro para não adicionar dependências.
"""
import asyncio
import logging
from datetime import datetime, timezone

from fastapi import FastAPI

from app.db import crud
from app.db.database import SessionLocal

log = logging.getLogger("scheduler")


def _tick(app: FastAPI) -> None:
    """Trabalho síncrono de UM ciclo (roda em thread para não bloquear o event loop)."""
    svc = app.state.model_service

    reloaded = svc.reload_if_changed()
    if reloaded:
        log.info("Novo modelo detectado -> versão %s", svc.version)

    db = SessionLocal()
    try:
        dist = crud.class_distribution(db, minutes=60)
    finally:
        db.close()

    app.state.last_monitoring = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "model_version": svc.version,
        "model_reloaded": reloaded,
        "class_distribution_last_60min": dist,
    }


async def scheduler_loop(app: FastAPI, interval_seconds: int) -> None:
    while True:
        try:
            await asyncio.to_thread(_tick, app)   # bloqueante -> thread
        except Exception:
            log.exception("Falha no ciclo do scheduler")  # nunca deixa o loop morrer
        await asyncio.sleep(interval_seconds)
