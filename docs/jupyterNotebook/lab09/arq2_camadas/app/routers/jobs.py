"""GATILHO 3 (rotas): submeter tarefa assíncrona e consultar o resultado."""
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import require_api_key
from app.db import crud
from app.db.database import get_db
from app.dependencies import get_model_service
from app.schemas.prediction import BatchRequest, JobCreated, JobStatus
from app.services.model_service import ModelService
from app.tasks.background import run_job

router = APIRouter(tags=["async jobs"], dependencies=[Depends(require_api_key)])


@router.post("/predict/async", response_model=JobCreated, status_code=status.HTTP_202_ACCEPTED)
def submit_async(
    body: BatchRequest,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
    svc: ModelService = Depends(get_model_service),
):
    """202 Accepted = 'recebi, vou processar; volte depois buscar o resultado'."""
    job_id = str(uuid.uuid4())
    crud.create_job(db, job_id, [s.model_dump() for s in body.items])

    # Agenda a execução para DEPOIS de enviar a resposta ao cliente
    background.add_task(run_job, job_id, svc)

    return JobCreated(job_id=job_id, status="pending", status_url=f"/jobs/{job_id}")


@router.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str, db: Session = Depends(get_db)):
    job = crud.get_job(db, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job não encontrado")
    return job
