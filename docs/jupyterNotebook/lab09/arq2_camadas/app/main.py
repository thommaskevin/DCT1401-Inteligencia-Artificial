"""
PONTO DE ENTRADA da API (Arquitetura 2 - em camadas).

    HTTP -> routers -> services -> db / modelo
             (borda)   (negócio)   (dados)

Executar (dentro da pasta arq2_camadas/):
    uvicorn app.main:app --reload
"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.db.database import init_db
from app.routers import health, history, jobs, predict, webhooks
from app.services.model_service import ModelService
from app.tasks.scheduler import scheduler_loop

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Ciclo de vida: o que roda ANTES da API aceitar requisições (startup) e
    DEPOIS de parar de aceitar (shutdown). Substitui os antigos on_event.
    """
    # ---------------- STARTUP ----------------
    init_db()                                           # cria tabelas

    model_service = ModelService(settings.artifacts_dir)
    model_service.load()                                # carrega o modelo UMA vez
    app.state.model_service = model_service             # compartilhado por todos os requests
    app.state.last_monitoring = {}

    task = None
    if settings.scheduler_enabled:                      # inicia o gatilho por tempo
        task = asyncio.create_task(scheduler_loop(app, settings.scheduler_interval_seconds))

    yield  # >>> a API fica aqui, atendendo requisições <<<

    # ---------------- SHUTDOWN ----------------
    if task:
        task.cancel()


app = FastAPI(
    title=settings.app_name,
    description="Serve uma Decision Tree (Iris) com múltiplos gatilhos: HTTP, lote, "
                "background, webhook e scheduler.",
    lifespan=lifespan,
)

# Cada router agrupa endpoints de um assunto
app.include_router(health.router)
app.include_router(predict.router)
app.include_router(jobs.router)
app.include_router(webhooks.router)
app.include_router(history.router)
