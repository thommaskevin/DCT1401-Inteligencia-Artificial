"""
GATILHO 4: evento externo (webhook).

Outro sistema (ERP, formulário, sensor, GitHub...) FAZ UMA CHAMADA para a nossa
API quando algo acontece. Nós não pedimos nada: somos "acionados" por evento.
Como qualquer um poderia chamar a URL, exigimos assinatura HMAC (veja security.py).

O webhook deve responder RÁPIDO (200/202); o trabalho pesado vai para o fundo.

Exemplo de chamada (veja scripts/exemplos_curl.sh):
    corpo='{"event_id":"abc-1","samples":[{...}]}'
    assinatura=$(echo -n "$corpo" | openssl dgst -sha256 -hmac "dev-secret" | sed 's/^.* //')
    curl -X POST .../webhooks/new-samples -H "X-Signature: sha256=$assinatura" -d "$corpo"
"""
from fastapi import APIRouter, BackgroundTasks, Depends, Request, status

from app.core.security import verify_webhook_signature
from app.db.database import SessionLocal
from app.schemas.prediction import WebhookPayload
from app.services.model_service import ModelService
from app.services.prediction_service import predict_and_store

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


def _process_event(payload: WebhookPayload, svc: ModelService) -> None:
    db = SessionLocal()   # sessão própria (a da requisição já foi fechada)
    try:
        predict_and_store(db, svc, payload.samples, source="webhook")
    finally:
        db.close()


@router.post("/new-samples", status_code=status.HTTP_202_ACCEPTED)
async def new_samples(
    request: Request,
    background: BackgroundTasks,
    raw_body: bytes = Depends(verify_webhook_signature),  # 401 se a assinatura falhar
):
    payload = WebhookPayload.model_validate_json(raw_body)   # valida o JSON já autenticado
    svc: ModelService = request.app.state.model_service
    background.add_task(_process_event, payload, svc)
    return {"received": payload.event_id, "samples": len(payload.samples)}
