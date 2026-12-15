"""
Segurança básica: API Key (clientes) e assinatura HMAC (webhooks).

Em FastAPI, "dependências" (Depends) são funções executadas ANTES do endpoint.
Se elas lançarem HTTPException, o endpoint nem chega a rodar.
"""
import hashlib
import hmac

from fastapi import Header, HTTPException, Request, status

from app.core.config import settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Exige o cabeçalho  X-API-Key: <chave>  nas rotas protegidas."""
    # compare_digest evita "timing attacks" (comparação em tempo constante)
    if x_api_key is None or not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "API key inválida ou ausente")


async def verify_webhook_signature(
    request: Request, x_signature: str | None = Header(default=None)
) -> bytes:
    """
    Valida que o webhook foi enviado por quem conhece o segredo compartilhado.

    O remetente calcula  HMAC-SHA256(segredo, corpo_bruto)  e manda em
    X-Signature: sha256=<hex>. Recalculamos aqui e comparamos.
    Retorna o corpo bruto (bytes) para o endpoint reutilizar.
    """
    body = await request.body()
    expected = "sha256=" + hmac.new(
        settings.webhook_secret.encode(), body, hashlib.sha256
    ).hexdigest()
    if x_signature is None or not hmac.compare_digest(x_signature, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Assinatura do webhook inválida")
    return body
