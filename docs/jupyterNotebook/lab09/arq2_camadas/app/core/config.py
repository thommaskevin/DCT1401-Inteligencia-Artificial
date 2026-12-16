"""
Configuração central da aplicação.

Princípio "12-factor app": configuração vem de VARIÁVEIS DE AMBIENTE, nunca
escrita no código. Assim o MESMO código roda em desenvolvimento, teste e
produção, mudando apenas o ambiente (.env, docker-compose, Kubernetes...).

O pydantic-settings lê as variáveis, converte os tipos (str -> int/bool/Path)
e valida. Ex.: `export ARQ2_DATABASE_URL=postgresql://...` sobrescreve o default.
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# parents[3] = raiz do repositório (config.py -> core -> app -> arq2_camadas -> raiz)
_REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Todas as variáveis de ambiente começam com ARQ2_ (evita colisões)
    model_config = SettingsConfigDict(env_prefix="ARQ2_", env_file=".env", extra="ignore")

    app_name: str = "Iris API - Arquitetura 2 (camadas)"

    # Onde estão model.joblib e metadata.json (saída do training/train.py)
    artifacts_dir: Path = _REPO_ROOT / "artifacts"

    # SQLite para desenvolvimento; PostgreSQL em produção, p.ex.:
    # postgresql+psycopg2://usuario:senha@host:5432/banco
    database_url: str = "sqlite:///./arq2.db"

    # Segurança simples (em produção: segredos vêm de um cofre, ex. Vault/Secrets Manager)
    api_key: str = "dev-key"             # cabeçalho X-API-Key
    webhook_secret: str = "dev-secret"   # chave HMAC dos webhooks

    # Gatilho por tempo (scheduler)
    scheduler_enabled: bool = True
    scheduler_interval_seconds: int = 30


# Instância única importada por todos os módulos
settings = Settings()
