"""
Camada de banco de dados: engine, sessão e Base declarativa (SQLAlchemy 2.x).

Conceitos:
  - Engine  : gerencia o pool de conexões com o banco.
  - Session : "unidade de trabalho" (transação). Uma por requisição.
  - Base    : classe-mãe dos modelos ORM (tabelas).
"""
from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

# SQLite por padrão só aceita uso na mesma thread; o FastAPI executa endpoints
# síncronos em um pool de threads, então desligamos essa checagem para SQLite.
_connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}

engine = create_engine(settings.database_url, connect_args=_connect_args, pool_pre_ping=True)

# autoflush=False -> só grava no banco quando chamamos commit()/flush() explicitamente
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """Todas as tabelas herdam desta classe."""


def get_db() -> Iterator[Session]:
    """
    Dependência do FastAPI: abre uma sessão por requisição e SEMPRE a fecha.
    (o código após o `yield` roda quando a resposta já foi enviada)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Cria as tabelas se não existirem. Em produção real use Alembic (migrations)."""
    from app.db import models  # noqa: F401  (importa para registrar as tabelas na Base)

    Base.metadata.create_all(bind=engine)
