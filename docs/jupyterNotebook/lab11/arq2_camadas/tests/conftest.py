"""
Fixtures do pytest. Rodar:  cd arq2_camadas && pytest -v
Pré-requisito: python training/train.py (gera artifacts/).
"""
import os
import tempfile

# Define o banco de TESTE antes de importar a app (as settings são lidas no import)
_tmp = tempfile.mkdtemp()
os.environ["ARQ2_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["ARQ2_SCHEDULER_ENABLED"] = "false"   # sem loop de fundo nos testes

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    # `with` dispara o lifespan (startup/shutdown) como na execução real
    with TestClient(app) as c:
        yield c


@pytest.fixture
def headers():
    return {"X-API-Key": "dev-key"}


@pytest.fixture
def setosa():
    return {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture
def virginica():
    return {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.8, "petal_width": 2.2}
