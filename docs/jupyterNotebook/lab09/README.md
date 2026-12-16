# Servindo modelos de ML com FastAPI — código da aula

Pipeline completo: **treino → exportação → API (3 arquiteturas)** usando uma Decision Tree (Iris).

## Estrutura de pastas
```
ml-api-aula/
├── training/train.py              # pipeline de treino + exportação dos artefatos
├── artifacts/                     # SAÍDA do treino (model.joblib, metadata.json, tree.png...)
├── arq1_minima/main.py            # Arquitetura 1: API de um único arquivo
├── arq2_camadas/                  # Arquitetura 2: API em camadas + DB + 5 gatilhos
│   ├── app/{main.py, dependencies.py}
│   ├── app/core/       (config, segurança)
│   ├── app/db/         (engine, modelos ORM, CRUD)
│   ├── app/schemas/    (contratos Pydantic)
│   ├── app/services/   (ModelService, PredictionService)
│   ├── app/routers/    (health, predict, jobs, webhooks, history)
│   ├── app/tasks/      (background, scheduler)
│   └── tests/          (pytest)
├── arq3_microservicos/            # Arquitetura 3: gateway + model-service + PostgreSQL
│   ├── model_service/  gateway/  docker-compose.yml
└── scripts/            (exemplos_curl.sh, client_demo.py)
```

## Passo a passo
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python training/train.py                       # 1) treina e exporta em artifacts/

uvicorn arq1_minima.main:app --port 8001       # 2a) Arquitetura 1  -> http://localhost:8001/docs
cd arq2_camadas && pytest -v                   # 2b) testes da Arquitetura 2
uvicorn app.main:app --port 8000               #     Arquitetura 2  -> http://localhost:8000/docs
bash ../scripts/exemplos_curl.sh               #     exercita todos os gatilhos

cd ../arq3_microservicos && docker compose up --build   # 2c) Arquitetura 3 -> :8000
```
Chave de API padrão: `dev-key` · Segredo de webhook: `dev-secret` (apenas para aula!).

## Variáveis de ambiente (Arq. 2, prefixo `ARQ2_`)
`DATABASE_URL`, `ARTIFACTS_DIR`, `API_KEY`, `WEBHOOK_SECRET`, `SCHEDULER_ENABLED`, `SCHEDULER_INTERVAL_SECONDS`.
