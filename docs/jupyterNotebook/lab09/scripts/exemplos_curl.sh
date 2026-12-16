#!/usr/bin/env bash
# =============================================================================
# Exemplos de chamadas a cada GATILHO da Arquitetura 2 (API em camadas).
# Pré-requisito: API rodando em http://localhost:8000
#   cd arq2_camadas && uvicorn app.main:app --port 8000
# =============================================================================
URL=${URL:-http://localhost:8000}
KEY="X-API-Key: dev-key"
JSON="Content-Type: application/json"

echo "### 0. Saúde e informações do modelo"
curl -s $URL/health;      echo
curl -s $URL/ready;       echo
curl -s $URL/model/info;  echo

echo "### 1. GATILHO HTTP síncrono (1 amostra)"
curl -s -X POST $URL/predict -H "$KEY" -H "$JSON" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'; echo

echo "### 2. GATILHO lote (JSON com 2 amostras)"
curl -s -X POST $URL/predict/batch -H "$KEY" -H "$JSON" -d '{"items":[
  {"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2},
  {"sepal_length":6.7,"sepal_width":3.0,"petal_length":5.8,"petal_width":2.2}]}'; echo

echo "### 2b. GATILHO lote (upload de CSV)"
printf 'sepal_length,sepal_width,petal_length,petal_width\n5.9,3.0,4.2,1.5\n6.3,3.3,6.0,2.5\n' > /tmp/amostras.csv
curl -s -X POST $URL/predict/batch/csv -H "$KEY" -F "file=@/tmp/amostras.csv"; echo

echo "### 3. GATILHO background (202 + polling)"
RESP=$(curl -s -X POST $URL/predict/async -H "$KEY" -H "$JSON" \
  -d '{"items":[{"sepal_length":6.0,"sepal_width":2.2,"petal_length":5.0,"petal_width":1.5}]}')
echo "$RESP"
JOB=$(echo "$RESP" | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")
sleep 1
curl -s $URL/jobs/$JOB -H "$KEY"; echo

echo "### 4. GATILHO webhook (assinatura HMAC-SHA256)"
BODY='{"event_id":"evt-001","samples":[{"sepal_length":4.9,"sepal_width":3.1,"petal_length":1.5,"petal_width":0.1}]}'
SIG=$(printf '%s' "$BODY" | openssl dgst -sha256 -hmac "dev-secret" | sed 's/^.* //')
curl -s -X POST $URL/webhooks/new-samples -H "$JSON" -H "X-Signature: sha256=$SIG" -d "$BODY"; echo

echo "### 5. GATILHO tempo: último snapshot do scheduler"
curl -s $URL/monitoring/last; echo

echo "### Histórico (últimas 5, filtrando por origem 'webhook')"
curl -s "$URL/predictions?limit=5&source=webhook" -H "$KEY"; echo
