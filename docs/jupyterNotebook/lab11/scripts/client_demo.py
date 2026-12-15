"""
Cliente Python (httpx) que consome a API. Mostra como um OUTRO sistema
integraria com o modelo. Execute com a API no ar:  python scripts/client_demo.py
"""
import time

import httpx

BASE = "http://localhost:8000"
HEADERS = {"X-API-Key": "dev-key"}

amostra = {"sepal_length": 6.3, "sepal_width": 2.9, "petal_length": 5.6, "petal_width": 1.8}

with httpx.Client(base_url=BASE, headers=HEADERS, timeout=10) as client:
    # --- chamada síncrona ---
    r = client.post("/predict", json=amostra)
    r.raise_for_status()                       # lança exceção se status >= 400
    print("Síncrono :", r.json())

    # --- chamada assíncrona com polling ---
    job = client.post("/predict/async", json={"items": [amostra] * 50}).json()
    while True:
        status = client.get(f"/jobs/{job['job_id']}").json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.5)                        # espera antes de perguntar de novo
    print("Assíncrono:", status["status"], "-", len(status["result"]), "resultados")
