"""Testes de integração: exercitam a API inteira (HTTP -> modelo -> banco)."""
import hashlib
import hmac
import json
import time


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["model"] is True


def test_requires_api_key(client, setosa):
    assert client.post("/predict", json=setosa).status_code == 401


def test_predict_one(client, headers, setosa, virginica):
    assert client.post("/predict", json=setosa, headers=headers).json()["predicted_class"] == "setosa"
    assert client.post("/predict", json=virginica, headers=headers).json()["predicted_class"] == "virginica"


def test_validation_error(client, headers, setosa):
    setosa["petal_width"] = -3                       # valor inválido
    assert client.post("/predict", json=setosa, headers=headers).status_code == 422


def test_batch(client, headers, setosa, virginica):
    r = client.post("/predict/batch", json={"items": [setosa, virginica]}, headers=headers)
    assert r.status_code == 200 and r.json()["count"] == 2


def test_csv_upload(client, headers):
    csv = "sepal_length,sepal_width,petal_length,petal_width\n5.1,3.5,1.4,0.2\n6.7,3.0,5.8,2.2\n"
    r = client.post("/predict/batch/csv", files={"file": ("x.csv", csv, "text/csv")}, headers=headers)
    assert r.status_code == 200 and r.json()["count"] == 2


def test_csv_missing_column(client, headers):
    r = client.post("/predict/batch/csv", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")}, headers=headers)
    assert r.status_code == 422


def test_async_job(client, headers, setosa):
    r = client.post("/predict/async", json={"items": [setosa]}, headers=headers)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    for _ in range(20):                              # polling
        job = client.get(f"/jobs/{job_id}", headers=headers).json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert job["status"] == "done"
    assert job["result"][0]["predicted_class"] == "setosa"


def test_webhook_signature(client, setosa):
    body = json.dumps({"event_id": "e1", "samples": [setosa]}).encode()
    good = "sha256=" + hmac.new(b"dev-secret", body, hashlib.sha256).hexdigest()
    ok = client.post("/webhooks/new-samples", content=body, headers={"X-Signature": good})
    assert ok.status_code == 202
    bad = client.post("/webhooks/new-samples", content=body, headers={"X-Signature": "sha256=xxx"})
    assert bad.status_code == 401


def test_history_has_all_sources(client, headers):
    rows = client.get("/predictions?limit=200", headers=headers).json()
    sources = {r["source"] for r in rows}
    assert {"http", "batch", "csv", "async", "webhook"} <= sources
    assert client.get("/predictions/999999", headers=headers).status_code == 404
