"""
ModelService: encapsula TUDO que diz respeito ao modelo de ML.

Por que uma classe própria?
  - Os routers não precisam saber que existe joblib, pandas ou sklearn.
  - Trocar a Decision Tree por outro modelo (ou por ONNX) muda só este arquivo.
  - É fácil de "mockar" em testes.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import joblib
import pandas as pd

log = logging.getLogger("model_service")


class ModelService:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = Path(artifacts_dir)
        self.model_path = self.artifacts_dir / "model.joblib"
        self.meta_path = self.artifacts_dir / "metadata.json"

        self.pipeline = None            # Pipeline do sklearn (None = ainda não carregado)
        self.metadata: dict = {}
        self._mtime: float = 0.0        # data de modificação do arquivo carregado
        # Lock: evita que o scheduler troque o modelo no MEIO de uma inferência
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ carga
    def load(self) -> None:
        """Lê model.joblib + metadata.json do disco. Chamado no startup."""
        pipeline = joblib.load(self.model_path)
        metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
        with self._lock:                # troca "atômica" das duas referências
            self.pipeline = pipeline
            self.metadata = metadata
            self._mtime = self.model_path.stat().st_mtime
        log.info("Modelo carregado: versão %s", metadata.get("model_version"))

    def reload_if_changed(self) -> bool:
        """
        HOT RELOAD: se o arquivo do modelo mudou (novo treino), recarrega SEM
        reiniciar a API. Chamado periodicamente pelo scheduler.
        """
        try:
            current = self.model_path.stat().st_mtime
        except FileNotFoundError:
            return False
        if current > self._mtime:
            self.load()
            return True
        return False

    # --------------------------------------------------------------- consulta
    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "unknown")

    # -------------------------------------------------------------- inferência
    def predict(self, rows: list[dict]) -> list[dict]:
        """
        Recebe uma lista de dicts {feature: valor} e devolve, para cada um,
        {"predicted_class", "probabilities", "model_version"}.

        Inferência em LOTE (um único predict_proba para N linhas) é muito mais
        eficiente do que chamar o modelo N vezes.
        """
        if not self.is_ready:
            raise RuntimeError("Modelo não carregado")

        features = self.metadata["features"]
        # Reordena as colunas segundo o contrato salvo no treino
        X = pd.DataFrame(rows)[features]

        with self._lock:
            probas = self.pipeline.predict_proba(X)
            classes = self.metadata["classes"]
            version = self.version

        results = []
        for p in probas:
            idx = int(p.argmax())
            results.append(
                {
                    "predicted_class": classes[idx],
                    "probabilities": {c: round(float(v), 4) for c, v in zip(classes, p)},
                    "model_version": version,
                }
            )
        return results
