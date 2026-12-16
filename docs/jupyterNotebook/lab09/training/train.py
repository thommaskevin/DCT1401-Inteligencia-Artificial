"""
==============================================================================
 PIPELINE DE TREINAMENTO  -  Decision Tree (Iris)  ->  artefatos para a API
==============================================================================
Objetivo didático
-----------------
Mostrar o caminho COMPLETO de um modelo de ML até a produção:

    dados -> split -> pipeline (pré-processamento + modelo) -> busca de
    hiperparâmetros (cross-validation) -> avaliação no TESTE -> exportação

Ponto-chave: exportamos o PIPELINE INTEIRO (imputer + árvore), e não só a árvore.
Assim a API nunca precisa "lembrar" como pré-processar os dados: quem treinou
o modelo garante que o mesmo tratamento é aplicado na inferência.
Isso evita o clássico "training-serving skew" (treino e produção divergentes).

Como executar (a partir da raiz do projeto):
    python training/train.py
    python training/train.py --version 1.1.0 --output-dir artifacts

Saídas em  artifacts/ :
    model.joblib          -> pipeline treinado (é isto que a API carrega)
    metadata.json         -> contrato do modelo (features, classes, métricas, hash...)
    tree.png              -> visualização da árvore (para slides/relatórios)
    confusion_matrix.png  -> matriz de confusão no conjunto de teste
    tree_rules.txt        -> regras da árvore em texto (explicabilidade)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # backend sem janela: funciona em servidor/Docker/CI
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# Semente fixa => resultados reprodutíveis (mesma aula, mesmo resultado)
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Nomes das features. A ORDEM IMPORTA: a API precisa montar o vetor de entrada
# exatamente nesta ordem. Por isso ela é salva no metadata.json (o "contrato").
# ----------------------------------------------------------------------------
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Carrega o dataset Iris como DataFrame e padroniza os nomes das colunas."""
    iris = load_iris(as_frame=True)
    X = iris.data.copy()
    X.columns = FEATURES  # nomes em snake_case, bons para JSON/API
    y = iris.target.copy()
    class_names = list(iris.target_names)  # ['setosa', 'versicolor', 'virginica']
    return X, y, class_names


def build_pipeline() -> Pipeline:
    """
    Monta o Pipeline do scikit-learn.

    Etapa 1 - imputer: troca valores ausentes (NaN) pela mediana do treino.
              Árvores do sklearn recentes aceitam NaN, mas mantemos o imputer
              para mostrar o conceito de "pré-processamento versionado junto
              com o modelo".
    Etapa 2 - clf: a Decision Tree propriamente dita.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]
    )


def sha256_of_file(path: Path) -> str:
    """Hash do arquivo do modelo: identifica EXATAMENTE qual binário está em produção."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main(version: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. DADOS
    X, y, class_names = load_data()
    print(f"[1/6] Dados carregados: {X.shape[0]} amostras, {X.shape[1]} features")

    # ------------------------------------------------------------------ 2. SPLIT
    # stratify=y mantém a proporção das classes em treino e teste.
    # O conjunto de TESTE só é usado UMA vez, no final, para a nota honesta.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[2/6] Split: treino={len(X_train)}  teste={len(X_test)}")

    # ------------------------------------------------- 3. BUSCA DE HIPERPARÂMETROS
    # O prefixo "clf__" indica que o parâmetro pertence à etapa 'clf' do Pipeline.
    param_grid = {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [2, 3, 4, 5, None],   # limitar a profundidade evita overfitting
        "clf__min_samples_leaf": [1, 2, 4],     # mínimo de amostras por folha
    }
    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=param_grid,
        cv=5,                   # validação cruzada 5-fold DENTRO do treino
        scoring="f1_macro",     # média do F1 das classes
        n_jobs=-1,              # usa todos os núcleos
    )
    search.fit(X_train, y_train)
    best_model: Pipeline = search.best_estimator_
    print(f"[3/6] Melhores hiperparâmetros: {search.best_params_}")
    print(f"      F1-macro (CV): {search.best_score_:.4f}")

    # ------------------------------------------------------------ 4. AVALIAÇÃO
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"[4/6] Teste: accuracy={acc:.4f}  f1_macro={f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # ------------------------------------------------- 5. ARTEFATOS EXPLICATIVOS
    tree = best_model.named_steps["clf"]

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_tree(tree, feature_names=FEATURES, class_names=class_names,
              filled=True, rounded=True, fontsize=9, ax=ax)
    fig.savefig(output_dir / "tree.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=class_names, cmap="Blues", ax=ax
    )
    ax.set_title("Matriz de confusão (teste)")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    (output_dir / "tree_rules.txt").write_text(
        export_text(tree, feature_names=FEATURES), encoding="utf-8"
    )
    print("[5/6] Gráficos e regras da árvore salvos")

    # ------------------------------------------------------------- 6. EXPORTAÇÃO
    model_path = output_dir / "model.joblib"
    joblib.dump(best_model, model_path)  # serializa o Pipeline COMPLETO

    # O metadata.json é o "contrato" entre o time de ciência de dados e a API.
    metadata = {
        "model_name": "iris-decision-tree",
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": FEATURES,                                  # ordem esperada
        "classes": class_names,                                # índice -> rótulo
        "best_params": {k: v for k, v in search.best_params_.items()},
        "metrics": {
            "cv_f1_macro": round(float(search.best_score_), 4),
            "test_accuracy": round(float(acc), 4),
            "test_f1_macro": round(float(f1), 4),
        },
        "feature_importances": dict(
            zip(FEATURES, [round(float(v), 4) for v in tree.feature_importances_])
        ),
        # Reprodutibilidade: o .joblib só é garantido na MESMA versão do sklearn.
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "model_sha256": sha256_of_file(model_path),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[6/6] Modelo exportado em {model_path}")
    print(f"      versão={version}  sha256={metadata['model_sha256'][:12]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina a Decision Tree e exporta artefatos")
    parser.add_argument("--version", default="1.0.0", help="versão semântica do modelo")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "artifacts"),
        help="pasta onde salvar os artefatos",
    )
    args = parser.parse_args()
    main(args.version, Path(args.output_dir))
    sys.exit(0)
