"""
Entrenamiento y serialización del modelo Isolation Forest
(puerta de desacoplamiento de regímenes anómalos — TFM, Sección 3.3.3).

Reproduce la lógica de la sección 3.2 del notebook
`bitcoin_volatility_pipeline.ipynb`:

  - Entrenamiento SOLO con datos de training (n_estimators=200, contamination=0.05)
  - Etiquetado y anomaly score sobre todo el dataset (train + test)
  - Serialización en data/models/isolation_forest.pkl
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from features import IF_FEATURES, add_target_variables, build_if_features
from ingestion import MODELS_DIR, ROOT, load_or_fetch_data

SEED = 42
CONTAMINATION = 0.05  # TFM: ~5% observaciones anómalas (~1.2 horas anómalas/día)
N_ESTIMATORS = 200

IF_MODEL_PATH = MODELS_DIR / "isolation_forest.pkl"


def train_isolation_forest(df_train: pd.DataFrame) -> IsolationForest:
    """
    Entrena Isolation Forest SOLO con datos de training.
    """
    X_if_train = df_train[IF_FEATURES].values

    iso_forest = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=SEED,
        n_jobs=-1,
    )
    iso_forest.fit(X_if_train)
    print("✅ Isolation Forest entrenado")
    return iso_forest


def predict_anomalies(iso_forest: IsolationForest, df_feat: pd.DataFrame) -> pd.DataFrame:
    """
    Predice anomalías sobre TODO el dataset (train + test) y añade las
    columnas `is_anomaly` (-1 → anómalo) y `anomaly_score`.
    """
    df_feat = df_feat.copy()
    X_if_all = df_feat[IF_FEATURES].values

    anomaly_labels = iso_forest.predict(X_if_all)
    anomaly_scores = iso_forest.score_samples(X_if_all)  # más negativo = más anómalo

    df_feat["is_anomaly"] = (anomaly_labels == -1).astype(int)
    df_feat["anomaly_score"] = anomaly_scores

    n_anomalias = int(df_feat["is_anomaly"].sum())
    pct_anomalias = n_anomalias / len(df_feat) * 100

    print("\n📊 Isolation Forest — Estadísticas de detección:")
    print(f"   Total observaciones  : {len(df_feat):,}")
    print(f"   Anomalías detectadas : {n_anomalias:,}  ({pct_anomalias:.2f}%)")
    print(f"   Horas anómalas/día   : ~{n_anomalias / len(df_feat) * 24:.2f}h")

    return df_feat


def anomaly_threshold(iso_forest: IsolationForest, df_train: pd.DataFrame) -> float:
    """
    Umbral de anomalía: percentil 5 del anomaly score en el conjunto de
    entrenamiento (equivalente al nivel nominal contamination=0.05).
    """
    X_if_train = df_train[IF_FEATURES].values
    return float(np.percentile(iso_forest.score_samples(X_if_train), 5))


def save_isolation_forest(iso_forest: IsolationForest, threshold: float) -> None:
    """
    Serializa el modelo en data/models/isolation_forest.pkl.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(IF_MODEL_PATH, "wb") as f:
        pickle.dump(
            {"model": iso_forest, "features": IF_FEATURES, "threshold": threshold},
            f,
        )
    print(f"✅ Isolation Forest serializado en {IF_MODEL_PATH.relative_to(ROOT)}")


def load_isolation_forest():
    """
    Carga el modelo Isolation Forest serializado.
    """
    with open(IF_MODEL_PATH, "rb") as f:
        payload = pickle.load(f)
    return payload["model"], payload["features"], payload["threshold"]


def main():
    # ── Datos ─────────────────────────────────────────────────────────────────
    df_ohlcv = load_or_fetch_data()
    df_target = add_target_variables(df_ohlcv)
    df_feat, df_train, df_test, n_train = build_if_features(df_target)

    # ── Entrenamiento ─────────────────────────────────────────────────────────
    iso_forest = train_isolation_forest(df_train)
    df_feat = predict_anomalies(iso_forest, df_feat)

    df_test_if = df_feat.iloc[n_train:]
    print(f"\n   Anomalías en test    : {df_test_if['is_anomaly'].sum():,}")

    threshold = anomaly_threshold(iso_forest, df_train)
    save_isolation_forest(iso_forest, threshold)

    return iso_forest, df_feat


if __name__ == "__main__":
    main()
