"""
Entrenamiento y serialización del modelo ARIMA (línea base econométrica).

Reproduce la lógica de las secciones 1.4 y 3.1 del notebook
`bitcoin_volatility_pipeline.ipynb`:

  - Grid search sobre los órdenes (p, d, q) minimizando el AIC,
    usando solo el conjunto de entrenamiento (sin data leakage)
  - Entrenamiento del ARIMA con el orden óptimo
  - Predicción out-of-sample y métricas RMSE / MAE
  - Serialización del modelo ajustado en data/models/arima_model.pkl
"""

from __future__ import annotations

import pickle
from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from tqdm.auto import tqdm

from features import add_target_variables, build_if_features, temporal_split
from ingestion import MODELS_DIR, ROOT, load_or_fetch_data

ARIMA_MODEL_PATH = MODELS_DIR / "arima_model.pkl"


def arima_grid_search(series: np.ndarray,
                      p_range=(0, 1, 2),
                      d_range=(0, 1),
                      q_range=(0, 1, 2),
                      criterion: str = "aic") -> tuple:
    """
    Realiza un grid search sobre los órdenes (p,d,q) del modelo ARIMA.
    Minimiza el criterio de información especificado (AIC o BIC).
    """
    best_score = np.inf
    best_order = None
    results_list = []

    combos = list(product(p_range, d_range, q_range))
    print(f"Evaluando {len(combos)} combinaciones (p,d,q)...")

    for order in tqdm(combos):
        try:
            model = ARIMA(series, order=order)
            fit = model.fit(method_kwargs={"warn_convergence": False})
            score = fit.aic if criterion == "aic" else fit.bic
            results_list.append({"order": order, "AIC": fit.aic, "BIC": fit.bic})
            if score < best_score:
                best_score = score
                best_order = order
        except Exception:
            pass

    df_results = pd.DataFrame(results_list).sort_values(criterion.upper())
    return best_order, best_score, df_results


def train_arima(series_train: np.ndarray, order: tuple):
    """
    Entrena el ARIMA con el orden indicado sobre la serie de entrenamiento.
    """
    arima_model = ARIMA(series_train, order=order)
    arima_fit = arima_model.fit()
    return arima_fit


def forecast_arima(arima_fit, n_test: int) -> np.ndarray:
    """
    Predicción out-of-sample (conjunto de test).
    """
    arima_forecast = arima_fit.forecast(steps=n_test)
    return np.array(arima_forecast)


def save_arima(arima_fit, order: tuple) -> None:
    """
    Serializa el modelo ajustado en data/models/arima_model.pkl.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARIMA_MODEL_PATH, "wb") as f:
        pickle.dump({"order": order, "fit": arima_fit}, f)
    print(f"✅ ARIMA serializado en {ARIMA_MODEL_PATH.relative_to(ROOT)}")


def load_arima():
    """
    Carga el modelo ARIMA serializado.
    """
    with open(ARIMA_MODEL_PATH, "rb") as f:
        payload = pickle.load(f)
    return payload["fit"], payload["order"]


def main():
    # ── Datos ─────────────────────────────────────────────────────────────────
    df_ohlcv = load_or_fetch_data()
    df_target = add_target_variables(df_ohlcv)

    # Partición temporal 80/20 previa para no usar datos de test en la
    # selección de órdenes (Sección 1.4 del notebook)
    df_train_gs, _, _ = temporal_split(df_target)

    vol_train = df_train_gs["vol_realizada"].values
    best_order, best_aic, df_arima_results = arima_grid_search(
        vol_train, p_range=(0, 1, 2), d_range=(0, 1), q_range=(0, 1, 2), criterion="aic"
    )
    print(f"\n✅ Mejor orden ARIMA: {best_order}  |  AIC = {best_aic:.2f}")
    print("\nTop-5 combinaciones:")
    print(df_arima_results.head().to_string())

    # ── Entrenamiento con el dataset final de features (Sección 3.1) ─────────
    _, df_train, df_test, _ = build_if_features(df_target)

    print(f"\nEntrenando ARIMA{best_order} sobre el conjunto de entrenamiento...")
    arima_fit = train_arima(df_train["vol_realizada"].values, best_order)
    print(arima_fit.summary())

    arima_forecast = forecast_arima(arima_fit, n_test=len(df_test))

    save_arima(arima_fit, best_order)

    np.save(MODELS_DIR / "arima_forecast.npy", arima_forecast)
    print(f"✅ Predicciones out-of-sample guardadas en "
          f"{(MODELS_DIR / 'arima_forecast.npy').relative_to(ROOT)}")

    return arima_fit, best_order, arima_forecast


if __name__ == "__main__":
    main()
