"""
Orquestación completa del pipeline (TFM, Sección 6.2.3).

Ejecuta de principio a fin el flujo del notebook
`bitcoin_volatility_pipeline.ipynb`:

  1. Ingesta de datos OHLCV horarios de Binance (prioriza la copia local)
  2. Auditoría de calidad y construcción de la variable objetivo
  3. Grid search ARIMA (AIC) y entrenamiento de la línea base
  4. Ingeniería de variables y entrenamiento de Isolation Forest
  5. Construcción de tensores y entrenamiento de la LSTM apilada (NLL)
  6. Evaluación analítica: RMSE/MAE (OE1), cobertura probabilística (OE4)
     e impacto del desacoplamiento (OE2)
  7. Serialización de modelos en data/models/ y del dataset procesado
     en data/processed/

Uso:  python src/pipeline.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

import train_arima
import train_isolation_forest
import train_lstm
from features import (add_target_variables, build_if_features,
                      build_lstm_datasets, save_processed, temporal_split)
from ingestion import load_or_fetch_data
from train_lstm import CONFIDENCE, coverage_probability, rolling_coverage


def r2_score_manual(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Coeficiente de determinación R² (Sección 4.1 del notebook).
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def print_metrics_table(best_order, rmse_arima, mae_arima, r2_arima,
                        rmse_lstm_batch, mae_lstm_batch, r2_lstm,
                        rmse_lstm_stateful, mae_lstm_stateful) -> None:
    """
    Tabla comparativa de métricas (OE1).
    """
    print("=" * 60)
    print("  TABLA COMPARATIVA DE MÉTRICAS (OE1)")
    print("=" * 60)
    print(f"  {'Modelo':<25} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
    print("-" * 60)
    print(f"  {'ARIMA' + str(best_order):<25} {rmse_arima:>10.6f} {mae_arima:>10.6f} {r2_arima:>8.4f}")
    print(f"  {'LSTM Batch (NLL)':<25} {rmse_lstm_batch:>10.6f} {mae_lstm_batch:>10.6f} {r2_lstm:>8.4f}")
    print(f"  {'LSTM Stateful (NLL)':<25} {rmse_lstm_stateful:>10.6f} {mae_lstm_stateful:>10.6f}")
    print("=" * 60)


def decoupling_impact(df_feat: pd.DataFrame, y_test_np: np.ndarray,
                      mu_pred_clipped: np.ndarray, n_total: int) -> dict:
    """
    Impacto del desacoplamiento: RMSE de la LSTM con y sin anomalías
    del Isolation Forest (OE2).
    """
    # Etiquetas de anomalía para el conjunto de test LSTM (alineadas por posición)
    test_start_idx = n_total - len(y_test_np)
    anomaly_test = df_feat["is_anomaly"].values[test_start_idx: test_start_idx + len(y_test_np)]

    mask_normal = (anomaly_test == 0)
    mask_anomaly = (anomaly_test == 1)

    if mask_normal.sum() > 0:
        rmse_filtered = float(np.sqrt(mean_squared_error(
            y_test_np[mask_normal], mu_pred_clipped[mask_normal])))
        mae_filtered = float(mean_absolute_error(
            y_test_np[mask_normal], mu_pred_clipped[mask_normal]))
    else:
        rmse_filtered = np.nan
        mae_filtered = np.nan

    if mask_anomaly.sum() > 0:
        rmse_anomaly = float(np.sqrt(mean_squared_error(
            y_test_np[mask_anomaly], mu_pred_clipped[mask_anomaly])))
    else:
        rmse_anomaly = np.nan

    print("=" * 60)
    print("  IMPACTO DEL DESACOPLAMIENTO (OE2)")
    print("=" * 60)
    print(f"  Observaciones test total    : {len(y_test_np):,}")
    print(f"  Observaciones normales      : {mask_normal.sum():,}  "
          f"({mask_normal.sum() / len(mask_normal) * 100:.1f}%)")
    print(f"  Observaciones anómalas      : {mask_anomaly.sum():,}  "
          f"({mask_anomaly.sum() / len(mask_anomaly) * 100:.1f}%)")
    print()
    print(f"  RMSE post-filtro (sin anom) : {rmse_filtered:.6f}")
    print(f"  RMSE solo anomalías         : {rmse_anomaly:.6f}")

    return {
        "anomaly_test": anomaly_test,
        "mask_normal": mask_normal,
        "mask_anomaly": mask_anomaly,
        "rmse_filtered": rmse_filtered,
        "mae_filtered": mae_filtered,
        "rmse_anomaly": rmse_anomaly,
    }


def print_executive_summary(results: dict) -> None:
    """
    Resumen ejecutivo según los 5 Objetivos Específicos del Capítulo 3
    (equivalente a la celda final del notebook).
    """
    width = 66
    line = "═" * width

    print()
    print("╔" + line + "╗")
    print("║        RESUMEN EJECUTIVO — CAP. 3 TFM (CRISP-DM)".ljust(width + 1) + "║")
    print("╠" + line + "╣")
    print("║  OE1 — Línea base ARIMA".ljust(width + 1) + "║")
    print(f"║    RMSE ARIMA  : {results['rmse_arima']:.6f}".ljust(width + 1) + "║")
    print(f"║    RMSE LSTM   : {results['rmse_lstm']:.6f}".ljust(width + 1) + "║")
    print(f"║    Mejora      : {results['mejora_pct']:+.1f}%".ljust(width + 1) + "║")
    print("╠" + line + "╣")
    print("║  OE2 — Isolation Forest (contamination=0.05)".ljust(width + 1) + "║")
    print(f"║    RMSE filtrado : {results['rmse_filtered']:.6f}".ljust(width + 1) + "║")
    print(f"║    Mejora IF     : {results['mejora_iso']:+.1f}%".ljust(width + 1) + "║")
    print("╠" + line + "╣")
    print("║  OE3 — LSTM Stateful (PyTorch + NLL)".ljust(width + 1) + "║")
    print(f"║    RMSE stateful : {results['rmse_stateful']:.6f}".ljust(width + 1) + "║")
    print(f"║    Parámetros    : {results['n_params']:,}".ljust(width + 1) + "║")
    print("╠" + line + "╣")
    print("║  OE4 — Coverage Probability (IC 95%)".ljust(width + 1) + "║")
    print(f"║    Cobertura global : {results['cov_global'] * 100:.2f}%".ljust(width + 1) + "║")
    print(f"║    Desviación       : {results['cov_desviacion']:+.2f} pp".ljust(width + 1) + "║")
    print("╠" + line + "╣")
    print("║  OE5 — Panel interactivo (app/streamlit_app.py)".ljust(width + 1) + "║")
    print("║    streamlit run app/streamlit_app.py".ljust(width + 1) + "║")
    print("╚" + line + "╝")


def run_pipeline() -> dict:
    """
    Ejecuta el pipeline completo y retorna un diccionario con los
    artefactos y métricas de la última ejecución.
    """
    # ════════════════════════════════════════════════════════════════════
    # FASE 1 — Ingesta, calidad y variable objetivo
    # ════════════════════════════════════════════════════════════════════
    df_ohlcv = load_or_fetch_data()
    df_target = add_target_variables(df_ohlcv)

    # ════════════════════════════════════════════════════════════════════
    # FASE 3.1 — Línea base ARIMA: grid search + entrenamiento
    # ════════════════════════════════════════════════════════════════════
    df_train_gs, _, _ = temporal_split(df_target)
    vol_train = df_train_gs["vol_realizada"].values
    best_order, best_aic, df_arima_results = train_arima.arima_grid_search(
        vol_train, p_range=(0, 1, 2), d_range=(0, 1), q_range=(0, 1, 2), criterion="aic"
    )
    print(f"\n✅ Mejor orden ARIMA: {best_order}  |  AIC = {best_aic:.2f}")
    print("\nTop-5 combinaciones:")
    print(df_arima_results.head().to_string())

    # ════════════════════════════════════════════════════════════════════
    # FASE 2 — Ingeniería de variables (features IF + split + tensores)
    # ════════════════════════════════════════════════════════════════════
    df_feat, df_train, df_test, n_train = build_if_features(df_target)
    datasets = build_lstm_datasets(df_feat)
    save_processed(df_feat)

    # ════════════════════════════════════════════════════════════════════
    # FASE 3.1 — Entrenamiento ARIMA con el orden óptimo
    # ════════════════════════════════════════════════════════════════════
    print(f"\nEntrenando ARIMA{best_order} sobre el conjunto de entrenamiento...")
    arima_fit = train_arima.train_arima(df_train["vol_realizada"].values, best_order)
    print(arima_fit.summary())

    arima_forecast = train_arima.forecast_arima(arima_fit, n_test=len(df_test))
    train_arima.save_arima(arima_fit, best_order)

    y_test_arima = df_test["vol_realizada"].values
    rmse_arima = float(np.sqrt(mean_squared_error(y_test_arima, arima_forecast)))
    mae_arima = float(mean_absolute_error(y_test_arima, arima_forecast))
    print(f"\n📊 ARIMA{best_order} — Métricas out-of-sample:")
    print(f"   RMSE : {rmse_arima:.6f}")
    print(f"   MAE  : {mae_arima:.6f}")

    # ════════════════════════════════════════════════════════════════════
    # FASE 3.2 — Isolation Forest (puerta de desacoplamiento)
    # ════════════════════════════════════════════════════════════════════
    iso_forest = train_isolation_forest.train_isolation_forest(df_train)
    df_feat = train_isolation_forest.predict_anomalies(iso_forest, df_feat)
    threshold_score = train_isolation_forest.anomaly_threshold(iso_forest, df_train)
    train_isolation_forest.save_isolation_forest(iso_forest, threshold_score)

    df_test_if = df_feat.iloc[n_train:]
    print(f"\n   Anomalías en test    : {df_test_if['is_anomaly'].sum():,}")

    # ════════════════════════════════════════════════════════════════════
    # FASE 3.3 — LSTM apilada stateful (PyTorch + NLL)
    # ════════════════════════════════════════════════════════════════════
    device = train_lstm.set_seed()
    print(f"✅ Dispositivo PyTorch: {device}")
    print(f"✅ Versión PyTorch: {torch.__version__}")

    model = train_lstm.build_model(device)
    model, train_losses = train_lstm.train_model(model, datasets["train_loader"], device)

    mu_pred, sigma_pred, mu_pred_clipped = train_lstm.predict_batch(
        model, datasets["X_test_t"], device
    )
    mu_stateful, sigma_stateful = train_lstm.predict_stateful(
        model, datasets["X_test_t"], device
    )
    print(f"✅ Inferencia batch y stateful completadas sobre {len(mu_pred):,} observaciones")

    train_lstm.save_lstm(model)
    y_test_np = datasets["y_test_t"].numpy()

    # ════════════════════════════════════════════════════════════════════
    # FASE 4 — Evaluación analítica
    # ════════════════════════════════════════════════════════════════════
    rmse_lstm_batch = float(np.sqrt(mean_squared_error(y_test_np, mu_pred_clipped)))
    mae_lstm_batch = float(mean_absolute_error(y_test_np, mu_pred_clipped))
    rmse_lstm_stateful = float(np.sqrt(mean_squared_error(y_test_np, np.maximum(mu_stateful, 0))))
    mae_lstm_stateful = float(mean_absolute_error(y_test_np, np.maximum(mu_stateful, 0)))

    r2_arima = r2_score_manual(y_test_arima[:len(y_test_np)], arima_forecast[:len(y_test_np)])
    r2_lstm = r2_score_manual(y_test_np, mu_pred_clipped)

    print()
    print_metrics_table(best_order, rmse_arima, mae_arima, r2_arima,
                        rmse_lstm_batch, mae_lstm_batch, r2_lstm,
                        rmse_lstm_stateful, mae_lstm_stateful)
    mejora_pct = (rmse_arima - rmse_lstm_batch) / rmse_arima * 100
    print(f"\n📉 Reducción RMSE (ARIMA → LSTM): {mejora_pct:+.1f}%")

    # ── Cobertura probabilística (OE4) ────────────────────────────────────
    cov_global, lower_ci, upper_ci = coverage_probability(
        y_test_np, mu_pred_clipped, sigma_pred, CONFIDENCE
    )
    cov_stateful, _, _ = coverage_probability(
        y_test_np, np.maximum(mu_stateful, 0), sigma_stateful, CONFIDENCE
    )
    rolling_cov = rolling_coverage(y_test_np, mu_pred_clipped, sigma_pred, window=168)

    print("=" * 55)
    print("  COBERTURA PROBABILÍSTICA (OE4)")
    print("=" * 55)
    print(f"  Nivel nominal              : {CONFIDENCE * 100:.0f}%")
    print(f"  Cobertura LSTM Batch       : {cov_global * 100:.2f}%")
    print(f"  Cobertura LSTM Stateful    : {cov_stateful * 100:.2f}%")
    print(f"  Desviación vs. nominal     : {(cov_global - CONFIDENCE) * 100:+.2f} pp")
    print("=" * 55)
    print(f"\n📌 Rolling coverage (7d): media={rolling_cov.mean() * 100:.2f}%  "
          f"std={rolling_cov.std() * 100:.2f}%")

    # ── Impacto del desacoplamiento (OE2) ─────────────────────────────────
    decoupling = decoupling_impact(df_feat, y_test_np, mu_pred_clipped, len(df_feat))
    mejora_iso = ((rmse_lstm_batch - decoupling["rmse_filtered"]) / rmse_lstm_batch * 100
                  if not np.isnan(decoupling["rmse_filtered"]) else np.nan)
    if not np.isnan(mejora_iso):
        print(f"\n📉 Mejora RMSE con desacoplamiento: {mejora_iso:+.1f}%")

    # ════════════════════════════════════════════════════════════════════
    # RESUMEN EJECUTIVO
    # ════════════════════════════════════════════════════════════════════
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    results = {
        "best_order": best_order,
        "rmse_arima": rmse_arima,
        "mae_arima": mae_arima,
        "r2_arima": r2_arima,
        "rmse_lstm": rmse_lstm_batch,
        "mae_lstm": mae_lstm_batch,
        "r2_lstm": r2_lstm,
        "rmse_stateful": rmse_lstm_stateful,
        "mejora_pct": mejora_pct,
        "cov_global": cov_global,
        "cov_desviacion": (cov_global - CONFIDENCE) * 100,
        "rmse_filtered": decoupling["rmse_filtered"],
        "mejora_iso": mejora_iso,
        "n_params": n_params,
    }
    print_executive_summary(results)

    return {
        "results": results,
        "model": model,
        "iso_forest": iso_forest,
        "arima_fit": arima_fit,
        "arima_forecast": arima_forecast,
        "df_feat": df_feat,
        "datasets": datasets,
        "mu_pred_clipped": mu_pred_clipped,
        "sigma_pred": sigma_pred,
        "lower_ci": lower_ci,
        "upper_ci": upper_ci,
        "decoupling": decoupling,
        "train_losses": train_losses,
    }


if __name__ == "__main__":
    run_pipeline()
