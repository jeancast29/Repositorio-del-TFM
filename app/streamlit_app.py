"""
Aplicación Streamlit de visualización (TFM, Sección 6.2.3 / OE5).

Reproduce los tres paneles analíticos de la Fase 5 del notebook
`bitcoin_volatility_pipeline.ipynb` sobre los modelos entrenados por
`src/pipeline.py`:

  1. Panel Comparativa  — Series temporales superpuestas (OE1)
  2. Panel Calibración  — Cobertura probabilística rolling (OE4)
  3. Panel Anomalías    — Marcadores de intervenciones del Isolation Forest (OE2)
  4. Dashboard unificado — Los tres paneles en una figura compuesta

Uso:  streamlit run app/streamlit_app.py

Los modelos se leen de data/models/ (.pkl ARIMA e Isolation Forest, .pt LSTM)
y los datos se cargan con la misma estrategia «local-first» del pipeline
(data/raw/btc_usdt_1h.csv; consulta a la API solo si el archivo no existe).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp
import streamlit as st
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Permite importar los módulos de src/ al ejecutar desde app/ ─────────────
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

import features  # noqa: E402
import train_arima  # noqa: E402
import train_isolation_forest  # noqa: E402
import train_lstm  # noqa: E402
from ingestion import RAW_CSV, load_or_fetch_data  # noqa: E402
from train_lstm import CONFIDENCE  # noqa: E402

ROLLING_WIN = 168  # 7 días, ventana de la cobertura rolling

st.set_page_config(
    page_title="Bitcoin Volatility Pipeline",
    page_icon="₿",
    layout="wide",
)


# ══════════════════════════════════════════════════════════════════════════════
# Carga de artefactos (cacheada)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Cargando datos OHLCV...")
def load_data() -> pd.DataFrame:
    return load_or_fetch_data()


@st.cache_data(show_spinner="Generando variables derivadas...")
def load_features(df_ohlcv: pd.DataFrame):
    df_target = features.add_target_variables(df_ohlcv)
    df_feat, df_train, df_test, n_train = features.build_if_features(df_target)
    datasets = features.build_lstm_datasets(df_feat)
    return df_feat, df_train, df_test, n_train, datasets


@st.cache_resource(show_spinner="Cargando modelos serializados...")
def load_models():
    arima_fit, arima_order = train_arima.load_arima()
    iso_forest, if_features, threshold = train_isolation_forest.load_isolation_forest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm_model = train_lstm.load_lstm(device)
    return {
        "arima_fit": arima_fit,
        "arima_order": arima_order,
        "iso_forest": iso_forest,
        "if_features": if_features,
        "threshold": threshold,
        "lstm": lstm_model,
        "device": device,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Construcción del estado de la aplicación
# ══════════════════════════════════════════════════════════════════════════════

models_ready = (train_arima.ARIMA_MODEL_PATH.exists()
                and train_isolation_forest.IF_MODEL_PATH.exists()
                and train_lstm.LSTM_MODEL_PATH.exists())

st.title("🪐 Dashboard Analítico — Bitcoin Volatility Pipeline")
st.caption("TFM · Evaluación comparativa de modelos de predicción de volatilidad en "
           "Bitcoin mediante un pipeline de desacoplamiento de regímenes anómalos")

if not RAW_CSV.exists() and not models_ready:
    st.error(
        "No se encontraron ni datos crudos (`data/raw/`) ni modelos (`data/models/`).\n\n"
        "Ejecuta primero el pipeline para descargar los datos y entrenar los modelos:\n\n"
        "```bash\npython src/pipeline.py\n```"
    )
    st.stop()

df_ohlcv = load_data()
df_feat, df_train, df_test, n_train, datasets = load_features(df_ohlcv)

if not models_ready:
    st.warning(
        "Los modelos no están entrenados todavía. Solo se muestra la serie de "
        "volatilidad. Ejecuta `python src/pipeline.py` para generarlos."
    )
    st.line_chart(df_feat["vol_realizada"], height=420)
    st.stop()

models = load_models()

# Etiquetado de anomalías sobre todo el dataset (mismo paso que el pipeline)
df_feat = train_isolation_forest.predict_anomalies(models["iso_forest"], df_feat)

# ── Inferencia LSTM (batch) y predicción ARIMA ───────────────────────────────
with st.spinner("Ejecutando inferencia sobre el conjunto de test..."):
    device = models["device"]
    mu_pred, sigma_pred, mu_pred_clipped = train_lstm.predict_batch(
        models["lstm"], datasets["X_test_t"], device
    )

y_test_np = datasets["y_test_t"].numpy()
test_index = datasets["idx_test_lstm"][:len(y_test_np)]

arima_forecast = train_arima.forecast_arima(models["arima_fit"], n_test=len(df_test))
arima_forecast = np.array(arima_forecast)
y_test_arima = df_test["vol_realizada"].values

# ── Métricas comparativas (OE1) ──────────────────────────────────────────────
rmse_arima = np.sqrt(mean_squared_error(y_test_arima, arima_forecast))
mae_arima = mean_absolute_error(y_test_arima, arima_forecast)
rmse_lstm = np.sqrt(mean_squared_error(y_test_np, mu_pred_clipped))
mae_lstm = mean_absolute_error(y_test_np, mu_pred_clipped)
mejora_pct = (rmse_arima - rmse_lstm) / rmse_arima * 100

# ── Etiquetas de anomalía alineadas al test LSTM (OE2) ──────────────────────
test_start_idx = len(df_feat) - len(y_test_np)
anomaly_test = df_feat["is_anomaly"].values[test_start_idx: test_start_idx + len(y_test_np)]
mask_anomaly = (anomaly_test == 1)
mask_normal = (anomaly_test == 0)

anomaly_times = test_index[mask_anomaly]
anomaly_vols = y_test_np[mask_anomaly]
anomaly_score_test = df_feat["anomaly_score"].values[test_start_idx: test_start_idx + len(test_index)]

rmse_filtered = (np.sqrt(mean_squared_error(y_test_np[mask_normal], mu_pred_clipped[mask_normal]))
                 if mask_normal.sum() > 0 else np.nan)
mejora_iso = ((rmse_lstm - rmse_filtered) / rmse_lstm * 100
              if not np.isnan(rmse_filtered) else np.nan)

# ══════════════════════════════════════════════════════════════════════════════
# Barra lateral
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("⚙ Configuración")
    confidence = st.select_slider(
        "Nivel de confianza (IC)",
        options=[0.90, 0.95, 0.99],
        value=CONFIDENCE,
        format_func=lambda v: f"{v * 100:.0f}%",
    )

    st.divider()
    st.subheader("📄 Artefactos")
    st.markdown(
        f"- Orden ARIMA: `{models['arima_order']}`\n"
        f"- Isolation Forest: `contamination=0.05`\n"
        f"- LSTM: 2×{train_lstm.HIDDEN_SIZE}, pérdida NLL\n"
        f"- Dispositivo: `{device}`"
    )

    st.divider()
    st.subheader("📊 Métricas (test)")
    st.metric("RMSE ARIMA", f"{rmse_arima:.5f}")
    st.metric("RMSE LSTM", f"{rmse_lstm:.5f}", delta=f"{mejora_pct:+.1f}%")
    st.metric("Anomalías (test)", f"{mask_anomaly.sum():,}")

# ══════════════════════════════════════════════════════════════════════════════
# Cobertura probabilística con el nivel de confianza seleccionado (OE4)
# ══════════════════════════════════════════════════════════════════════════════

cov_global, lower_ci, upper_ci = train_lstm.coverage_probability(
    y_test_np, mu_pred_clipped, sigma_pred, confidence
)
rolling_cov = train_lstm.rolling_coverage(
    y_test_np, mu_pred_clipped, sigma_pred, window=ROLLING_WIN, confidence=confidence
)
rolling_idx = test_index[ROLLING_WIN - 1:len(y_test_np)]

# ══════════════════════════════════════════════════════════════════════════════
# Paneles
# ══════════════════════════════════════════════════════════════════════════════

tab_comp, tab_cal, tab_anom, tab_dash = st.tabs(
    ["📈 Comparativa (OE1)", "🎯 Calibración (OE4)", "🚨 Anomalías (OE2)", "🪐 Dashboard"]
)

# ── Panel Comparativa (OE1) ──────────────────────────────────────────────────
with tab_comp:
    fig_comp = go.Figure()

    fig_comp.add_trace(go.Scatter(
        x=test_index, y=y_test_np,
        name="Volatilidad Real",
        line=dict(color="#00d4ff", width=1.5),
        opacity=0.9,
    ))
    fig_comp.add_trace(go.Scatter(
        x=test_index, y=np.maximum(arima_forecast[:len(test_index)], 0),
        name=f"ARIMA{models['arima_order']} (línea base)",
        line=dict(color="#ff6b35", width=1.5, dash="dash"),
        opacity=0.8,
    ))
    fig_comp.add_trace(go.Scatter(
        x=test_index, y=mu_pred_clipped[:len(test_index)],
        name="LSTM Stateful (NLL)",
        line=dict(color="#7fff00", width=1.5),
        opacity=0.85,
    ))
    fig_comp.add_trace(go.Scatter(
        x=list(test_index) + list(test_index[::-1]),
        y=list(upper_ci[:len(test_index)]) + list(lower_ci[:len(test_index)][::-1]),
        fill="toself",
        fillcolor="rgba(127, 255, 0, 0.10)",
        line=dict(color="rgba(255,255,255,0)"),
        name=f"IC {confidence * 100:.0f}% LSTM",
        showlegend=True,
    ))

    fig_comp.update_layout(
        title=dict(
            text="<b>Panel Comparativa</b> — Volatilidad realizada vs. predicciones (Conjunto de Test)",
            font=dict(size=18, color="white"),
        ),
        xaxis_title="Fecha/Hora (UTC)",
        yaxis_title="Volatilidad Realizada (σ retornos log)",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        height=500,
        annotations=[
            dict(
                text=f"RMSE ARIMA: {rmse_arima:.5f}  |  RMSE LSTM: {rmse_lstm:.5f}  |  "
                     f"Mejora: {mejora_pct:+.1f}%",
                xref="paper", yref="paper", x=0.5, y=-0.12,
                showarrow=False, font=dict(size=12, color="#aaa"), align="center",
            )
        ],
    )
    st.plotly_chart(fig_comp, use_container_width=True)

# ── Panel Calibración (OE4) ──────────────────────────────────────────────────
with tab_cal:
    fig_cal = sp.make_subplots(
        rows=2, cols=1,
        subplot_titles=[
            "Cobertura probabilística rolling (ventana 7 días)",
            "Distribución de la cobertura",
        ],
        row_heights=[0.65, 0.35],
        vertical_spacing=0.12,
    )

    fig_cal.add_trace(
        go.Scatter(
            x=rolling_idx[:len(rolling_cov)],
            y=rolling_cov * 100,
            name="Cobertura Empírica (%)",
            line=dict(color="#7fff00", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(127,255,0,0.08)",
        ),
        row=1, col=1,
    )
    fig_cal.add_hline(
        y=confidence * 100,
        line=dict(color="#ff4444", dash="dash", width=2),
        annotation_text=f"Nivel nominal {confidence * 100:.0f}%",
        annotation_position="right",
        row=1, col=1,
    )
    fig_cal.add_trace(
        go.Histogram(
            x=rolling_cov * 100,
            name="Distribución cobertura",
            marker_color="#00d4ff",
            nbinsx=40,
            opacity=0.75,
        ),
        row=2, col=1,
    )
    fig_cal.add_vline(
        x=confidence * 100,
        line=dict(color="#ff4444", dash="dash", width=2),
        row=2, col=1,
    )

    fig_cal.update_layout(
        title=dict(
            text=f"<b>Panel Calibración Probabilística</b> — Coverage Probability (OE4, "
                 f"IC {confidence * 100:.0f}%)",
            font=dict(size=18, color="white"),
        ),
        template="plotly_dark",
        hovermode="x unified",
        height=600,
        showlegend=False,
        annotations=[
            dict(
                text=f"Cobertura global: {cov_global * 100:.2f}%  |  "
                     f"Nivel nominal: {confidence * 100:.0f}%  |  "
                     f"Desviación: {(cov_global - confidence) * 100:+.2f} pp",
                xref="paper", yref="paper", x=0.5, y=-0.08,
                showarrow=False, font=dict(size=12, color="#aaa"), align="center",
            )
        ],
    )
    fig_cal.update_yaxes(title_text="Cobertura (%)", row=1, col=1)
    fig_cal.update_yaxes(title_text="Frecuencia", row=2, col=1)
    fig_cal.update_xaxes(title_text="Cobertura (%)", row=2, col=1)
    st.plotly_chart(fig_cal, use_container_width=True)

# ── Panel Anomalías (OE2) ────────────────────────────────────────────────────
with tab_anom:
    fig_anom = sp.make_subplots(
        rows=2, cols=1,
        subplot_titles=[
            "Volatilidad realizada con marcadores de anomalías",
            "Anomaly Score (Isolation Forest)",
        ],
        row_heights=[0.60, 0.40],
        shared_xaxes=True,
        vertical_spacing=0.08,
    )

    fig_anom.add_trace(
        go.Scatter(
            x=test_index, y=y_test_np,
            name="Volatilidad Real",
            line=dict(color="#00d4ff", width=1),
            opacity=0.8,
        ),
        row=1, col=1,
    )
    fig_anom.add_trace(
        go.Scatter(
            x=anomaly_times,
            y=anomaly_vols,
            mode="markers",
            name="Anomalía detectada (IF)",
            marker=dict(
                color="#ff4444",
                size=6,
                symbol="x",
                line=dict(width=1.5, color="#ff0000"),
            ),
        ),
        row=1, col=1,
    )
    fig_anom.add_trace(
        go.Scatter(
            x=test_index, y=mu_pred_clipped[:len(test_index)],
            name="LSTM Pred.",
            line=dict(color="#7fff00", width=1, dash="dot"),
            opacity=0.6,
        ),
        row=1, col=1,
    )
    fig_anom.add_trace(
        go.Scatter(
            x=test_index,
            y=anomaly_score_test,
            name="Anomaly Score",
            line=dict(color="#ffa500", width=1),
            fill="tozeroy",
            fillcolor="rgba(255,165,0,0.08)",
        ),
        row=2, col=1,
    )
    fig_anom.add_hline(
        y=models["threshold"],
        line=dict(color="#ff4444", dash="dash", width=1.5),
        annotation_text="Umbral IF (5%)",
        annotation_position="right",
        row=2, col=1,
    )

    fig_anom.update_layout(
        title=dict(
            text="<b>Panel Anomalías</b> — Isolation Forest (contamination=0.05) (OE2)",
            font=dict(size=18, color="white"),
        ),
        template="plotly_dark",
        hovermode="x unified",
        height=600,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=[
            dict(
                text=f"Anomalías detectadas: {mask_anomaly.sum():,} "
                     f"({mask_anomaly.sum() / len(anomaly_test) * 100:.1f}%)  |  "
                     f"RMSE sin anomalías: {rmse_filtered:.5f}  |  Mejora: {mejora_iso:+.1f}%",
                xref="paper", yref="paper", x=0.5, y=-0.06,
                showarrow=False, font=dict(size=12, color="#aaa"), align="center",
            )
        ],
    )
    fig_anom.update_yaxes(title_text="Volatilidad (σ)", row=1, col=1)
    fig_anom.update_yaxes(title_text="Score", row=2, col=1)
    fig_anom.update_xaxes(title_text="Fecha/Hora (UTC)", row=2, col=1)
    st.plotly_chart(fig_anom, use_container_width=True)

# ── Dashboard unificado ──────────────────────────────────────────────────────
with tab_dash:
    fig_dash = sp.make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            "① Panel Comparativa — Volatilidad Real vs. ARIMA vs. LSTM (OE1)",
            "② Panel Calibración — Coverage Probability rolling 7d (OE4)",
            "③ Panel Anomalías — Isolation Forest (OE2)",
        ],
        row_heights=[0.40, 0.30, 0.30],
        shared_xaxes=True,
        vertical_spacing=0.06,
    )

    # Panel 1
    fig_dash.add_trace(go.Scatter(x=test_index, y=y_test_np,
        name="Real", line=dict(color="#00d4ff", width=1), opacity=0.9), row=1, col=1)
    fig_dash.add_trace(go.Scatter(x=test_index, y=np.maximum(arima_forecast[:len(test_index)], 0),
        name="ARIMA", line=dict(color="#ff6b35", dash="dash", width=1.2)), row=1, col=1)
    fig_dash.add_trace(go.Scatter(x=test_index, y=mu_pred_clipped[:len(test_index)],
        name="LSTM", line=dict(color="#7fff00", width=1.2)), row=1, col=1)
    fig_dash.add_trace(go.Scatter(
        x=list(test_index) + list(test_index[::-1]),
        y=list(upper_ci[:len(test_index)]) + list(lower_ci[:len(test_index)][::-1]),
        fill="toself", fillcolor="rgba(127,255,0,0.08)",
        line=dict(color="rgba(0,0,0,0)"), name=f"IC {confidence * 100:.0f}%"), row=1, col=1)

    # Panel 2
    fig_dash.add_trace(go.Scatter(
        x=rolling_idx[:len(rolling_cov)], y=rolling_cov * 100,
        name="Cobertura (%)", line=dict(color="#7fff00", width=1.2),
        fill="tozeroy", fillcolor="rgba(127,255,0,0.06)"), row=2, col=1)
    fig_dash.add_hline(y=confidence * 100, line=dict(color="#ff4444", dash="dash", width=1.5),
        annotation_text=f"{confidence * 100:.0f}%", row=2, col=1)

    # Panel 3
    fig_dash.add_trace(go.Scatter(x=test_index, y=y_test_np,
        name="Volatilidad", line=dict(color="#00d4ff", width=0.8), opacity=0.6,
        showlegend=False), row=3, col=1)
    fig_dash.add_trace(go.Scatter(x=anomaly_times, y=anomaly_vols,
        mode="markers", name="Anomalía IF",
        marker=dict(color="#ff4444", size=5, symbol="x")), row=3, col=1)

    fig_dash.update_layout(
        title=dict(
            text="<b>Dashboard Analítico — Bitcoin Volatility Pipeline</b> (Cap. 3 TFM)",
            font=dict(size=20, color="white"),
        ),
        template="plotly_dark",
        hovermode="x unified",
        height=900,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig_dash.update_yaxes(title_text="σ", row=1, col=1)
    fig_dash.update_yaxes(title_text="Cob. (%)", row=2, col=1)
    fig_dash.update_yaxes(title_text="σ", row=3, col=1)
    fig_dash.update_xaxes(title_text="Fecha/Hora (UTC)", row=3, col=1)
    st.plotly_chart(fig_dash, use_container_width=True)

# ── Detalle de datos ─────────────────────────────────────────────────────────
with st.expander("🔎 Ver datos procesados (data/processed/)"):
    st.dataframe(df_feat.tail(500), use_container_width=True)

st.caption(
    "Datos: Binance API (BTCUSDT, velas horarias, 3 años) · "
    "Reparto train/test 80/20 cronológico · Semilla estocástica: 42"
)
