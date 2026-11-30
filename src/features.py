"""
Ingeniería de variables derivadas (TFM, Sección 3.3.2 / 6.1.5).

Reproduce la lógica de las secciones 1.2, 2.1 y 2.2 del notebook
`bitcoin_volatility_pipeline.ipynb`:

  - Variable objetivo: volatilidad realizada horaria (std de retornos log, ventana 24h)
  - Features retrospectivas para Isolation Forest (ventana 24h)
  - Partición temporal estricta 80/20 sin data leakage
  - Construcción de tensores para la LSTM (ventana de 24 pasos horarios)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ingestion import ROOT, PROCESSED_CSV

# ── Constantes (TFM, Sección 3.3.2) ──────────────────────────────────────────
WIN = 24            # Ventana de 24 horas para las features de Isolation Forest
LOOKBACK = 24       # Volatilidad realizada: std de retornos log en ventana 24h
LSTM_LOOKBACK = 24  # Ventana LSTM seleccionada (evaluadas 12/24/48/72h)
TRAIN_FRAC = 0.80   # Partición cronológica 80/20

# Features para Isolation Forest
IF_FEATURES = ["ret_mean_24h", "ret_std_24h", "vol_ratio", "vol_pct_change", "vol_zscore"]


def add_target_variables(df_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Construye la variable objetivo (Sección 1.2 del notebook):

      - log_ret        : retornos logarítmicos, r_t = ln(P_t / P_{t-1})
      - vol_realizada  : desviación estándar de retornos log en ventana
                         deslizante de 24 horas (proxy de volatilidad realizada)

    Elimina las observaciones iniciales sin historia suficiente.
    """
    df = df_ohlcv.copy()
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    df["vol_realizada"] = (
        df["log_ret"]
        .rolling(window=LOOKBACK, min_periods=LOOKBACK)
        .std()
    )
    df = df.dropna(subset=["vol_realizada", "log_ret"]).copy()

    print(f"Observaciones disponibles: {len(df):,}")
    print(f"Periodo: {df.index[0].date()} → {df.index[-1].date()}")
    return df


def temporal_split(df: pd.DataFrame, train_frac: float = TRAIN_FRAC):
    """
    Partición temporal estricta (sin barajar) en 80/20.
    """
    n_total = len(df)
    n_train = int(n_total * train_frac)
    df_train = df.iloc[:n_train].copy()
    df_test = df.iloc[n_train:].copy()
    return df_train, df_test, n_train


def build_if_features(df: pd.DataFrame):
    """
    Ingeniería de variables para Isolation Forest (Sección 2.1 del notebook).

    Variables retrospectivas sobre ventana de 24 horas:
      - ret_mean_24h   : media móvil de retornos
      - ret_std_24h    : desviación estándar móvil de retornos
      - vol_ratio      : ratio volatilidad actual vs. histórica (ventana 7 días)
      - vol_pct_change : cambio porcentual en volumen
      - vol_zscore     : Z-score de la volatilidad respecto a su distribución reciente

    Returns:
        df_feat  : DataFrame completo con las features (sin NaN)
        df_train : subconjunto de entrenamiento (80%)
        df_test  : subconjunto de test (20%)
        n_train  : número de observaciones de entrenamiento
    """
    df = df.copy()
    df["ret_mean_24h"] = df["log_ret"].rolling(WIN).mean()
    df["ret_std_24h"] = df["log_ret"].rolling(WIN).std()
    df["vol_ratio"] = df["vol_realizada"] / (df["vol_realizada"].rolling(WIN * 7).mean() + 1e-10)
    df["vol_pct_change"] = df["volume"].pct_change(WIN)
    df["vol_zscore"] = ((df["vol_realizada"] - df["vol_realizada"].rolling(WIN * 7).mean()) /
                        (df["vol_realizada"].rolling(WIN * 7).std() + 1e-10))

    df_feat = df.dropna(subset=IF_FEATURES + ["vol_realizada"]).copy()
    df_train, df_test, n_train = temporal_split(df_feat)

    print(f"Observaciones totales (con features): {len(df_feat):,}")
    print(f"Train : {len(df_train):,}  |  Test: {len(df_test):,}")
    print(f"Features IF: {IF_FEATURES}")

    return df_feat, df_train, df_test, n_train


def build_lstm_tensors(series: np.ndarray, lookback: int = LSTM_LOOKBACK):
    """
    Construye tensores (X, y) para entrenamiento LSTM (Sección 2.2 del notebook).
    X: (N, lookback)  — secuencia de entrada
    y: (N,)           — valor objetivo (volatilidad t+1)
    """
    X, y = [], []
    for i in range(len(series) - lookback):
        X.append(series[i: i + lookback])
        y.append(series[i + lookback])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y


def build_lstm_datasets(df_feat: pd.DataFrame, train_frac: float = TRAIN_FRAC):
    """
    Construye los tensores PyTorch para la LSTM a partir del dataset con features.

    Sin reescalado (preservar la heterocedasticidad para la pérdida NLL) y
    sin shuffle en el DataLoader (respetar el orden temporal).

    Returns:
        X_train_t, y_train_t, X_test_t, y_test_t : tensores de train/test
        idx_train_lstm, idx_test_lstm            : índices temporales de cada split
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    vol_all = df_feat["vol_realizada"].values.astype(np.float32)

    X_all, y_all = build_lstm_tensors(vol_all, LSTM_LOOKBACK)
    idx_all = df_feat.index[LSTM_LOOKBACK:]

    n_split = int(len(X_all) * train_frac)

    X_train_t = torch.tensor(X_all[:n_split]).unsqueeze(-1)   # (N, T, 1)
    y_train_t = torch.tensor(y_all[:n_split])
    X_test_t = torch.tensor(X_all[n_split:]).unsqueeze(-1)
    y_test_t = torch.tensor(y_all[n_split:])

    idx_train_lstm = idx_all[:n_split]
    idx_test_lstm = idx_all[n_split:]

    print(f"X_train: {tuple(X_train_t.shape)}  |  y_train: {tuple(y_train_t.shape)}")
    print(f"X_test : {tuple(X_test_t.shape)}  |  y_test : {tuple(y_test_t.shape)}")

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)  # serie temporal

    return {
        "X_train_t": X_train_t,
        "y_train_t": y_train_t,
        "X_test_t": X_test_t,
        "y_test_t": y_test_t,
        "idx_train_lstm": idx_train_lstm,
        "idx_test_lstm": idx_test_lstm,
        "train_loader": train_loader,
    }


def save_processed(df_feat: pd.DataFrame) -> None:
    """
    Persiste el dataset transformado (con variables derivadas) en data/processed/.
    """
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_csv(PROCESSED_CSV, index_label="timestamp")
    print(f"✅ Datos procesados guardados en {PROCESSED_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    from ingestion import load_or_fetch_data

    df_ohlcv = load_or_fetch_data()
    df_target = add_target_variables(df_ohlcv)
    df_feat, df_train, df_test, n_train = build_if_features(df_target)
    build_lstm_datasets(df_feat)
    save_processed(df_feat)
