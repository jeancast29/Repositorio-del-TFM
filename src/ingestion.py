"""
Ingesta de datos — Descarga de velas OHLCV horarias de Bitcoin (BTCUSDT)
desde la API pública de Binance.

Reproduce la lógica de las secciones 1.1 y 1.1b del notebook
`bitcoin_volatility_pipeline.ipynb`, reorganizada en funciones e
independiente del entorno de ejecución.

Comportamiento «local-first» (TFM, Sección 6.3.3): si el CSV con los datos
crudos ya existe en data/raw/, se carga desde disco y solo se consulta la
API cuando el archivo no existe en la ruta esperada. Esto garantiza la
reproducibilidad frente a correcciones post-hoc del histórico de Binance.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

# ── Rutas del repositorio ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

RAW_CSV = RAW_DIR / "btc_usdt_1h.csv"                # Datos crudos descargados de Binance
PROCESSED_CSV = PROCESSED_DIR / "btc_usdt_1h_features.csv"  # Datos con variables derivadas

# ── Parámetros de ingesta ────────────────────────────────────────────────────
SYMBOL = "BTCUSDT"
INTERVAL = "1h"
YEARS_BACK = 3
MAX_GAP_H_FFILL = 3  # Huecos ≤ 3h se imputan con ffill; los mayores se eliminan


def fetch_binance_klines(symbol: str = SYMBOL,
                         interval: str = INTERVAL,
                         start_ms: int | None = None,
                         end_ms: int | None = None,
                         limit: int = 1000) -> pd.DataFrame:
    """
    Descarga klines (OHLCV) de la API pública de Binance.
    Retorna DataFrame con columnas: open, high, low, close, volume, timestamp.

    Se utiliza el mirror de datos públicos data-api.binance.vision, que
    devuelve exactamente el mismo formato JSON que api.binance.com y evita
    interrupciones por restricciones geográficas.
    """
    base_url = "https://data-api.binance.vision/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit,
    }
    if start_ms:
        params["startTime"] = start_ms
    if end_ms:
        params["endTime"] = end_ms

    resp = requests.get(base_url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(data, columns=columns)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df[["timestamp", "open", "high", "low", "close", "volume"]].set_index("timestamp")


def fetch_full_history(symbol: str = SYMBOL,
                       interval: str = INTERVAL,
                       years_back: int = YEARS_BACK) -> pd.DataFrame:
    """
    Descarga el historial completo página a página (limit=1000 por request).
    """
    end_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=years_back)).timestamp() * 1000)

    frames = []
    current_start = start_ms
    print(f"Descargando datos {symbol} {interval} ({years_back} años)...")

    while current_start < end_ms:
        df_chunk = fetch_binance_klines(symbol, interval, start_ms=current_start,
                                        end_ms=end_ms, limit=1000)
        if df_chunk.empty:
            break
        frames.append(df_chunk)
        # Avanzar al siguiente bloque
        last_ts = df_chunk.index[-1]
        current_start = int(last_ts.timestamp() * 1000) + 3_600_000  # +1h en ms
        time.sleep(0.2)  # Respetar rate limits

    df_full = pd.concat(frames)
    df_full = df_full[~df_full.index.duplicated(keep="first")].sort_index()
    print(f"✅ {len(df_full):,} velas horarias descargadas "
          f"({df_full.index[0].date()} → {df_full.index[-1].date()})")
    return df_full


def validar_calidad_ohlcv(df: pd.DataFrame, max_gap_h_ffill: int = MAX_GAP_H_FFILL) -> pd.DataFrame:
    """
    Ejecuta una auditoría completa de calidad sobre un DataFrame OHLCV horario.

    Pasos:
      1. Integridad temporal — detecta huecos en la secuencia horaria.
      2. Coherencia OHLCV   — verifica que low ≤ open,close ≤ high, close > 0, volume ≥ 0.
      3. Cuantificación NaN — reporta NaN por columna antes de cualquier imputación.
      4. Resolución         — reindexación horaria completa + ffill para huecos
                              ≤ max_gap_h_ffill. Las filas con huecos mayores y las
                              filas incoherentes se eliminan.

    Args:
        df              : DataFrame con DatetimeIndex (UTC, frecuencia horaria).
        max_gap_h_ffill : Número máximo de horas consecutivas a imputar con ffill.

    Returns:
        DataFrame limpio con la misma estructura que df.
    """
    separador = "─" * 58
    print("╔══════════════════════════════════════════════════════════╗")
    print("║       INFORME DE CALIDAD DE DATOS — OHLCV HORARIO       ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # ── 1. INTEGRIDAD TEMPORAL ────────────────────────────────────────────────
    print(f"\n{separador}")
    print("  1. INTEGRIDAD TEMPORAL")
    print(separador)

    freq_esperada = pd.tseries.frequencies.to_offset("1h")
    idx_completo = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=freq_esperada,
        tz="UTC",
    )
    horas_esperadas = len(idx_completo)
    horas_reales = len(df)
    horas_faltantes = horas_esperadas - horas_reales

    print(f"  Periodo        : {df.index.min().date()} → {df.index.max().date()}")
    print(f"  Horas esperadas: {horas_esperadas:,}")
    print(f"  Horas recibidas: {horas_reales:,}")
    print(f"  Horas faltantes: {horas_faltantes:,}  ({horas_faltantes / horas_esperadas * 100:.3f}%)")

    timestamps_faltantes = idx_completo.difference(df.index)
    if len(timestamps_faltantes) > 0:
        # Agrupar huecos consecutivos
        gaps = []
        gap_start = timestamps_faltantes[0]
        gap_len = 1
        for j in range(1, len(timestamps_faltantes)):
            diff = (timestamps_faltantes[j] - timestamps_faltantes[j - 1]).total_seconds() / 3600
            if diff == 1:
                gap_len += 1
            else:
                gaps.append({"inicio": gap_start, "duracion_h": gap_len})
                gap_start = timestamps_faltantes[j]
                gap_len = 1
        gaps.append({"inicio": gap_start, "duracion_h": gap_len})
        df_gaps = pd.DataFrame(gaps)
        print(f"\n  Huecos detectados: {len(df_gaps)}")
        print("  Distribución de duración:")
        print(f"    ≤ {max_gap_h_ffill}h (imputables con ffill) : "
              f"{(df_gaps['duracion_h'] <= max_gap_h_ffill).sum()}")
        print(f"    > {max_gap_h_ffill}h (se eliminarán)         : "
              f"{(df_gaps['duracion_h'] > max_gap_h_ffill).sum()}")
        print(f"    Duración máxima: {df_gaps['duracion_h'].max()}h")
        print(f"    Hueco más largo: {df_gaps.loc[df_gaps['duracion_h'].idxmax(), 'inicio']}")
    else:
        print("  ✅ Secuencia temporal completa — sin huecos")

    # ── 2. COHERENCIA OHLCV ───────────────────────────────────────────────────
    print(f"\n{separador}")
    print("  2. COHERENCIA DE RANGOS OHLCV")
    print(separador)

    checks = {
        "low  ≤ open": (df["low"] <= df["open"]).all(),
        "low  ≤ close": (df["low"] <= df["close"]).all(),
        "high ≥ open": (df["high"] >= df["open"]).all(),
        "high ≥ close": (df["high"] >= df["close"]).all(),
        "close > 0": (df["close"] > 0).all(),
        "volume ≥ 0": (df["volume"] >= 0).all(),
        "low ≤ high": (df["low"] <= df["high"]).all(),
    }
    n_incoherentes = 0
    for regla, ok in checks.items():
        estado = "✅" if ok else "❌"
        print(f"  {estado}  {regla}")
        if not ok:
            n_incoherentes += 1

    if n_incoherentes == 0:
        print("  → Todos los rangos OHLCV son coherentes.")
    else:
        print(f"  ⚠ {n_incoherentes} reglas OHLCV fallidas — se eliminarán esas filas.")

    # ── 3. CUANTIFICACIÓN DE NaN ANTES DE IMPUTAR ─────────────────────────────
    print(f"\n{separador}")
    print("  3. VALORES AUSENTES (antes de imputación)")
    print(separador)

    nan_counts = df.isnull().sum()
    total_nan = int(nan_counts.sum())

    if total_nan == 0:
        print("  ✅ Sin valores NaN en los datos crudos descargados de Binance")
    else:
        nan_report = pd.DataFrame({
            "NaN count": nan_counts,
            "NaN %": (nan_counts / len(df) * 100).round(4),
        })
        print(nan_report.to_string())
        print(f"\n  Total NaN : {total_nan}")

    # ── 4. RESOLUCIÓN — reindexar + imputar/eliminar ──────────────────────────
    print(f"\n{separador}")
    print("  4. RESOLUCIÓN DE VALORES AUSENTES")
    print(separador)

    n_antes = len(df)

    # 4a. Reindexar con la frecuencia horaria completa (introduce NaN en huecos)
    df_reind = df.reindex(idx_completo)

    # 4b. Forward-fill para huecos CORTOS (≤ max_gap_h_ffill horas consecutivas)
    #     limit=max_gap_h_ffill impide que ffill propague más allá del umbral
    cols_ohlcv = ["open", "high", "low", "close", "volume"]
    n_ffill = int(df_reind[cols_ohlcv].isnull().sum().sum())

    df_reind[cols_ohlcv] = df_reind[cols_ohlcv].ffill(limit=max_gap_h_ffill)

    n_ffilled = n_ffill - int(df_reind[cols_ohlcv].isnull().sum().sum())

    print("  Estrategia:")
    print(f"    • Huecos ≤ {max_gap_h_ffill}h  → forward-fill (precio anterior)")
    print(f"    • Huecos > {max_gap_h_ffill}h  → eliminación (drop)")
    print("    • NaN originales en datos crudos → drop")
    print(f"\n  Filas imputadas con ffill : {n_ffilled:,}")

    # 4c. Eliminar filas que aún tienen NaN (huecos grandes no imputables)
    df_clean = df_reind.dropna(subset=cols_ohlcv)

    # 4d. Eliminar filas con incoherencias OHLCV
    mask_coherente = (
        (df_clean["low"] <= df_clean["open"]) &
        (df_clean["low"] <= df_clean["close"]) &
        (df_clean["high"] >= df_clean["open"]) &
        (df_clean["high"] >= df_clean["close"]) &
        (df_clean["close"] > 0) &
        (df_clean["volume"] >= 0)
    )
    n_incoherentes_eliminadas = int((~mask_coherente).sum())
    df_clean = df_clean[mask_coherente]

    n_despues = len(df_clean)

    print(f"  Filas eliminadas (huecos > {max_gap_h_ffill}h o incoherentes): "
          f"{n_antes - n_despues:,}")
    print(f"  Filas incoherentes OHLCV eliminadas: {n_incoherentes_eliminadas}")

    print(f"\n{separador}")
    print("  RESUMEN FINAL")
    print(separador)
    print(f"  Observaciones originales : {n_antes:,}")
    print(f"  Observaciones finales    : {n_despues:,}")
    print(f"  Retención de datos       : {n_despues / n_antes * 100:.2f}%")
    print(f"  NaN restantes            : {int(df_clean.isnull().sum().sum())}")

    return df_clean


def load_or_fetch_data() -> pd.DataFrame:
    """
    Carga los datos crudos priorizando la copia local (TFM, Sección 6.3.3).

    Si data/raw/btc_usdt_1h.csv existe, se carga desde disco; solo se consulta
    la API de Binance cuando el archivo no existe en la ruta esperada, en cuyo
    caso la descarga se persiste para futuras ejecuciones.
    """
    if RAW_CSV.exists():
        print(f"✅ Datos crudos cargados del repositorio local: {RAW_CSV.relative_to(ROOT)}")
        df = pd.read_csv(RAW_CSV, index_col="timestamp", parse_dates=True)
        idx = pd.DatetimeIndex(df.index)
        df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        return df

    print(f"ℹ No existe {RAW_CSV.relative_to(ROOT)} — consultando la API de Binance...")
    df = fetch_full_history()
    df = validar_calidad_ohlcv(df)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index_label="timestamp")
    print(f"✅ Datos crudos persistidos en {RAW_CSV.relative_to(ROOT)} "
          "(ejecuciones futuras usarán esta copia local)")
    return df


if __name__ == "__main__":
    df_ohlcv = load_or_fetch_data()
    print(f"\nObservaciones: {len(df_ohlcv):,}")
    print(f"Columnas     : {list(df_ohlcv.columns)}")
    print(f"Periodo      : {df_ohlcv.index[0].date()} → {df_ohlcv.index[-1].date()}")
