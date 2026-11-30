# Evaluación comparativa de modelos de predicción de volatilidad en Bitcoin mediante un pipeline de desacoplamiento de regímenes anómalos

**TFM — Máster Universitario en Análisis y Visualización de Datos Masivos**
**Autor:** Jefferson Andres Castillo Llivicota

Pipeline completo de predicción de volatilidad en Bitcoin (BTCUSDT, velas horarias de Binance) que compara una línea base econométrica (ARIMA) contra una red LSTM apilada stateful (PyTorch, pérdida NLL), con pre-filtrado de regímenes anómalos mediante Isolation Forest y evaluación de calibración probabilística (Coverage Probability).

| OE | Descripción |
|----|-------------|
| OE1 | Cuantificar la brecha ARIMA vs. deep learning (línea base) |
| OE2 | Módulo de pre-filtrado Isolation Forest (contamination=0.05) |
| OE3 | Pipeline stateful LSTM apilada (PyTorch, NLL loss) |
| OE4 | Cobertura probabilística (Coverage Probability) |
| OE5 | Panel interactivo con Plotly / Streamlit |

## Estructura del repositorio

```
/
|-- requirements.txt
|-- README.md
|-- bitcoin_volatility_pipeline.ipynb  # Notebook completo del pipeline
|-- data/
|   |-- raw/                           # Datos crudos descargados de Binance (CSV)
|   |-- processed/                     # Datos transformados con variables derivadas
|   |-- models/                        # Archivos .pkl (ARIMA, Isolation Forest)
|   |                                  # y .pt (LSTM) serializados
|-- src/
|   |-- ingestion.py                   # Script de descarga desde la API de Binance
|   |-- features.py                    # Ingeniería de variables derivadas
|   |-- train_arima.py                 # Entrenamiento y serialización del modelo ARIMA
|   |-- train_isolation_forest.py
|   |-- train_lstm.py                  # Entrenamiento y serialización del modelo LSTM
|   |-- pipeline.py                    # Orquestación completa del pipeline
|-- app/
|   |-- streamlit_app.py               # Aplicación Streamlit de visualización
```

El archivo `bitcoin_volatility_pipeline.ipynb`, ubicado en la raíz del repositorio, es el notebook original donde se desarrolló todo el pipeline antes de su reestructuración en los módulos de `src/`. Permite seguir el flujo de trabajo celda a celda, desde la ingesta de datos hasta la evaluación de los modelos, con documentación incorporada en cada bloque. El código de `src/` reproduce la misma lógica, reorganizada en funciones y scripts independientes para facilitar su integración con la aplicación Streamlit.

## Requisitos

- Python 3.10 o superior
- Dependencias: `requirements.txt` (versiones exactas fijadas para replicación del entorno)

Librerías principales: PyTorch (LSTM), pandas y NumPy (procesamiento tabular), statsmodels (ARIMA), scikit-learn (Isolation Forest y preprocesado), Streamlit + Matplotlib + Plotly (visualización) y requests (API REST de Binance).

## Instrucciones de ejecución

### Paso 1 — Clonar el repositorio

```bash
git clone https://github.com/jeancast29/Repositorio-del-TFM/
cd Repositorio-del-TFM
```

### Paso 2 — Instalar las dependencias

Se recomienda crear y activar previamente un entorno virtual con `venv` o `conda`:

```bash
pip install -r requirements.txt
```

### Paso 3 — Ejecutar el pipeline de ingesta y entrenamiento

```bash
python src/pipeline.py
```

Este paso descarga los datos de Binance, genera las variables derivadas y entrena los tres modelos, serializándolos en la carpeta `data/models/` en formato `.pkl` (ARIMA e Isolation Forest) y `.pt` (LSTM). El dataset con las variables derivadas se guarda en `data/processed/`.

Alternativamente, cada etapa puede ejecutarse de forma independiente:

```bash
python src/ingestion.py               # Descarga y validación de calidad de datos
python src/features.py                # Variables derivadas y tensores
python src/train_arima.py             # Grid search + ARIMA
python src/train_isolation_forest.py  # Isolation Forest
python src/train_lstm.py              # LSTM apilada (PyTorch)
```

También se puede ejecutar de forma interactiva el notebook `bitcoin_volatility_pipeline.ipynb` ubicado en la raíz del repositorio, que reproduce el mismo flujo celda a celda con documentación incorporada. Esta opción resulta especialmente práctica en **Google Colab**, donde la ejecución progresiva permite verificar la traza de cada etapa del proceso.

### Paso 4 — Lanzar la aplicación Streamlit

```bash
streamlit run app/streamlit_app.py
```

La aplicación presenta los tres paneles analíticos: **Comparativa** (OE1), **Calibración probabilística** (OE4) y **Anomalías** (OE2), junto con un dashboard unificado.

#### Ejecución en Google Colab

En entornos como Google Colab es necesario exponer el servidor mediante un túnel. Dos opciones:

**Opción A — localtunnel:**

```python
!streamlit run app/streamlit_app.py &>/content/logs.txt &
!npx localtunnel --port 8501
```

**Opción B — pyngrok:**

```python
!pip install pyngrok
from pyngrok import ngrok
ngrok.set_auth_token("TU_NGROK_TOKEN")  # https://dashboard.ngrok.com/
public_url = ngrok.connect(8501)
print(public_url)
!streamlit run app/streamlit_app.py
```

## Reproducibilidad

- **Semillas estocásticas:** se fijó el valor `42` en todas las semillas del pipeline (NumPy, Python nativo, scikit-learn y PyTorch, incluyendo `torch.cuda.manual_seed_all` en entornos GPU). Las optimizaciones no deterministas de CUDA están deshabilitadas (`torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`), siguiendo las recomendaciones de la [documentación oficial de PyTorch](https://pytorch.org/docs/stable/notes/randomness.html).
- **Datos de origen:** dado que los datos provienen de una API en tiempo real, es posible que Binance actualice o modifique ligeramente los datos históricos. El repositorio incluye el archivo CSV con los datos crudos descargados en la fecha de ejecución del pipeline, almacenado en `data/raw/`. El script de ingesta está configurado para **priorizar los datos locales ya descargados**, realizando una nueva consulta a la API únicamente si el archivo no existe en la ruta esperada.

## Datos

- **Fuente:** API REST de Binance (mirror público `data-api.binance.vision`), par BTCUSDT.
- **Granularidad:** velas horarias (1h), histórico de 3 años (~26.000 observaciones).
- **Variables originales:** Open, High, Low, Close (USD) y Volume (BTC), en punto flotante de 64 bits.
- **Variable objetivo:** volatilidad realizada horaria — desviación estándar de retornos logarítmicos en ventana móvil de 24 horas.
- **Variables derivadas (features IF):** media móvil de retornos, desviación estándar móvil de retornos, ratio de volatilidad actual vs. histórica, cambio porcentual en volumen y Z-score de retornos.
- **Licencia y condiciones de uso:** los datos agregados de mercado público carecen de carácter personal, quedando exentos de aplicación del RGPD y la LOPDGDD, y se utilizan bajo los términos académicos de Binance.

## Metodología (decisiones clave)

| Decisión | Justificación (TFM) |
|----------|--------------------|
| Volatilidad = std(log-ret, 24h) | Parkinson requiere trayectoria continua intra-horaria (Sec. 3.3.1) |
| Sin reescalado global | Preservar heterocedasticidad para que NLL reciba señal correcta (Sec. 3.3.1) |
| Split 80/20 cronológico | Evitar data leakage (Sec. 3.3.2) |
| Ventana LSTM = 24h | Evaluadas 12/24/48/72h; 48+72 no mejoran y doblan latencia (Sec. 3.3.2) |
| IF contamination = 0.05 | ~1.2h anómalas/día; aísla episodios críticos sin erosionar muestra (Sec. 3.3.3) |
| NLL > MSE | MSE asume homocedasticidad → convergencia prematura (Quang et al., 2025) |
| PyTorch sobre TF/Keras | Acceso explícito a (h, c) para inferencia stateful (Sec. 3.3.3) |
| Coverage Probability | Métrica omitida en toda la literatura revisada (Sec. 3.3.4) |

## Autoría

Código fuente desarrollado desde cero por el autor del TFM. No se han incorporado fragmentos de código de terceros que requieran atribución de licencia distinta a la del proyecto.
