"""
Entrenamiento y serialización del modelo LSTM apilada stateful con pérdida
NLL (PyTorch) — TFM, Sección 3.3.3 / OE3.

Reproduce la lógica de las secciones 3.3, 3.4 y 4.2 del notebook
`bitcoin_volatility_pipeline.ipynb`:

  - Control de aleatoriedad: semilla 42 en NumPy, Python, scikit-learn y
    PyTorch (incluida torch.cuda.manual_seed_all), con optimizaciones CUDA no
    deterministas deshabilitadas (TFM, Sección 6.3.1)
  - Arquitectura: 2 capas LSTM + dropout, cabezas de salida (μ, log σ)
  - Pérdida: Negative Log-Likelihood gaussiana
  - Entrenamiento (Adam + ReduceLROnPlateau, 50 épocas) e inferencia
    batch y stateful (paso a paso con estado oculto explícito)
  - Coverage Probability (Ecuación 3.1 del TFM, OE4)
  - Serialización de los pesos en data/models/lstm_model.pt
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn

from features import build_lstm_datasets
from ingestion import MODELS_DIR, ROOT, load_or_fetch_data
from train_isolation_forest import SEED

# ── Hiperparámetros (TFM, Sección 3.3.3) ─────────────────────────────────────
EPOCHS = 50
LR = 1e-3
CLIP_GRAD = 1.0
BATCH_SIZE = 64
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
CONFIDENCE = 0.95  # Nivel nominal para la cobertura probabilística

LSTM_MODEL_PATH = MODELS_DIR / "lstm_model.pt"


def set_seed(seed: int = SEED) -> torch.device:
    """
    Fija todas las semillas estocásticas del pipeline en 42 y deshabilita las
    optimizaciones no deterministas de CUDA (TFM, Sección 6.3.1).
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class StackedLSTM(nn.Module):
    """
    LSTM apilada (2 capas) con salida probabilística (μ, log σ).
    Permite inferencia stateful mediante exposición explícita de (h, c).
    """

    def __init__(self, input_size: int = 1, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

        # Dos cabezas de salida: μ (media) y log σ (log desviación estándar)
        self.fc_mu = nn.Linear(hidden_size, 1)
        self.fc_logsigma = nn.Linear(hidden_size, 1)

    def forward(self, x, hx=None):
        """
        x   : (batch, seq_len, input_size)
        hx  : tuple (h_n, c_n) — estados anteriores para inferencia stateful
        """
        out, (h_n, c_n) = self.lstm(x, hx)
        last_out = self.dropout(out[:, -1, :])  # último paso temporal
        mu = self.fc_mu(last_out).squeeze(-1)
        log_sigma = self.fc_logsigma(last_out).squeeze(-1)
        return mu, log_sigma, (h_n, c_n)

    def init_hidden(self, batch_size: int, device) -> tuple:
        """Inicializa tensores de estado oculto (h_0, c_0) en ceros."""
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return h0, c0


def nll_loss(mu: torch.Tensor, log_sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Negative Log-Likelihood gaussiana:
    NLL = 0.5 * [log(2π) + 2*log(σ) + ((y - μ)/σ)²]
    Equivale a maximizar la log-verosimilitud de una distribución Normal(μ, σ²).
    """
    sigma = torch.exp(log_sigma) + 1e-6  # evitar log(0)
    nll = 0.5 * (torch.log(2 * torch.tensor(np.pi)) +
                 2 * log_sigma +
                 ((y - mu) / sigma) ** 2)
    return nll.mean()


def build_model(device: torch.device) -> StackedLSTM:
    """
    Instancia la LSTM apilada con los hiperparámetros del TFM.
    """
    model = StackedLSTM(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parámetros entrenables: {n_params:,}")
    return model


def train_model(model: StackedLSTM, train_loader, device: torch.device):
    """
    Bucle de entrenamiento (50 épocas, Adam, gradiente clipado, NLL loss).
    Devuelve el modelo con el mejor estado registrado.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_losses = []
    best_loss = np.inf
    best_state = None

    print(f"Entrenando LSTM apilada ({EPOCHS} épocas, NLL loss)...")
    print(f"Dispositivo: {device}")

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            mu, log_sigma, _ = model(X_batch)
            loss = nll_loss(mu, log_sigma, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)
        scheduler.step(avg_loss)

        # Guardar mejor estado
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"  Época {epoch + 1:3d}/{EPOCHS}  |  NLL Loss: {avg_loss:.6f}  |  "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    # Cargar mejor modelo
    model.load_state_dict(best_state)
    print(f"\n✅ Entrenamiento completado. Mejor NLL Loss: {best_loss:.6f}")
    return model, train_losses


def predict_batch(model: StackedLSTM, X_test_t: torch.Tensor, device: torch.device):
    """
    Inferencia batch (estándar) sobre el conjunto de test.
    Retorna (mu, sigma) como arrays de NumPy, con la media clipeada a ≥ 0.
    """
    model.eval()
    with torch.no_grad():
        mu_test, log_sigma_test, _ = model(X_test_t.to(device))

    mu_pred = mu_test.cpu().numpy()
    sigma_pred = np.exp(log_sigma_test.cpu().numpy()) + 1e-6
    mu_pred_clipped = np.maximum(mu_pred, 0.0)  # la volatilidad debe ser no negativa
    return mu_pred, sigma_pred, mu_pred_clipped


def predict_stateful(model: StackedLSTM, X_test_t: torch.Tensor, device: torch.device):
    """
    Inferencia stateful (paso a paso, modo one-step-ahead): en cada paso el
    modelo recibe un único dato horario junto con los tensores de estado del
    paso anterior, actualizándolos sin reprocesar la ventana completa.
    """
    model.eval()
    h_state = None  # estado inicial
    mu_stateful = []
    sigma_stateful = []

    with torch.no_grad():
        for i in range(len(X_test_t)):
            x_step = X_test_t[i:i + 1].to(device)  # (1, T, 1)
            mu_s, log_sig_s, h_state = model(x_step, hx=h_state)
            mu_stateful.append(mu_s.item())
            sigma_stateful.append(np.exp(log_sig_s.item()) + 1e-6)

    return np.array(mu_stateful), np.array(sigma_stateful)


def coverage_probability(y_true: np.ndarray,
                         mu: np.ndarray,
                         sigma: np.ndarray,
                         confidence: float = CONFIDENCE):
    """
    Calcula la Cobertura Empírica (Ecuación 3.1 del TFM):
        Ĉ = (1/T) Σ 1(Yt ∈ [Lt, Ut])
    donde [Lt, Ut] es el intervalo de confianza al nivel nominal.

    Returns:
        (cobertura empírica, límite inferior, límite superior)
    """
    from scipy.stats import norm

    z = norm.ppf((1 + confidence) / 2)  # z-score para nivel de confianza
    lower = mu - z * sigma
    upper = mu + z * sigma
    inside = ((y_true >= lower) & (y_true <= upper)).astype(float)
    return inside.mean(), lower, upper


def rolling_coverage(y_true, mu, sigma, window: int = 168, confidence: float = CONFIDENCE):
    """
    Cobertura probabilística sobre ventanas deslizantes (default: 168h = 7 días).
    """
    coverages = []
    for i in range(len(y_true) - window + 1):
        c, _, _ = coverage_probability(
            y_true[i:i + window], mu[i:i + window], sigma[i:i + window], confidence
        )
        coverages.append(c)
    return np.array(coverages)


def save_lstm(model: StackedLSTM) -> None:
    """
    Serializa los pesos del modelo en data/models/lstm_model.pt.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), LSTM_MODEL_PATH)
    print(f"✅ LSTM serializada en {LSTM_MODEL_PATH.relative_to(ROOT)}")


def load_lstm(device: torch.device) -> StackedLSTM:
    """
    Carga los pesos serializados en una instancia del modelo.
    """
    model = StackedLSTM().to(device)
    model.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location=device))
    model.eval()
    return model


def main():
    device = set_seed()
    print(f"✅ Dispositivo PyTorch: {device}")
    print(f"✅ Versión PyTorch: {torch.__version__}")

    # ── Datos y tensores ──────────────────────────────────────────────────────
    df_ohlcv = load_or_fetch_data()
    from features import add_target_variables, build_if_features

    df_target = add_target_variables(df_ohlcv)
    df_feat, df_train, df_test, n_train = build_if_features(df_target)
    datasets = build_lstm_datasets(df_feat)

    # ── Entrenamiento ─────────────────────────────────────────────────────────
    model = build_model(device)
    model, train_losses = train_model(model, datasets["train_loader"], device)

    # ── Inferencia batch y stateful ───────────────────────────────────────────
    mu_pred, sigma_pred, mu_pred_clipped = predict_batch(
        model, datasets["X_test_t"], device
    )
    mu_stateful, sigma_stateful = predict_stateful(
        model, datasets["X_test_t"], device
    )
    print(f"✅ Inferencia batch y stateful completadas sobre {len(mu_pred):,} observaciones")

    save_lstm(model)

    np.save(MODELS_DIR / "lstm_predictions.npz",
            {"mu": mu_pred_clipped, "sigma": sigma_pred,
             "mu_stateful": np.maximum(mu_stateful, 0),
             "sigma_stateful": sigma_stateful,
             "y_test": datasets["y_test_t"].numpy()})
    print(f"✅ Predicciones de test guardadas en "
          f"{(MODELS_DIR / 'lstm_predictions.npz').relative_to(ROOT)}")

    return model, datasets, mu_pred_clipped, sigma_pred


if __name__ == "__main__":
    main()
