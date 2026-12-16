import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from .data_loader import FEATURE_COLS, TARGET_COLS


def make_models(
    ridge_alpha: float = 10.0, mlp_alpha: float = 1.0, seed: int = 42
):
  ridge = MultiOutputRegressor(Ridge(alpha=ridge_alpha))
  mlp = MLPRegressor(
      hidden_layer_sizes=(64, 32),
      max_iter=5000,
      alpha=mlp_alpha,
      early_stopping=True,
      random_state=seed,
  )
  return ridge, mlp


def evaluate_team_2023(
    lag_df: pd.DataFrame, team: str = "Golden State Warriors"
) -> tuple[pd.DataFrame, dict]:
  """Entrena con transiciones hasta 2022 y evalúa la predicción de 2023 para un equipo."""
  train_df = lag_df[lag_df["Next_Season"] <= 2022]
  test_df = lag_df[(lag_df["Team"] == team) & (lag_df["Next_Season"] == 2023)]

  if train_df.empty or test_df.empty:
    raise ValueError(f"Datos insuficientes para entrenar o evaluar a '{team}'.")

  scaler = StandardScaler()
  X_train = scaler.fit_transform(train_df[FEATURE_COLS])
  y_train = train_df[TARGET_COLS].values

  X_test = scaler.transform(test_df[FEATURE_COLS])
  y_true = test_df[TARGET_COLS].values[0]

  ridge, mlp = make_models()
  ridge.fit(X_train, y_train)
  mlp.fit(X_train, y_train)

  pred_ridge = ridge.predict(X_test)[0]
  pred_mlp = mlp.predict(X_test)[0]

  comparison = pd.DataFrame({
      "Stat": FEATURE_COLS,
      "Real_2023": np.round(y_true, 2),
      "Pred_Ridge": np.round(pred_ridge, 2),
      "Err_Ridge": np.round(np.abs(y_true - pred_ridge), 2),
      "Pred_MLP": np.round(pred_mlp, 2),
      "Err_MLP": np.round(np.abs(y_true - pred_mlp), 2),
  })

  metrics = {
      "ridge_mae": float(mean_absolute_error(y_true, pred_ridge)),
      "ridge_rmse": float(np.sqrt(mean_squared_error(y_true, pred_ridge))),
      "mlp_mae": float(mean_absolute_error(y_true, pred_mlp)),
      "mlp_rmse": float(np.sqrt(mean_squared_error(y_true, pred_mlp))),
  }
  return comparison, metrics


def walk_forward_evaluation(lag_df: pd.DataFrame) -> pd.DataFrame:
  """Evalúa Ridge y MLP en ventana expansiva temporada por temporada."""
  seasons = sorted(lag_df["Next_Season"].unique())[1:]
  rows = []

  for season in seasons:
    train_df = lag_df[lag_df["Next_Season"] < season]
    test_df = lag_df[lag_df["Next_Season"] == season]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLS])
    y_train = train_df[TARGET_COLS].values

    X_test = scaler.transform(test_df[FEATURE_COLS])
    y_test = test_df[TARGET_COLS].values

    ridge, mlp = make_models()
    ridge.fit(X_train, y_train)
    mlp.fit(X_train, y_train)

    pred_r = ridge.predict(X_test)
    pred_m = mlp.predict(X_test)

    rows.append({
        "Season": int(season),
        "MAE_Ridge": round(float(mean_absolute_error(y_test, pred_r)), 3),
        "MAE_MLP": round(float(mean_absolute_error(y_test, pred_m)), 3),
    })

  return pd.DataFrame(rows)
