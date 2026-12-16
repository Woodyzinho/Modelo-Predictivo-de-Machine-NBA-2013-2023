from pathlib import Path
import re
import pandas as pd

FEATURE_COLS = ["3P", "2P", "TRB", "AST", "STL", "BLK", "TOV", "PTS"]
TARGET_COLS = [f"target_{c}" for c in FEATURE_COLS]


def load_seasons(data_dir: Path, pattern: str = "Stats_team*.csv") -> pd.DataFrame:
  """Carga archivos CSV por temporada (Stats_team13.csv -> 2013) y ordena por equipo y año."""
  frames = []
  for path in sorted(data_dir.glob(pattern)):
    match = re.search(r"(\d+)", path.name)
    if not match:
      continue
    season = 2000 + int(match.group(1))
    df = pd.read_csv(path)
    df["Season"] = season
    frames.append(df)

  if not frames:
    raise FileNotFoundError(
        f"No se encontraron archivos '{pattern}' en '{data_dir}'."
    )

  return (
      pd.concat(frames, ignore_index=True)
      .sort_values(["Team", "Season"])
      .reset_index(drop=True)
  )


def build_lag_dataset(df: pd.DataFrame) -> pd.DataFrame:
  """Crea pares de temporadas consecutivas (t -> t+1) por equipo sin fuga de datos."""
  ordered = df.sort_values(["Team", "Season"]).copy()
  ordered["Next_Season"] = ordered.groupby("Team")["Season"].shift(-1)

  for col in FEATURE_COLS:
    ordered[f"target_{col}"] = ordered.groupby("Team")[col].shift(-1)

  consecutive = ordered[ordered["Next_Season"] == ordered["Season"] + 1].copy()
  return consecutive.dropna(subset=TARGET_COLS).reset_index(drop=True)
