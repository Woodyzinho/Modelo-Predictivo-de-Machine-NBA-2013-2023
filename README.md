# Predicción de Estadísticas de Equipos de la NBA (2013–2023)

Proyecto de aprendizaje automático para predecir promedios estadísticos por partido de equipos de la NBA de una temporada ($t+1$) a partir de su rendimiento en la temporada anterior ($t$), evitando fuga de datos (*data leakage*) mediante una partición temporal estricta.

---

## Objetivo y metodología

* **Variables analizadas (`FEATURE_COLS`):** `3P`, `2P`, `TRB`, `AST`, `STL`, `BLK`, `TOV` y `PTS`.
* **Enfoque temporal ($t \to t+1$):** Cada observación de entrenamiento vincula las estadísticas de un equipo en la temporada $t$ con sus estadísticas reales en la temporada $t+1$.
* **Partición sin fuga de datos:**
  * **Entrenamiento:** Transiciones consecutivas de toda la liga hasta la temporada 2022 (es decir, $2013 \to 2014$ hasta $2021 \to 2022$, 268 pares en total).
  * **Evaluación fuera de muestra:** Predicción de la temporada **2023** a partir de los datos de **2022**, tanto en el caso de estudio (**Golden State Warriors**) como en los 30 equipos de la liga, además de una validación histórica *walk-forward* (ventana expansiva de 2015 a 2023).
* **Modelos comparados:**
  * **Regresión Ridge multi-salida** (`MultiOutputRegressor(Ridge(alpha=10.0))`) con estandarización (`StandardScaler`).
  * **Red neuronal multicapa** (`MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, early_stopping=True)`).

---

## Estructura del repositorio

```text
nba-season-stats-predictor/
├── .gitignore
├── README.md
├── requirements.txt
├── data/               # Archivos CSV por temporada (Stats_team13.csv ... Stats_team23.csv)
├── notebooks/
│   └── nba_2023_prediction.ipynb
└── src/
    ├── __init__.py
    ├── data_loader.py
    └── models.py
```

---

## Resultados principales

### 1. Caso de estudio: Golden State Warriors (Temporada 2023)

| Estadística | Real 2023 | Predicción Ridge | Error Abs. (Ridge) | Predicción MLP | Error Abs. (MLP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3P** | 16.6 | 13.86 | 2.74 | 13.95 | 2.65 |
| **2P** | 26.5 | 27.16 | 0.66 | 27.72 | 1.22 |
| **TRB** | 44.6 | 44.43 | 0.17 | 45.03 | 0.43 |
| **AST** | 29.8 | 26.42 | 3.38 | 25.47 | 4.33 |
| **STL** | 7.2 | 8.29 | 1.09 | 8.08 | 0.88 |
| **BLK** | 3.9 | 4.79 | 0.89 | 4.63 | 0.73 |
| **TOV** | 16.3 | 14.52 | 1.78 | 15.26 | 1.04 |
| **PTS** | 118.9 | 113.02 | 5.88 | 114.95 | 3.95 |

* **Golden State Warriors (2023):** `MLPRegressor` obtuvo un error ligeramente menor (**MAE: 1.904**, **RMSE: 2.383**) frente a `Ridge` (**MAE: 2.074**, **RMSE: 2.719**).

### 2. Generalización en toda la liga

* **Todos los equipos en 2023 (30 equipos):** `Ridge` superó de forma consistente a `MLP` (**MAE: 1.466** vs. **1.866**; **RMSE: 2.193** vs. **2.889**), logrando menor error en las 8 estadísticas.
* **Validación *walk-forward* histórica (2015–2023):** `Ridge` mantuvo una curva de error estable (**MAE global: 1.303**, **RMSE: 1.953**) frente a la mayor variabilidad de `MLP` (**MAE global: 3.082**, **RMSE: 6.029**).

---

## Instalación y ejecución

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone [https://github.com/woodyizinho/nba-season-stats-predictor.git](https://github.com/woodyizinho/nba-season-stats-predictor.git)
   cd nba-season-stats-predictor
   pip install -r requirements.txt
   ```

2. **Preparar los datos:**
   Coloca los archivos `Stats_team13.csv` a `Stats_team23.csv` dentro de la carpeta `data/`.

3. **Ejecutar el análisis:**
   Abre y ejecuta `notebooks/nba_2023_prediction.ipynb` en Jupyter Notebook o JupyterLab.
