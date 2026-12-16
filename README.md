# NBA Team Performance Prediction (2013–2023)

## Project Overview

This project explores the application of Artificial Neural Networks to NBA team performance statistics using historical data from the 2013–2023 seasons.

The main objective is to develop a Machine Learning model capable of analyzing historical team statistics and exploring predictive approaches for estimating NBA team performance.

The project was developed using Python and TensorFlow, with a focus on data processing, neural network implementation, model training, and performance evaluation.

## Data Source

The dataset was obtained from [Basketball Reference](https://www.basketball-reference.com/).

It contains statistical information for NBA teams across multiple seasons, covering 30 NBA franchises.

### Features

The dataset includes the following team performance statistics:

| Variable | Description |
|---|---|
| `3P` | Three-point field goals per game |
| `2P` | Two-point field goals per game |
| `TRB` | Total rebounds per game |
| `AST` | Assists per game |
| `STL` | Steals per game |
| `BLK` | Blocks per game |
| `TOV` | Turnovers per game |
| `PTS` | Points per game |

## Methodology

The project explores the following Machine Learning workflow:

1. **Data Collection:** Import historical NBA team statistics from CSV files.
2. **Data Processing:** Load and combine datasets from multiple seasons using Pandas.
3. **Team Identification:** Organize the information by NBA team and assign unique identifiers.
4. **Neural Network Architecture:** Implement a feedforward Artificial Neural Network using TensorFlow and Keras.
5. **Model Training:** Train neural networks using the Adam optimizer and Mean Squared Error loss function.
6. **Model Evaluation:** Evaluate model performance using Mean Absolute Error (MAE) and Mean Squared Error (MSE).
7. **Cross-Validation:** Explore K-Fold cross-validation to assess model performance across different data partitions.

## Neural Network Architecture

The implemented neural network consists of:

- Input layer.
- First hidden layer: 64 neurons with sigmoid activation.
- Second hidden layer: 64 neurons with ReLU activation.
- Output layer: 8 neurons with linear activation.

**Training configuration:**

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Loss function | Mean Squared Error |
| Evaluation metric | Mean Absolute Error |
| Epochs | 1,000 |
| Batch size | 32 |
| Train-test split | 80% / 20% |
| Cross-validation | 5-Fold |

## Technologies

- Python
- Pandas
- NumPy
- TensorFlow
- Keras
- Scikit-learn
- Matplotlib
- Google Colab

## Project Structure

```text
Modelo-Predictivo-de-Machine-NBA-2013-2023/
│
├── Modelo-Predictivo_ML-NBA-2013_2023.ipynb
├── README.md
│
└── data/
    ├── Stats_team13.csv
    ├── Stats_team14.csv
    ├── ...
    └── Stats_team23.csv
```

## Results

The original notebook reports the following average evaluation metrics across the team-specific models:

| Metric | Reported value |
|---|---:|
| Average MSE (Loss) | 8.1181 |
| Average MAE | 1.7642 |

These values correspond to the original experimental implementation and should be interpreted with caution because the input-feature construction requires further validation.

## Limitations and Future Improvements

- Improve feature selection and input-variable construction.
- Implement chronological training and testing to prevent temporal data leakage.
- Compare different neural network architectures.
- Optimize hyperparameters.
- Evaluate predictions against actual subsequent-season statistics.
- Explore additional team performance indicators.

## Author

Sebastián Gómez Bernal

Physics Engineering Graduate | Machine Learning | Data Analysis | Computational Modeling

---

**Project Type:** Academic Project

**Domain:** Sports Analytics | Machine Learning | Artificial Neural Networks

**Data Source:** Basketball Reference
