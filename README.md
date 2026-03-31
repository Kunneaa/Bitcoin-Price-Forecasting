# Bitcoin Price Forecasting

End-to-end BTC 1H directional prediction pipeline using a 7-stage notebook workflow:

`problem_framing -> eda -> train_val_test_split -> feature_engineering -> model_selection -> evaluation -> trading_signal_backtesting`

This project currently uses **3-class labels** for the 1-hour horizon:

- `-1` = down
- `0` = neutral
- `1` = up

## What This Repository Contains

- `notebooks/`: full research pipeline (7 notebooks).
- `app/model_zoo.py`: centralized model registry and training/evaluation backend used by `notebooks/model_selection.ipynb`.
- `data/processed/btc_processed.csv`: main input dataset.
- `requirements.txt`: Python dependencies.

Note: stage output folders under `data/processed/` are generated when you run the notebooks.

## Input Data

Expected columns in `data/processed/btc_processed.csv`:

- `Open time`, `Close time`
- `Open`, `High`, `Low`, `Close`
- `Volume`, `Quote asset volume`, `Number of trades`
- `Taker buy base asset volume`, `Taker buy quote asset volume`
- `Ignore` (optional / passthrough)

## Pipeline Stages

### 1) `notebooks/problem_framing.ipynb`

- Defines task scope, split configuration, lookback window, model candidates, and trading assumptions.
- Writes:
  - `data/processed/problem_framing/problem_framing_config.json`

### 2) `notebooks/eda.ipynb`

- Validates hourly continuity and bar quality.
- Builds multi-horizon targets (`1h`, `4h`, `24h`, `168h`).
- Computes stationarity, label balance, and return-threshold diagnostics.
- Writes (examples):
  - `data/processed/eda/quality_summary.csv`
  - `data/processed/eda/stationarity_report.csv`
  - `data/processed/eda/label_balance.csv`
  - `data/processed/eda/horizon_label_balance.csv`
  - `data/processed/eda/recommended_label_threshold.csv`
  - `data/processed/eda/eda_dashboard.png`

### 3) `notebooks/train_val_test_split.ipynb`

- Applies strict time split with leakage controls:
  - train/val/test ratio: `0.70 / 0.15 / 0.15`
  - separation gap = `horizon + purge + embargo`
- Writes:
  - `data/processed/splits/train_raw.csv`
  - `data/processed/splits/val_raw.csv`
  - `data/processed/splits/test_raw.csv`
  - `data/processed/splits/split_metadata.csv`
  - `data/processed/splits/split_config.json`

### 4) `notebooks/feature_engineering.ipynb`

- Creates single-timeframe and multi-timeframe features (1H + 4H + 1D).
- Adds OFI/microstructure/momentum/volatility/candlestick/seasonality features.
- Selects top features using LightGBM importance.
- Writes:
  - `data/processed/features/full_feature_store.csv`
  - `data/processed/features/train_features.csv`
  - `data/processed/features/val_features.csv`
  - `data/processed/features/test_features.csv`
  - `data/processed/features/selected_features_lightgbm.csv`

### 5) `notebooks/model_selection.ipynb`

- Calls `run_model_selection()` from `app/model_zoo.py`.
- Builds sequence package with train-fitted normalization:
  - median imputation
  - clipping by train quantiles
  - standard scaling
- Trains model families:
  - Traditional: `arima`, `garch`, `egarch`
  - ML: `logistic_regression`, `random_forest`, `xgboost`, `lightgbm`, `svr`, `mlp`
  - DL / Advanced: `lstm`, `gru`, `cnn`, `tcn`, `transformer_tft`, `vae_cnn_lstm`
- Writes:
  - `data/processed/sequences/*`
  - `data/processed/model_selection/leaderboard.csv`
  - `data/processed/model_selection/*_predictions.csv`
  - `data/processed/model_selection/best_model_metadata.csv`
  - `data/processed/model_selection/model_selection_dashboard.png`

### 6) `notebooks/evaluation.ipynb`

- Performs multiclass evaluation on validation/test.
- Metrics include:
  - `auc_macro_ovr`, `log_loss`, `mean_square_error`
  - `accuracy`, `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`
- Compares against baseline predictors.
- Writes:
  - `data/processed/evaluation/evaluation_metrics.csv`
  - `data/processed/evaluation/baseline_comparison.csv`
  - `data/processed/evaluation/final_evaluation_summary.csv`
  - `data/processed/evaluation/evaluation_dashboard.png`

### 7) `notebooks/trading_signal_backtesting.ipynb`

- Tunes thresholds on validation only, reports final performance on test.
- Uses **buy-only** execution logic with confidence gating and trend regime filter.
- Includes command history exports for validation/test orders.
- Writes:
  - `data/processed/backtesting/validation_threshold_tuning.csv`
  - `data/processed/backtesting/best_backtest_config.json`
  - `data/processed/backtesting/validation_signal_frame.csv`
  - `data/processed/backtesting/test_signal_frame.csv`
  - `data/processed/backtesting/validation_command_history.csv`
  - `data/processed/backtesting/test_command_history.csv`
  - `data/processed/backtesting/backtest_summary.csv`
  - `data/processed/backtesting/backtesting_dashboard.png`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Full Pipeline (Notebook Execution)

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/problem_framing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/train_val_test_split.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/feature_engineering.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/model_selection.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/trading_signal_backtesting.ipynb
```

## Run Model Selection Directly From Python

```python
from pathlib import Path
from app.model_zoo import run_model_selection

stage = run_model_selection(
    root=Path("."),
    lookback=32,
    epochs=12,
    batch_size=256,
)

print("Best model:", stage["best_model_name"])
print(stage["leaderboard"].head())
```

## Expected Output Schema For Best-Model Predictions

Evaluation and backtesting assume these columns exist in
`train_predictions_best_model.csv`, `val_predictions_best_model.csv`, and `test_predictions_best_model.csv`:

- `pred_down_proba`
- `pred_neutral_proba`
- `pred_up_proba`
- `pred_label`
- `future_direction_1h`
- market/feature metadata columns used by downstream notebooks

## Project Structure

```text
.
├── app/
│   └── model_zoo.py
├── data/
│   └── processed/
│       └── btc_processed.csv
├── notebooks/
│   ├── problem_framing.ipynb
│   ├── eda.ipynb
│   ├── train_val_test_split.ipynb
│   ├── feature_engineering.ipynb
│   ├── model_selection.ipynb
│   ├── evaluation.ipynb
│   └── trading_signal_backtesting.ipynb
└── requirements.txt
```

## Notes

- The repository is notebook-first; stage outputs are produced at runtime.
- If a notebook fails due missing prior artifacts, re-run from stage 1 in order.
- For reproducibility, keep the same split config and threshold settings from `problem_framing` / `eda` artifacts.
