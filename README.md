# Bitcoin Price Forecasting

Pipeline dự báo hướng giá BTC theo khung 1 giờ bằng mô hình chuỗi thời gian, triển khai qua 7 notebooks theo luồng:

`problem_framing -> eda -> train_val_test_split -> feature_engineering -> model_selection -> evaluation -> trading_signal_backtesting`

- Target hiện tại là ternary classification: `future_direction_1h` trong `{-1, 0, 1}` tương ứng `down / neutral / up`.
- Ngưỡng gán nhãn đang dùng theo median absolute return từ EDA:
- Backtesting hiện chỉ dùng `buy_only` và benchmark so sánh `buy&hold`.

## Nâng cấp mới

- Đã tăng trọng số cho OFI trong feature set qua các feature tổng hợp: OFI x regime, OFI x volatility, OFI aggression.
- Đã chuẩn hóa feature theo chuẩn train-fit: median imputation + winsorize theo train quantile + StandardScaler.
- Đã thêm regime features đa khung thời gian (H1/H4/D1) để conditioning tín hiệu.
- Đã mở rộng model selection.ipynb thành multi-model zoo (Traditional/ML/DL/Advanced DL/Hybrid).
- Đã thêm confidence-based trading gate (lọc tín hiệu yếu theo chênh lệch xác suất).
- Đã bổ sung các trường hợp `window/horizon = 1, 4, 24, 168` trong cấu hình và artifact EDA.

## Mục tiêu

- Dự báo xác suất cho 3 lớp `down / neutral / up` ở horizon 1 giờ.
- Xây dựng feature đa khung thời gian (1H/4H/1D) từ OHLCV và dòng lệnh taker.
- Huấn luyện và chọn mô hình tốt nhất từ multi-model zoo trong model_selection.ipynb:
  - Traditional: `ARIMA`, `GARCH`, `EGARCH`
  - ML: `Logistic Regression`, `Random Forest`, `XGBoost`, `LightGBM`, `SVR`
  - DL: `MLP`, `LSTM`, `GRU`
  - Advanced DL: `CNN`, `TCN`, `Transformer (TFT-like)`
  - Hybrid: `VAE + CNN + LSTM`
- Đánh giá phân loại đa lớp và backtest tín hiệu giao dịch từ xác suất dự báo.

## Dữ liệu đầu vào

File dữ liệu chính:

- `data/processed/btc_processed.csv`

Các cột đầu vào kỳ vọng (dạng Binance export):

- `Open time`, `Close time`, `Open`, `High`, `Low`, `Close`, `Volume`
- `Quote asset volume`, `Number of trades`
- `Taker buy base asset volume`, `Taker buy quote asset volume`

## Logic xử lý end-to-end

### 1) Problem Framing

Notebook: `notebooks/problem_framing.ipynb`

- Định nghĩa task, split config, lookback sequence và trading assumptions.
- Ghi cấu hình chuẩn cho toàn pipeline vào:
  - `data/processed/problem_framing/problem_framing_config.json`

### 2) EDA

Notebook: `notebooks/eda.ipynb`

- Chuẩn hóa và kiểm tra chất lượng time-series 1H:
  - kiểm tra gap 1 giờ,
  - bar duration,
  - continuity group để tránh học qua khoảng đứt dữ liệu.
- Tạo target tương lai theo nhiều horizon: `1H, 4H, 24H, 168H` (đồng thời giữ bộ 1H cho pipeline chính).
- Kiểm định stationarity cho `close`, `log_return_1h`.
- Tạo thêm thống kê ngưỡng label theo phân phối return:
  - `data/processed/eda/return_threshold_stats.csv`
  - `data/processed/eda/recommended_label_threshold.csv`
- Artifact chính:
  - `quality_summary.csv`, `stationarity_report.csv`, `label_balance.csv`,
  - `hourly_direction_profile.csv`, `eda_dashboard.png`.

### 3) Train/Validation/Test Split

Notebook: `notebooks/train_val_test_split.ipynb`

- Split theo thời gian với tỉ lệ train/val/test = `0.70 / 0.15 / 0.15`.
- Áp dụng `horizon + purge + embargo` để chống leakage tại biên split.
- Chỉ giữ hàng hợp lệ về mặt thời gian và target horizon.
- Artifact chính:
  - `btc_labeled_1h.csv`, `train_raw.csv`, `val_raw.csv`, `test_raw.csv`,
  - `split_metadata.csv`, `split_config.json`.

### 4) Feature Engineering

Notebook: `notebooks/feature_engineering.ipynb`

- Sinh feature microstructure/momentum/volatility/candlestick/seasonality.
- OFI được ưu tiên qua các biến tương tác với regime/volatility.
- Đồng bộ thêm thông tin 4H/1D vào mốc 1H bằng merge-asof theo thời gian.
- Chọn feature bằng LightGBM gain importance với ngưỡng chọn chặt hơn.
- Artifact chính:
  - `full_feature_store.csv`, `train_features.csv`, `val_features.csv`, `test_features.csv`,
  - `lightgbm_feature_importance.csv`, `selected_features_lightgbm.csv`, `feature_metadata.csv`.

### 5) Model Selection

Notebook: `notebooks/model_selection.ipynb`

- Dựng sequence theo continuity group (không băng qua gap).
- Chuẩn hóa dữ liệu bằng median imputer + winsorize(train 1%-99%) + standard scaler.
- Huấn luyện model zoo theo 5 nhóm: Traditional / ML / DL / Advanced DL / Hybrid.
- Registry mặc định hiện chạy các mô hình:
  - `arima`, `garch`, `egarch`
  - `logistic_regression`, `random_forest`, `xgboost`, `lightgbm`, `svr`, `mlp`
  - `lstm`, `gru`, `cnn`, `tcn`, `transformer_tft`, `vae_cnn_lstm`
- Chọn best model theo `selection_score` trên validation.
- Artifact chính:
  - `data/processed/sequences/*`
  - `data/processed/model_selection/leaderboard.csv`
  - `data/processed/model_selection/*_history.csv`
  - `data/processed/model_selection/*_predictions.csv`
  - `data/processed/model_selection/best_sequence_model.keras` hoặc `best_sequence_model.joblib`
  - `data/processed/model_selection/best_model_metadata.csv`
  - `data/processed/model_selection/failed_models.csv` (nếu có model lỗi)

### 6) Evaluation

Notebook: `notebooks/evaluation.ipynb`

- Đánh giá multiclass trên val/test:
  - `Mean Squared Error`,`auc_macro_ovr`, `log_loss`, `accuracy`, `balanced_accuracy`, `macro_f1`.
- So sánh baseline (`train_class_priors`, `persistence_sign`, `uniform`).
- Sinh báo cáo calibration, regime analysis và monthly behavior.
- Artifact chính:
  - `evaluation_metrics.csv`, `baseline_comparison.csv`, `probability_calibration.csv`,
  - `regime_report.csv`, `monthly_report.csv`, `final_evaluation_summary.csv`,
  - `evaluation_dashboard.png`.

### 7) Trading Signal Backtesting

Notebook: `notebooks/trading_signal_backtesting.ipynb`

- Tune threshold trên validation, giữ test cho báo cáo cuối.
- Tín hiệu vào lệnh dựa trên cặp xác suất `pred_up_proba` và `pred_down_proba` (hãy chạy và tính ra cặp xác suất cho lợi nhuận tốt nhất).
- Áp dụng cost mỗi chiều: `fee = 0.0004`.
- Execution chỉ dùng `buy_only`: chỉ mở/đóng long, không mở short.
- Có confidence gate để tránh vào lệnh khi chênh lệch xác suất quá thấp.
- Artifact chính:
  - `validation_threshold_tuning.csv`, `best_backtest_config.json`,
  - `validation_signal_frame.csv`, `test_signal_frame.csv`,
  - `backtest_summary.csv`, `test_threshold_sensitivity.csv`,
  - `backtesting_dashboard.png`.

## Snapshot kết quả mới nhất

Nguồn số liệu: artifacts sau lần chạy tuần tự mới nhất.

- Dữ liệu 1H:
  - thời gian: `2017-08-17 04:00:00` -> `2025-10-11 10:00:00`
  - `valid_hourly_bars = 71298`
  - `valid_target_rows = 71265`
- Label balance (ternary, horizon 1H):

- Horizon cases (từ `horizon_label_balance.csv`):
  - `1H, 4H, 24H, 168H`
- Ngưỡng khuyến nghị từ EDA:

- Split sau embargo:
  - `train = 49885`
  - `val = 10665`
  - `test = 10667`
- Feature engineering:

- Model selection:

- Evaluation (test):

- Backtest (test, best validation threshold):

## Cài đặt

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nếu cần chạy notebook qua CLI:

```bash
pip install nbconvert nbclient ipykernel
```

## Chạy pipeline theo thứ tự

### Chạy trong Jupyter/VS Code

1. `notebooks/problem_framing.ipynb`
2. `notebooks/eda.ipynb`
3. `notebooks/train_val_test_split.ipynb`
4. `notebooks/feature_engineering.ipynb`
5. `notebooks/model_selection.ipynb`
6. `notebooks/evaluation.ipynb`
7. `notebooks/trading_signal_backtesting.ipynb`

### Chạy tự động bằng nbconvert

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/problem_framing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/train_val_test_split.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/feature_engineering.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/model_selection.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/trading_signal_backtesting.ipynb
```

## Cấu trúc repo

```text
.
├── notebooks/
├── data/processed/
│   ├── problem_framing/
│   ├── eda/
│   ├── splits/
│   ├── features/
│   ├── sequences/
│   ├── model_selection/
│   ├── evaluation/
│   └── backtesting/
├── app/
├── docker/
└── requirements.txt
```

## Kiểm tra tương thích giữa các file

Để tránh lỗi "file sau không fit với file trước", pipeline hiện đã kiểm tra theo chuỗi phụ thuộc:

1. `problem_framing.ipynb` sinh `problem_framing_config.json`.
2. `eda.ipynb` đọc raw + config, sinh ngưỡng và quality report.
3. `train_val_test_split.ipynb` đọc output EDA để tạo split không leakage.
4. `feature_engineering.ipynb` đọc split để tạo feature store và selected feature list.
5. `model_selection.ipynb` đọc selected features và gọi model zoo trung tâm trong `app/model_zoo.py`, sinh prediction artifacts chuẩn cho evaluation/backtest.
6. `evaluation.ipynb` chỉ đọc artifact của best model từ model_selection.
7. `trading_signal_backtesting.ipynb` đọc đúng file `*_predictions_best_model.csv` để tune threshold và tính PnL.

Các điểm đã đồng bộ để tránh mismatch:
- `notebooks/model_selection.ipynb` hiện gọi hàm `run_model_selection` từ `app/model_zoo.py` (module model zoo trung tâm) để đảm bảo cùng một logic khi chạy notebook và tái sử dụng trong app/script.
- Model outputs của mọi họ model đều chuẩn hóa về cùng schema cột xác suất:
  - `pred_down_proba`, `pred_neutral_proba`, `pred_up_proba`, `pred_label`.
- Evaluation/backtesting đang dùng chung schema trên nên không cần rẽ nhánh theo từng loại model.

Lệnh kiểm thử tích hợp đã chạy thành công:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/problem_framing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/train_val_test_split.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/feature_engineering.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/model_selection.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/evaluation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/trading_signal_backtesting.ipynb
```

## Ghi chú

- Hai file `app/api.py` và `app/streamlit_app.py` hiện đang trống.
- `docker/Dockerfile` và `docker/docker-compose.yml` hiện đang trống.
- Đây là README cho pipeline nghiên cứu và artifact trong `data/processed/`.

## SHOULD FIX tiếp theo

- Walk-forward retraining (rolling/expanding retrain) để đánh giá sát thực tế hơn.
- Confidence-based trading nâng cao: dynamic threshold theo regime/volatility thay vì ngưỡng tĩnh.
- Feature selection chặt hơn nữa: stability selection theo nhiều cửa sổ thời gian và kiểm tra drift.
