from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    mean_squared_error,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.class_weight import compute_class_weight

EXPECTED_HOURLY_GAP = pd.Timedelta(hours=1)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_paths(root: Path | None = None) -> dict[str, Path]:
    resolved_root = (root or Path.cwd()).resolve()
    if resolved_root.name == "notebooks":
        resolved_root = resolved_root.parent
    processed = ensure_dir(resolved_root / "data" / "processed")
    paths = {"root": resolved_root, "raw_btc": processed / "btc_processed.csv"}
    stage_dirs = (
        "problem_framing",
        "eda",
        "splits",
        "features",
        "sequences",
        "model_selection",
        "evaluation",
        "backtesting",
    )
    paths.update({name: ensure_dir(processed / name) for name in stage_dirs})
    return paths


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _configure_plotting(root: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".mpl-cache"))


def _label_to_class(y):
    arr = np.asarray(y).reshape(-1).astype(int)
    return np.where(arr == -1, 0, np.where(arr == 0, 1, 2)).astype(int)


def _class_to_label(y_class):
    return np.asarray([-1, 0, 1], dtype=int)[np.asarray(y_class).astype(int)]


def _safe_proba(y_proba: np.ndarray) -> np.ndarray:
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_proba_arr = np.clip(y_proba_arr, 1e-6, 1 - 1e-6)
    row_sum = y_proba_arr.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return y_proba_arr / row_sum


def classification_metrics(y_true, y_proba):
    y_true_class = _label_to_class(y_true)
    y_proba_arr = _safe_proba(y_proba)
    y_pred_class = y_proba_arr.argmax(axis=1)
    cm = confusion_matrix(y_true_class, y_pred_class, labels=[0, 1, 2])
    n_classes_true = pd.Series(y_true_class).nunique(dropna=True)

    auc_macro_ovr = np.nan
    if pd.Series(y_true_class).nunique(dropna=True) > 1:
        try:
            auc_macro_ovr = roc_auc_score(y_true_class, y_proba_arr, multi_class="ovr", average="macro")
        except ValueError:
            auc_macro_ovr = np.nan

    one_hot = np.eye(3, dtype=float)[y_true_class]
    brier_mc = float(np.mean(np.sum((one_hot - y_proba_arr) ** 2, axis=1)))

    return {
        "auc_macro_ovr": float(auc_macro_ovr) if pd.notna(auc_macro_ovr) else np.nan,
        "log_loss": float(log_loss(y_true_class, y_proba_arr, labels=[0, 1, 2])),
        "brier_mc": brier_mc,
        "accuracy": float(accuracy_score(y_true_class, y_pred_class)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_class, y_pred_class)) if n_classes_true > 1 else float(accuracy_score(y_true_class, y_pred_class)),
        "macro_precision": float(precision_score(y_true_class, y_pred_class, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_class, y_pred_class, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_class, y_pred_class, average="macro", zero_division=0)),
        "down_rate_true": float((y_true_class == 0).mean()),
        "neutral_rate_true": float((y_true_class == 1).mean()),
        "up_rate_true": float((y_true_class == 2).mean()),
        "down_rate_pred": float((y_pred_class == 0).mean()),
        "neutral_rate_pred": float((y_pred_class == 1).mean()),
        "up_rate_pred": float((y_pred_class == 2).mean()),
        "cm_down_down": int(cm[0, 0]),
        "cm_down_neutral": int(cm[0, 1]),
        "cm_down_up": int(cm[0, 2]),
        "cm_neutral_down": int(cm[1, 0]),
        "cm_neutral_neutral": int(cm[1, 1]),
        "cm_neutral_up": int(cm[1, 2]),
        "cm_up_down": int(cm[2, 0]),
        "cm_up_neutral": int(cm[2, 1]),
        "cm_up_up": int(cm[2, 2]),
    }


def _segment_ids_for_sequences(df: pd.DataFrame, group_col: str = "hourly_continuity_group") -> pd.Series:
    decision_gap = df["decision_time"].diff() != EXPECTED_HOURLY_GAP
    group_break = df[group_col].ne(df[group_col].shift())
    return (decision_gap.fillna(True) | group_break.fillna(True)).cumsum()


def _build_sequences(df: pd.DataFrame, X_scaled: np.ndarray, lookback: int, target_col: str, group_col: str = "hourly_continuity_group"):
    X_seq, y_seq, meta_rows = [], [], []
    segment_ids = _segment_ids_for_sequences(df, group_col=group_col)
    n_features = X_scaled.shape[1]

    for _, segment in df.groupby(segment_ids, sort=False):
        positions = segment.index.to_numpy()
        if len(positions) < lookback:
            continue
        for end_offset in range(lookback - 1, len(positions)):
            window_idx = positions[end_offset - lookback + 1 : end_offset + 1]
            X_seq.append(X_scaled[window_idx])
            y_seq.append(df.iloc[window_idx[-1]][target_col])
            meta_rows.append(df.iloc[window_idx[-1]])

    if not X_seq:
        empty_meta = pd.DataFrame(columns=df.columns)
        return np.empty((0, lookback, n_features), dtype=np.float32), np.empty((0,), dtype=np.float32), empty_meta

    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32), meta_df


def _fit_train_normalizer(train_df: pd.DataFrame, feature_cols: list[str]):
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = pd.DataFrame(imputer.fit_transform(train_df[feature_cols]), columns=feature_cols, index=train_df.index)
    lower = X_train_imputed.quantile(0.01)
    upper = X_train_imputed.quantile(0.99)
    X_train_clipped = X_train_imputed.clip(lower=lower, upper=upper, axis=1)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clipped).astype(np.float32)
    return imputer, scaler, lower, upper, X_train_scaled


def _transform_with_normalizer(df: pd.DataFrame, feature_cols: list[str], imputer, scaler, lower: pd.Series, upper: pd.Series):
    X_imputed = pd.DataFrame(imputer.transform(df[feature_cols]), columns=feature_cols, index=df.index)
    X_clipped = X_imputed.clip(lower=lower, upper=upper, axis=1)
    return scaler.transform(X_clipped).astype(np.float32)


def build_sequence_package(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    lookback: int = 32,
    target_col: str = "future_direction_1h",
):
    imputer, scaler, lower, upper, X_train_scaled = _fit_train_normalizer(train_df, feature_cols)
    X_val_scaled = _transform_with_normalizer(val_df, feature_cols, imputer, scaler, lower, upper)
    X_test_scaled = _transform_with_normalizer(test_df, feature_cols, imputer, scaler, lower, upper)

    X_train_seq, y_train_seq, train_meta = _build_sequences(train_df, X_train_scaled, lookback, target_col)
    X_val_seq, y_val_seq, val_meta = _build_sequences(val_df, X_val_scaled, lookback, target_col)
    X_test_seq, y_test_seq, test_meta = _build_sequences(test_df, X_test_scaled, lookback, target_col)
    if len(X_train_seq) == 0 or len(X_val_seq) == 0 or len(X_test_seq) == 0:
        raise ValueError("One or more splits have no valid continuous sequences after continuity enforcement.")

    return {
        "lookback": lookback,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "imputer": imputer,
        "scaler": scaler,
        "clip_lower": lower.to_dict(),
        "clip_upper": upper.to_dict(),
        "X_train_seq": X_train_seq,
        "y_train_seq": y_train_seq,
        "train_meta": train_meta,
        "X_val_seq": X_val_seq,
        "y_val_seq": y_val_seq,
        "val_meta": val_meta,
        "X_test_seq": X_test_seq,
        "y_test_seq": y_test_seq,
        "test_meta": test_meta,
    }


def save_sequence_package(package: dict, out_dir: Path):
    ensure_dir(out_dir)
    np.savez_compressed(
        out_dir / "sequence_arrays.npz",
        X_train_seq=package["X_train_seq"],
        y_train_seq=package["y_train_seq"],
        X_val_seq=package["X_val_seq"],
        y_val_seq=package["y_val_seq"],
        X_test_seq=package["X_test_seq"],
        y_test_seq=package["y_test_seq"],
    )
    package["train_meta"].to_csv(out_dir / "train_sequence_meta.csv", index=False)
    package["val_meta"].to_csv(out_dir / "val_sequence_meta.csv", index=False)
    package["test_meta"].to_csv(out_dir / "test_sequence_meta.csv", index=False)
    dump(package["imputer"], out_dir / "sequence_imputer.joblib")
    dump(package["scaler"], out_dir / "sequence_scaler.joblib")
    pd.DataFrame({"feature": package["feature_cols"]}).to_csv(out_dir / "sequence_feature_set.csv", index=False)
    pd.DataFrame(
        [
            {
                "lookback": package["lookback"],
                "target_col": package["target_col"],
                "n_features": len(package["feature_cols"]),
                "n_train_seq": len(package["X_train_seq"]),
                "n_val_seq": len(package["X_val_seq"]),
                "n_test_seq": len(package["X_test_seq"]),
            }
        ]
    ).to_csv(out_dir / "sequence_metadata.csv", index=False)


def _class_weight_dict(y_train_class: np.ndarray):
    y_arr = np.asarray(y_train_class).astype(int)
    classes = np.unique(y_arr)
    if classes.size == 0:
        return {}
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def _build_deep_model(model_name: str, input_shape: tuple[int, int]):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras import Model, Sequential
    from tensorflow.keras.layers import (
        Add,
        BatchNormalization,
        Concatenate,
        Conv1D,
        Dense,
        Dropout,
        GlobalAveragePooling1D,
        GRU,
        Input,
        LSTM,
        LayerNormalization,
        MaxPooling1D,
        MultiHeadAttention,
        SimpleRNN,
    )
    from tensorflow.keras.metrics import SparseCategoricalAccuracy
    from tensorflow.keras.optimizers import Adam

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    if model_name == "rnn":
        model = Sequential([
            Input(shape=input_shape),
            SimpleRNN(64, dropout=0.15),
            Dense(32, activation="relu"),
            Dropout(0.20),
            Dense(3, activation="softmax"),
        ])
    elif model_name == "gru":
        model = Sequential([
            Input(shape=input_shape),
            GRU(64, dropout=0.15),
            Dense(32, activation="relu"),
            Dropout(0.20),
            Dense(3, activation="softmax"),
        ])
    elif model_name == "lstm":
        model = Sequential([
            Input(shape=input_shape),
            LSTM(64, dropout=0.15),
            Dense(32, activation="relu"),
            Dropout(0.20),
            Dense(3, activation="softmax"),
        ])
    elif model_name in {"cnn_gru", "cnn"}:
        model = Sequential([
            Input(shape=input_shape),
            Conv1D(filters=32, kernel_size=3, padding="same", activation="relu"),
            BatchNormalization(),
            Conv1D(filters=32, kernel_size=3, padding="same", activation="relu"),
            MaxPooling1D(pool_size=2),
            Dropout(0.15),
            GRU(64, dropout=0.15) if model_name == "cnn_gru" else GlobalAveragePooling1D(),
            Dense(32, activation="relu"),
            Dropout(0.25),
            Dense(3, activation="softmax"),
        ])
    elif model_name == "tcn":
        inputs = Input(shape=input_shape)
        x = Conv1D(32, 3, padding="causal", dilation_rate=1, activation="relu")(inputs)
        x = Conv1D(32, 3, padding="causal", dilation_rate=2, activation="relu")(x)
        x = Conv1D(32, 3, padding="causal", dilation_rate=4, activation="relu")(x)
        x = GlobalAveragePooling1D()(x)
        x = Dense(48, activation="relu")(x)
        x = Dropout(0.25)(x)
        outputs = Dense(3, activation="softmax")(x)
        model = Model(inputs=inputs, outputs=outputs)
    elif model_name == "transformer_tft":
        inputs = Input(shape=input_shape)
        x = LayerNormalization()(inputs)
        attn = MultiHeadAttention(num_heads=2, key_dim=max(4, input_shape[1] // 4), dropout=0.1)(x, x)
        x = Add()([x, attn])
        x = LayerNormalization()(x)
        ff = Dense(64, activation="relu")(x)
        ff = Dense(input_shape[1])(ff)
        x = Add()([x, ff])
        x = GlobalAveragePooling1D()(x)
        x = Dense(48, activation="relu")(x)
        x = Dropout(0.2)(x)
        outputs = Dense(3, activation="softmax")(x)
        model = Model(inputs=inputs, outputs=outputs)
    elif model_name == "vae_cnn_lstm":
        from tensorflow.keras.layers import GaussianNoise

        latent_dim = 16
        inputs = Input(shape=input_shape)
        x = Conv1D(32, 3, padding="same", activation="relu")(inputs)
        x = Conv1D(32, 3, padding="same", activation="relu")(x)
        pooled = GlobalAveragePooling1D()(x)
        z = Dense(latent_dim, activation="linear", name="z_latent")(pooled)
        z = GaussianNoise(0.1, name="z_noise")(z)
        seq_context = LSTM(48, dropout=0.15)(x)
        merged = Concatenate()([seq_context, z])
        merged = Dense(48, activation="relu")(merged)
        merged = Dropout(0.25)(merged)
        outputs = Dense(3, activation="softmax")(merged)
        model = Model(inputs=inputs, outputs=outputs)
    else:
        raise ValueError(f"Unsupported deep model_name: {model_name}")

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=[SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def _sequence_to_tabular(X_seq: np.ndarray) -> np.ndarray:
    last = X_seq[:, -1, :]
    mean = X_seq.mean(axis=1)
    std = X_seq.std(axis=1)
    return np.hstack([last, mean, std]).astype(np.float32)


def _tabular_model_factory(model_name: str):
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=800, solver="lbfgs", n_jobs=None)
    if model_name == "random_forest":
        return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1)
    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=4,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=300,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
    if model_name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=250, random_state=42)
    if model_name == "svr":
        return MultiOutputRegressor(SVR(C=2.0, epsilon=0.03, kernel="rbf", gamma="scale"), n_jobs=-1)
    raise ValueError(f"Unsupported tabular model_name: {model_name}")


def _scores_to_proba(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return _safe_proba(exp_scores)


def _fit_predict_tabular(model_name: str, package: dict):
    X_train_tab = _sequence_to_tabular(package["X_train_seq"])
    X_val_tab = _sequence_to_tabular(package["X_val_seq"])
    X_test_tab = _sequence_to_tabular(package["X_test_seq"])
    y_train_class = _label_to_class(package["y_train_seq"])

    model = _tabular_model_factory(model_name)

    if model_name == "svr":
        y_onehot = np.eye(3, dtype=float)[y_train_class]
        model.fit(X_train_tab, y_onehot)
        train_scores = model.predict(X_train_tab)
        val_scores = model.predict(X_val_tab)
        test_scores = model.predict(X_test_tab)
        train_proba = _scores_to_proba(train_scores)
        val_proba = _scores_to_proba(val_scores)
        test_proba = _scores_to_proba(test_scores)
    else:
        fit_kwargs = {}
        if model_name == "logistic_regression":
            fit_kwargs["sample_weight"] = np.array([_class_weight_dict(y_train_class).get(int(v), 1.0) for v in y_train_class])
        model.fit(X_train_tab, y_train_class, **fit_kwargs)
        train_proba = _safe_proba(model.predict_proba(X_train_tab))
        val_proba = _safe_proba(model.predict_proba(X_val_tab))
        test_proba = _safe_proba(model.predict_proba(X_test_tab))

    return model, {
        "train": train_proba,
        "val": val_proba,
        "test": test_proba,
    }


def _normal_probs_from_mu_sigma(mu: np.ndarray, sigma: np.ndarray, threshold: float) -> np.ndarray:
    sigma = np.clip(np.asarray(sigma, dtype=float), 1e-6, None)
    mu = np.asarray(mu, dtype=float)
    down = norm.cdf(-threshold, loc=mu, scale=sigma)
    up = 1.0 - norm.cdf(threshold, loc=mu, scale=sigma)
    neutral = np.clip(1.0 - down - up, 1e-6, 1.0)
    return _safe_proba(np.column_stack([down, neutral, up]))


def _fit_predict_traditional(model_name: str, package: dict, threshold: float):
    train_ret = package["train_meta"]["future_log_return_1h"].to_numpy(dtype=float)
    n_val = len(package["val_meta"])
    n_test = len(package["test_meta"])

    if model_name == "arima":
        from statsmodels.tsa.arima.model import ARIMA

        model = ARIMA(train_ret, order=(2, 0, 2)).fit()
        future_mu = np.asarray(model.forecast(steps=n_val + n_test), dtype=float)
        mu_train = np.asarray(model.fittedvalues, dtype=float)
        sigma_train = np.full_like(mu_train, fill_value=max(float(np.std(model.resid)), 1e-6), dtype=float)
        sigma_future = np.full(n_val + n_test, fill_value=max(float(np.std(model.resid)), 1e-6), dtype=float)

        return model, {
            "train": _normal_probs_from_mu_sigma(mu_train, sigma_train, threshold),
            "val": _normal_probs_from_mu_sigma(future_mu[:n_val], sigma_future[:n_val], threshold),
            "test": _normal_probs_from_mu_sigma(future_mu[n_val:], sigma_future[n_val:], threshold),
        }

    if model_name in {"garch", "egarch"}:
        from arch import arch_model

        vol = "EGARCH" if model_name == "egarch" else "GARCH"
        am = arch_model(train_ret * 100.0, mean="Constant", vol=vol, p=1, o=1 if model_name == "egarch" else 0, q=1, dist="normal")
        fitted = am.fit(disp="off")
        mu_const = float(fitted.params.get("mu", 0.0)) / 100.0
        base_sigma = float(np.sqrt(np.abs(fitted.forecast(horizon=1, reindex=False).variance.values[-1, 0]))) / 100.0
        mu_train = np.full_like(train_ret, fill_value=mu_const, dtype=float)
        sigma_train = np.full_like(train_ret, fill_value=max(base_sigma, 1e-6), dtype=float)
        mu_val = np.full(n_val, fill_value=mu_const, dtype=float)
        mu_test = np.full(n_test, fill_value=mu_const, dtype=float)
        sigma_val = np.full(n_val, fill_value=max(base_sigma, 1e-6), dtype=float)
        sigma_test = np.full(n_test, fill_value=max(base_sigma, 1e-6), dtype=float)

        return fitted, {
            "train": _normal_probs_from_mu_sigma(mu_train, sigma_train, threshold),
            "val": _normal_probs_from_mu_sigma(mu_val, sigma_val, threshold),
            "test": _normal_probs_from_mu_sigma(mu_test, sigma_test, threshold),
        }

    raise ValueError(f"Unsupported traditional model_name: {model_name}")


def _frames_from_probs(package: dict, probs: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    pred_frames = {}
    for split_name in ("train", "val", "test"):
        proba = probs[split_name]
        frame = package[f"{split_name}_meta"].copy()
        frame["pred_down_proba"] = proba[:, 0]
        frame["pred_neutral_proba"] = proba[:, 1]
        frame["pred_up_proba"] = proba[:, 2]
        frame["pred_label"] = _class_to_label(np.argmax(proba, axis=1))
        pred_frames[split_name] = frame
    return pred_frames


def _save_shap_summary(model_name: str, model, package: dict, out_dir: Path) -> None:
    try:
        import shap
    except Exception:
        return

    try:
        if model_name in {"xgboost", "lightgbm", "random_forest"}:
            X_train_tab = _sequence_to_tabular(package["X_train_seq"])
            sample = X_train_tab[: min(256, len(X_train_tab))]
            explainer = shap.Explainer(model, sample)
            shap_values = explainer(sample)
            values = np.asarray(shap_values.values)
            if values.ndim == 3:
                values = np.mean(np.abs(values), axis=(0, 2))
            else:
                values = np.mean(np.abs(values), axis=0)
            feature_names = [f"seq_feature_{i}" for i in range(sample.shape[1])]
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": values}).sort_values("mean_abs_shap", ascending=False).to_csv(
                out_dir / f"{model_name}_shap_summary.csv", index=False
            )
        elif model_name == "vae_cnn_lstm":
            X_bg = package["X_train_seq"][: min(128, len(package["X_train_seq"]))]
            X_explain = package["X_test_seq"][: min(32, len(package["X_test_seq"]))]
            if len(X_bg) == 0 or len(X_explain) == 0:
                return
            explainer = shap.GradientExplainer(model, X_bg)
            shap_values = explainer.shap_values(X_explain)
            values = np.asarray(shap_values)
            mean_abs = np.mean(np.abs(values), axis=tuple(range(values.ndim - 1)))
            pd.DataFrame({"class_index": np.arange(len(mean_abs)), "mean_abs_shap": mean_abs}).to_csv(
                out_dir / "vae_cnn_lstm_shap_summary.csv", index=False
            )
    except Exception:
        return


def _fit_model(model_name: str, package: dict, out_dir: Path, epochs: int, batch_size: int, threshold: float):
    ensure_dir(out_dir)

    deep_models = {"rnn", "gru", "lstm", "cnn_gru", "cnn", "tcn", "transformer_tft", "vae_cnn_lstm"}
    tabular_models = {"logistic_regression", "random_forest", "xgboost", "lightgbm", "svr", "mlp"}
    traditional_models = {"arima", "garch", "egarch"}

    history_df = pd.DataFrame()
    model_obj = None

    if model_name in deep_models:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TerminateOnNaN

        model_obj = _build_deep_model(model_name, input_shape=(package["X_train_seq"].shape[1], package["X_train_seq"].shape[2]))
        y_train_class = _label_to_class(package["y_train_seq"])
        y_val_class = _label_to_class(package["y_val_seq"])

        callbacks = [
            ModelCheckpoint(filepath=str(out_dir / f"{model_name}_best.keras"), monitor="val_accuracy", mode="max", save_best_only=True, verbose=0),
            EarlyStopping(monitor="val_accuracy", mode="max", patience=3, restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
            CSVLogger(str(out_dir / f"{model_name}_history.log"), append=False),
            TerminateOnNaN(),
        ]
        history = model_obj.fit(
            package["X_train_seq"],
            y_train_class,
            validation_data=(package["X_val_seq"], y_val_class),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
            class_weight=_class_weight_dict(y_train_class),
            callbacks=callbacks,
        )
        history_df = pd.DataFrame(history.history)
        history_df["epoch"] = np.arange(1, len(history_df) + 1)
        probs = {
            "train": _safe_proba(model_obj.predict(package["X_train_seq"], batch_size=batch_size, verbose=0)),
            "val": _safe_proba(model_obj.predict(package["X_val_seq"], batch_size=batch_size, verbose=0)),
            "test": _safe_proba(model_obj.predict(package["X_test_seq"], batch_size=batch_size, verbose=0)),
        }
    elif model_name in tabular_models:
        model_obj, probs = _fit_predict_tabular(model_name, package)
    elif model_name in traditional_models:
        model_obj, probs = _fit_predict_traditional(model_name, package, threshold=threshold)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    pred_frames = _frames_from_probs(package, probs)
    summary = {"model": model_name}
    for split_name in ("train", "val", "test"):
        metrics = classification_metrics(package[f"y_{split_name}_seq"], probs[split_name])
        for key, value in metrics.items():
            summary[f"{split_name}_{key}"] = value

    summary["selection_score"] = (
        + (summary.get("val_macro_f1", 0.0) if pd.notna(summary.get("val_macro_f1")) else 0.0) * 0.50
        + summary.get("val_balanced_accuracy", 0.0) * 0.30
        + summary.get("val_accuracy", 0.0) * 0.20
    )

    if model_name in {"xgboost", "lightgbm", "random_forest", "vae_cnn_lstm"}:
        _save_shap_summary(model_name, model_obj, package, out_dir)

    return model_obj, history_df, pred_frames, summary


def train_model_registry(
    package: dict,
    out_dir: Path,
    model_names: tuple[str, ...],
    epochs: int = 12,
    batch_size: int = 256,
    threshold: float = 0.002590167156111403,
):
    ensure_dir(out_dir)
    fitted, histories, predictions, rows, failed = {}, {}, {}, [], []

    for model_name in model_names:
        try:
            model, history_df, pred_frames, summary = _fit_model(
                model_name=model_name,
                package=package,
                out_dir=out_dir,
                epochs=epochs,
                batch_size=batch_size,
                threshold=threshold,
            )
            fitted[model_name] = model
            histories[model_name] = history_df
            predictions[model_name] = pred_frames
            rows.append(summary)
        except Exception as exc:
            failed.append({"model": model_name, "error": str(exc)})

    if not rows:
        raise RuntimeError("All models failed during training. Check dependencies and model config.")

    leaderboard = pd.DataFrame(rows).sort_values(
        ["selection_score", "val_macro_f1", "val_balanced_accuracy", "val_log_loss"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    best_model_name = leaderboard.loc[0, "model"]

    for model_name in leaderboard["model"].tolist():
        if not histories[model_name].empty:
            histories[model_name].to_csv(out_dir / f"{model_name}_history.csv", index=False)
        for split_name, frame in predictions[model_name].items():
            frame.to_csv(out_dir / f"{model_name}_{split_name}_predictions.csv", index=False)

        model_obj = fitted[model_name]
        if hasattr(model_obj, "save"):
            model_obj.save(out_dir / f"{model_name}_model.keras")
        else:
            dump(model_obj, out_dir / f"{model_name}_model.joblib")

    best_obj = fitted[best_model_name]
    if hasattr(best_obj, "save"):
        best_obj.save(out_dir / "best_sequence_model.keras")
    else:
        dump(best_obj, out_dir / "best_sequence_model.joblib")

    predictions[best_model_name]["train"].to_csv(out_dir / "train_predictions_best_model.csv", index=False)
    predictions[best_model_name]["val"].to_csv(out_dir / "val_predictions_best_model.csv", index=False)
    predictions[best_model_name]["test"].to_csv(out_dir / "test_predictions_best_model.csv", index=False)
    leaderboard.to_csv(out_dir / "leaderboard.csv", index=False)

    pd.DataFrame(
        [
            {
                "best_model": best_model_name,
                "selection_metric": "selection_score",
                "n_models_tested": len(leaderboard),
                "n_models_failed": len(failed),
                "lookback": package["lookback"],
                "n_features_used": len(package["feature_cols"]),
                "epochs": epochs,
                "batch_size": batch_size,
            }
        ]
    ).to_csv(out_dir / "best_model_metadata.csv", index=False)

    save_json(
        out_dir / "best_model_metadata.json",
        {
            "best_model": best_model_name,
            "feature_cols": package["feature_cols"],
            "lookback": package["lookback"],
            "epochs": epochs,
            "batch_size": batch_size,
            "model_names": list(model_names),
            "failed": failed,
        },
    )

    if failed:
        pd.DataFrame(failed).to_csv(out_dir / "failed_models.csv", index=False)

    return leaderboard, best_model_name, failed


def _resolve_threshold(paths: dict[str, Path], train_df: pd.DataFrame) -> float:
    cfg_path = paths["problem_framing"] / "problem_framing_config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "label_threshold_log_return_1h" in cfg:
                return float(cfg["label_threshold_log_return_1h"])
        except Exception:
            pass

    eda_path = paths["eda"] / "recommended_label_threshold.csv"
    if eda_path.exists():
        try:
            eda_df = pd.read_csv(eda_path)
            if "recommended_threshold_log_return_1h" in eda_df.columns:
                return float(eda_df["recommended_threshold_log_return_1h"].iloc[0])
        except Exception:
            pass

    return float(np.nanmedian(np.abs(train_df["future_log_return_1h"].to_numpy(dtype=float))))


def run_model_selection(
    root: Path | None = None,
    *,
    lookback: int = 32,
    model_names=(
        "arima",
        "garch",
        "egarch",
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "svr",
        "mlp",
        "lstm",
        "gru",
        "cnn",
        "tcn",
        "transformer_tft",
        "vae_cnn_lstm",
    ),
    epochs: int = 12,
    batch_size: int = 256,
):
    paths = data_paths(root)
    _configure_plotting(paths["root"])

    import matplotlib.pyplot as plt
    import seaborn as sns

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sns.set_theme(style="whitegrid", context="notebook")
    pd.set_option("display.max_columns", 200)

    train_df = pd.read_csv(paths["features"] / "train_features.csv", parse_dates=["open_time", "close_time", "decision_time"])
    val_df = pd.read_csv(paths["features"] / "val_features.csv", parse_dates=["open_time", "close_time", "decision_time"])
    test_df = pd.read_csv(paths["features"] / "test_features.csv", parse_dates=["open_time", "close_time", "decision_time"])
    selected_features = pd.read_csv(paths["features"] / "selected_features_lightgbm.csv")["feature"].tolist()

    package = build_sequence_package(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_cols=selected_features,
        lookback=lookback,
        target_col="future_direction_1h",
    )
    save_sequence_package(package, paths["sequences"])

    threshold = _resolve_threshold(paths, train_df)
    leaderboard, best_model_name, failed = train_model_registry(
        package=package,
        out_dir=paths["model_selection"],
        model_names=tuple(model_names),
        epochs=epochs,
        batch_size=batch_size,
        threshold=threshold,
    )

    val_best = pd.read_csv(paths["model_selection"] / "val_predictions_best_model.csv", parse_dates=["open_time", "close_time", "decision_time"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.barplot(data=leaderboard, x="selection_score", y="model", color="#4c72b0", ax=axes[0])
    axes[0].set_title("Validation Selection Score")
    axes[1].plot(val_best["decision_time"], val_best["pred_up_proba"], color="#ff7f0e", label="pred_up_proba")
    axes[1].plot(val_best["decision_time"], val_best["future_direction_1h"], color="#1f77b4", alpha=0.35, label="actual_label")
    axes[1].legend()
    axes[1].set_title("Validation Probability vs Actual Label")
    plt.tight_layout()
    dashboard_path = paths["model_selection"] / "model_selection_dashboard.png"
    plt.savefig(dashboard_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "paths": paths,
        "package": package,
        "leaderboard": leaderboard,
        "best_model_name": best_model_name,
        "failed_models": failed,
        "dashboard_path": dashboard_path,
    }
