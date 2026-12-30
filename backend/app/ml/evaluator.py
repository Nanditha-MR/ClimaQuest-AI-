"""Chronological offline training, validation-thresholding, and held-out evaluation pipeline."""

from typing import Any

import numpy as np
import pandas as pd

from app.ml.autoencoder import (
    AutoencoderArtifactMetadata,
    TabularAutoencoder,
)
from app.utils.time_utils import utc_now

DEFAULT_FEATURES = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_kmh",
    "pressure_hpa",
]

MIN_TOTAL_TRAINING_ROWS = 100
MIN_FEATURES_REQUIRED = 3


def _summarize_errors(errors: np.ndarray, p95_thresh: float, p99_thresh: float) -> dict[str, Any]:
    return {
        "mean_mse": round(float(np.mean(errors)), 6),
        "median_mse": round(float(np.median(errors)), 6),
        "std_mse": round(float(np.std(errors, ddof=0)), 6),
        "p95_mse": round(float(np.percentile(errors, 95)), 6),
        "p99_mse": round(float(np.percentile(errors, 99)), 6),
        "max_mse": round(float(np.max(errors)), 6),
        "flagged_count_at_p95": int(np.sum(errors > p95_thresh)),
        "flagged_count_at_p99": int(np.sum(errors > p99_thresh)),
        "flagged_rate_at_p99": round(float(np.mean(errors > p99_thresh)), 4),
    }


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Sort by timestamp_utc and split strictly chronologically (70/15/15) with zero shuffling.
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    ordered = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"]).reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return (
        ordered.iloc[:train_end].reset_index(drop=True),
        ordered.iloc[train_end:val_end].reset_index(drop=True),
        ordered.iloc[val_end:].reset_index(drop=True),
    )


def evaluate_synthetic_injection(
    autoencoder: TabularAutoencoder,
    normal_test_df: pd.DataFrame,
    threshold: float,
    n_injected: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Controlled synthetic extreme-perturbation benchmark on held-out test rows.

    Explicitly labeled as synthetic proxy testing — NEVER claimed as real disaster ground truth.
    """
    rng = np.random.default_rng(random_state)
    clean_normal = normal_test_df[autoencoder.feature_names].dropna().reset_index(drop=True)
    if len(clean_normal) < 5:
        return {"status": "insufficient_data"}

    sample_idx = rng.choice(len(clean_normal), size=min(n_injected, len(clean_normal)), replace=True)
    injected = clean_normal.iloc[sample_idx].copy().reset_index(drop=True)
    for col in autoencoder.feature_names:
        col_std = float(clean_normal[col].std(ddof=0)) or 1.0
        direction = -1.0 if col == "pressure_hpa" else 1.0
        injected[col] = injected[col] + direction * 4.5 * col_std

    combined = pd.concat([clean_normal, injected], ignore_index=True)
    y_true = np.array([0] * len(clean_normal) + [1] * len(injected))

    mses, _ = autoencoder.reconstruction_errors(combined)
    y_pred = (mses > threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

    return {
        "evaluation_type": "controlled_synthetic_injection_proxy",
        "disclaimer": (
            "Evaluated against controlled 4.5-sigma synthetic perturbations on held-out test rows; "
            "does NOT represent real-world disaster ground-truth labels."
        ),
        "normal_count": len(clean_normal),
        "injected_count": len(injected),
        "threshold_used": round(threshold, 6),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate_on_normal_test": fpr,
    }


def train_and_evaluate_autoencoder(
    df: pd.DataFrame,
    candidate_features: list[str] | None = None,
    model_version: str = "1.0.0",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Reproducible offline chronological 70/15/15 training, validation thresholding, and held-out test evaluation.
    """
    features_pool = candidate_features or list(DEFAULT_FEATURES)
    available_features = [
        col for col in features_pool if col in df.columns and df[col].dropna().shape[0] >= MIN_TOTAL_TRAINING_ROWS
    ]
    if "timestamp_utc" not in df.columns or len(available_features) < MIN_FEATURES_REQUIRED:
        return {
            "status": "insufficient_data",
            "reason": f"Need timestamp_utc and at least {MIN_FEATURES_REQUIRED} features with >= {MIN_TOTAL_TRAINING_ROWS} valid rows.",
        }

    # Drop rows with missing values in selected features (never fabricate missing measurements)
    clean_df = df[["timestamp_utc"] + available_features].dropna().copy()
    clean_df["timestamp_utc"] = pd.to_datetime(clean_df["timestamp_utc"], utc=True)

    train_df, val_df, test_df = chronological_split(clean_df, train_ratio=0.70, val_ratio=0.15)
    if len(clean_df) < MIN_TOTAL_TRAINING_ROWS or len(train_df) < 60 or len(val_df) < 12 or len(test_df) < 12:
        return {
            "status": "insufficient_data",
            "reason": f"Dataset too small after cleaning ({len(clean_df)} complete rows; need >= {MIN_TOTAL_TRAINING_ROWS}).",
            "clean_rows": len(clean_df),
        }

    bottleneck_dim = max(2, len(available_features) // 2)
    hidden_dim = max(6, len(available_features) + 3)

    ae = TabularAutoencoder(
        feature_names=available_features,
        hidden_dim=hidden_dim,
        bottleneck_dim=bottleneck_dim,
        random_state=random_state,
    )
    ae.fit(train_df)

    train_mse, _ = ae.reconstruction_errors(train_df)
    val_mse, _ = ae.reconstruction_errors(val_df)
    test_mse, _ = ae.reconstruction_errors(test_df)

    # Validation-only threshold selection (never tune on test partition)
    val_p95 = float(np.percentile(val_mse, 95))
    val_p99 = float(np.percentile(val_mse, 99))
    selected_threshold = val_p99
    threshold_reason = (
        "Selected 99th percentile of validation reconstruction MSE to limit false-positive alerts "
        "on normal weather variability (95th percentile also recorded for sensitivity analysis)."
    )

    val_metrics = _summarize_errors(val_mse, val_p95, val_p99)
    test_metrics = _summarize_errors(test_mse, val_p95, val_p99)
    synthetic_proxy = evaluate_synthetic_injection(ae, test_df, selected_threshold, random_state=random_state)

    metadata = AutoencoderArtifactMetadata(
        model_name="tabular_weather_autoencoder",
        model_version=model_version,
        trained_at_utc=utc_now().isoformat(),
        feature_names=available_features,
        bottleneck_dim=bottleneck_dim,
        hidden_layer_sizes=list(ae.hidden_layer_sizes),
        training_samples=len(train_df),
        validation_samples=len(val_df),
        test_samples=len(test_df),
        train_time_start_utc=train_df["timestamp_utc"].iloc[0].isoformat(),
        train_time_end_utc=train_df["timestamp_utc"].iloc[-1].isoformat(),
        threshold_p95=round(val_p95, 6),
        threshold_p99=round(val_p99, 6),
        selected_threshold=round(selected_threshold, 6),
        threshold_selection_reason=threshold_reason,
        validation_metrics=val_metrics,
        test_metrics={**test_metrics, "synthetic_proxy_benchmark": synthetic_proxy},
        is_evaluated_on_held_out_test=True,
    )

    return {
        "status": "trained_and_evaluated",
        "autoencoder": ae,
        "metadata": metadata,
        "train_loss_mse": round(float(np.mean(train_mse)), 6),
        "val_loss_mse": val_metrics["mean_mse"],
        "test_loss_mse": test_metrics["mean_mse"],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "synthetic_proxy_benchmark": synthetic_proxy,
        "val_errors": val_mse,
        "test_errors": test_mse,
    }
