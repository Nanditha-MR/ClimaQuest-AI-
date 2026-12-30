"""Genuine scikit-learn bottleneck Autoencoder for multivariate tabular weather anomaly detection."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models"


@dataclass
class AutoencoderArtifactMetadata:
    """Versioned metadata accompanying a persisted TabularAutoencoder artifact."""

    model_name: str
    model_version: str
    trained_at_utc: str
    feature_names: list[str]
    bottleneck_dim: int
    hidden_layer_sizes: list[int]
    training_samples: int
    validation_samples: int
    test_samples: int
    train_time_start_utc: str
    train_time_end_utc: str
    threshold_p95: float
    threshold_p99: float
    selected_threshold: float
    threshold_selection_reason: str
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    is_evaluated_on_held_out_test: bool


class TabularAutoencoder:
    """
    Genuine symmetric bottleneck Autoencoder built on StandardScaler + MLPRegressor.

    Architecture for D features:
        Input(D) -> Encoder(enc_dim, relu) -> Bottleneck(b_dim, relu) -> Decoder(enc_dim, relu) -> Output(D)
    Trained to minimize MSE(X_scaled, X_scaled_reconstructed) using only training-partition statistics.
    """

    def __init__(
        self,
        feature_names: list[str],
        hidden_dim: int = 8,
        bottleneck_dim: int = 2,
        random_state: int = 42,
        max_iter: int = 600,
    ) -> None:
        if bottleneck_dim >= len(feature_names):
            raise ValueError(
                f"Bottleneck dimension ({bottleneck_dim}) must be strictly smaller than "
                f"input feature count ({len(feature_names)})."
            )
        self.feature_names = list(feature_names)
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.hidden_layer_sizes = (hidden_dim, bottleneck_dim, hidden_dim)
        self.random_state = random_state
        self.max_iter = max_iter

        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=1e-4,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=False,
            tol=1e-5,
        )
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "TabularAutoencoder":
        """Fit StandardScaler and Autoencoder exclusively on training data."""
        x_raw = train_df[self.feature_names].to_numpy(dtype=float)
        x_scaled = self.scaler.fit_transform(x_raw)
        self.model.fit(x_scaled, x_scaled)
        self.is_fitted = True
        return self

    def reconstruct_scaled(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_scaled, x_reconstructed_scaled) without refitting the scaler."""
        if not self.is_fitted:
            raise RuntimeError("TabularAutoencoder must be fitted before inference.")
        x_raw = df[self.feature_names].to_numpy(dtype=float)
        x_scaled = self.scaler.transform(x_raw)
        x_recon = self.model.predict(x_scaled)
        if x_recon.ndim == 1:
            x_recon = x_recon.reshape(-1, len(self.feature_names))
        return x_scaled, x_recon

    def reconstruct(self, df: pd.DataFrame) -> np.ndarray:
        """Reconstruct input features back into original physical units."""
        _, x_recon_scaled = self.reconstruct_scaled(df)
        return self.scaler.inverse_transform(x_recon_scaled)

    def reconstruction_errors(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (per_sample_mse, per_feature_squared_errors) in standardized space."""
        x_scaled, x_recon = self.reconstruct_scaled(df)
        sq_errors = (x_scaled - x_recon) ** 2
        mse_per_row = np.mean(sq_errors, axis=1)
        return mse_per_row, sq_errors


def _resolve_safe_artifact_path(base_dir: Path, filename: str) -> Path:
    """Prevent path traversal outside the designated model artifact directory."""
    safe_dir = base_dir.resolve()
    candidate = (safe_dir / filename).resolve()
    if safe_dir not in candidate.parents and candidate != safe_dir:
        raise ValueError("Unsafe artifact path outside designated model directory.")
    return candidate


def save_autoencoder_artifact(
    autoencoder: TabularAutoencoder,
    metadata: AutoencoderArtifactMetadata,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    stem: str = "autoencoder_latest",
) -> tuple[Path, Path]:
    """Persist fitted Autoencoder + StandardScaler bundle and JSON metadata sidecar."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = _resolve_safe_artifact_path(artifact_dir, f"{stem}.joblib")
    meta_path = _resolve_safe_artifact_path(artifact_dir, f"{stem}.meta.json")

    bundle = {
        "model_name": metadata.model_name,
        "model_version": metadata.model_version,
        "autoencoder": autoencoder,
    }
    joblib.dump(bundle, model_path)
    meta_dict = {
        "model_name": metadata.model_name,
        "model_version": metadata.model_version,
        "trained_at_utc": metadata.trained_at_utc,
        "feature_names": metadata.feature_names,
        "bottleneck_dim": metadata.bottleneck_dim,
        "hidden_layer_sizes": metadata.hidden_layer_sizes,
        "training_samples": metadata.training_samples,
        "validation_samples": metadata.validation_samples,
        "test_samples": metadata.test_samples,
        "train_time_start_utc": metadata.train_time_start_utc,
        "train_time_end_utc": metadata.train_time_end_utc,
        "threshold_p95": metadata.threshold_p95,
        "threshold_p99": metadata.threshold_p99,
        "selected_threshold": metadata.selected_threshold,
        "threshold_selection_reason": metadata.threshold_selection_reason,
        "validation_metrics": metadata.validation_metrics,
        "test_metrics": metadata.test_metrics,
        "is_evaluated_on_held_out_test": metadata.is_evaluated_on_held_out_test,
    }
    meta_path.write_text(json.dumps(meta_dict, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_autoencoder_artifact(
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    stem: str = "autoencoder_latest",
) -> tuple[TabularAutoencoder, dict[str, Any]] | None:
    """Safely load a persisted Autoencoder bundle and metadata sidecar if both exist."""
    model_path = _resolve_safe_artifact_path(artifact_dir, f"{stem}.joblib")
    meta_path = _resolve_safe_artifact_path(artifact_dir, f"{stem}.meta.json")
    if not model_path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bundle = joblib.load(model_path)
    ae = bundle.get("autoencoder")
    if not isinstance(ae, TabularAutoencoder) or not ae.is_fitted:
        return None
    return ae, meta
