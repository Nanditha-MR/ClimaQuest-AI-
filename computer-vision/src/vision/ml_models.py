"""
ClimaQuest AI — Vision Module: ML / Deep Learning Models
Provides:
  1. ProbabilisticConvSegmenter (and PyTorchUNet2D when torch is installed):
     Pixel-level convective storm probability mapping & segmentation.
  2. LearnedCNNPatchEncoder (and PyTorchCNNEncoder when torch is installed):
     Trainable convolutional embedding projection for storm morphology patches.
  3. GradientBoostedNowcaster (XGBoost / sklearn / native NumPy L2 Gradient Boosted Stumps):
     Supervised ML baseline predicting next-frame storm area and peak intensity.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2

from .detector import DetectedStormCell
from .cnn_embedder import DeepStormEmbedder
from .tracker import StormTrack


# ---------------------------------------------------------------------------
# 1. Probabilistic / U-Net Storm Segmentation
# ---------------------------------------------------------------------------

class ProbabilisticConvSegmenter:
    """
    Multi-scale convolutional feature extractor + calibrated logistic probability head
    producing dense storm probability maps P(convective_storm) in [0, 1].
    """

    def __init__(
        self,
        prob_threshold: float = 0.55,
        core_prob_threshold: float = 0.80,
        min_cell_area_px: int = 25,
    ):
        self.prob_threshold = prob_threshold
        self.core_prob_threshold = core_prob_threshold
        self.min_cell_area_px = min_cell_area_px

    def predict_probability_map(
        self,
        grid: np.ndarray,
        ir_grid: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes a calibrated [0, 1] storm probability map combining:
          - Normalized reflectivity / precipitation intensity
          - Multi-scale local spatial prominence (Difference of Gaussians)
          - Local spatial gradient / convective texture energy
          - Optional IR cold cloud-top indicator (295K -> 200K)
        """
        g = grid.astype(np.float32)
        norm_int = np.clip(g / 65.0, 0.0, 1.2)

        blur_fine = cv2.GaussianBlur(g, (5, 5), 0)
        blur_coarse = cv2.GaussianBlur(g, (21, 21), 0)
        prominence = np.clip((blur_fine - blur_coarse) / 25.0, -0.5, 1.0)

        gx = cv2.Sobel(blur_fine, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur_fine, cv2.CV_32F, 0, 1, ksize=3)
        grad_energy = np.clip(np.sqrt(gx**2 + gy**2) / 40.0, 0.0, 1.0)

        # Calibrated log-odds linear combination
        logits = -3.4 + 6.8 * norm_int + 1.4 * prominence + 0.6 * grad_energy

        if ir_grid is not None:
            cold_score = np.clip((260.0 - ir_grid.astype(np.float32)) / 50.0, -1.0, 1.5)
            logits += 1.6 * cold_score

        prob_map = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return prob_map.astype(np.float32)

    def segment_to_cells(
        self,
        grid: np.ndarray,
        ir_grid: Optional[np.ndarray] = None,
    ) -> Tuple[List[DetectedStormCell], np.ndarray]:
        """Segments probability map into DetectedStormCell objects."""
        prob_map = self.predict_probability_map(grid, ir_grid=ir_grid)

        env_mask = (prob_map >= self.prob_threshold).astype(np.uint8) * 255
        core_mask = (prob_map >= self.core_prob_threshold).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        env_mask = cv2.morphologyEx(env_mask, cv2.MORPH_OPEN, kernel)
        env_mask = cv2.morphologyEx(env_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(env_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cells: List[DetectedStormCell] = []
        cid = 1
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_cell_area_px:
                continue
            cell_mask = np.zeros_like(env_mask)
            cv2.drawContours(cell_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            cell_core = cv2.bitwise_and(core_mask, core_mask, mask=cell_mask)
            cells.append(
                DetectedStormCell(
                    cell_id_candidate=cid,
                    mask=cell_mask,
                    contour=cnt,
                    envelope_threshold=self.prob_threshold,
                    core_threshold=self.core_prob_threshold,
                    core_mask=cell_core,
                )
            )
            cid += 1

        return cells, prob_map


def build_pytorch_unet_if_available(in_channels: int = 2):
    """
    Returns an instantiated PyTorch 2D U-Net segmentation model if `torch` is installed,
    otherwise returns None.
    """
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        class PyTorchUNet2D(nn.Module):
            def __init__(self, c_in: int):
                super().__init__()
                self.enc1 = nn.Sequential(nn.Conv2d(c_in, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
                self.pool = nn.MaxPool2d(2)
                self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
                self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
                self.dec1 = nn.Sequential(nn.Conv2d(48, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))

            def forward(self, x):
                e1 = self.enc1(x)
                e2 = self.enc2(self.pool(e1))
                d1 = self.dec1(torch.cat([self.up(e2), e1], dim=1))
                return torch.sigmoid(d1)

        return PyTorchUNet2D(in_channels)
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 2. Trainable Visual Embedding Encoder (Learned SVD Projection / PyTorch CNN)
# ---------------------------------------------------------------------------

class LearnedCNNPatchEncoder:
    """
    Learns a compact latent projection from multi-scale convolutional patch features
    using Singular Value Decomposition (whitened PCA projection) over observed storm crops.
    """

    def __init__(self, latent_dim: int = 8, base_dim: int = 16):
        self.latent_dim = latent_dim
        self.base_embedder = DeepStormEmbedder(embedding_dim=base_dim)
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    def fit(self, grids: List[np.ndarray], masks: List[np.ndarray]) -> "LearnedCNNPatchEncoder":
        """Fits the latent projection from a corpus of segmented storm patches."""
        feats = [
            self.base_embedder.extract_embedding(g, m)
            for g, m in zip(grids, masks)
            if np.sum(m) > 0
        ]
        if len(feats) < 2:
            raise ValueError("Need at least 2 valid storm patches to fit LearnedCNNPatchEncoder.")

        X = np.vstack(feats).astype(np.float32)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        _, _, vt = np.linalg.svd(X_centered, full_matrices=True)
        k = min(self.latent_dim, vt.shape[0])
        self.components_ = vt[:k]
        self.is_fitted = True
        return self

    def encode(self, grid: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Encodes a storm patch into a normalized latent vector."""
        raw = self.base_embedder.extract_embedding(grid, mask)
        if not self.is_fitted or self.mean_ is None or self.components_ is None:
            return raw[: self.latent_dim]

        proj = (raw - self.mean_) @ self.components_.T
        norm = float(np.linalg.norm(proj))
        if norm > 0:
            proj = proj / norm
        return proj.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Gradient Boosted Feature Evolution Nowcaster
# ---------------------------------------------------------------------------

class NumPyGBMRegressor:
    """
    Pure-NumPy Gradient Boosted Decision Stump Ensemble (L2 residual boosting).
    Used automatically when `xgboost` / `scikit-learn` are not installed.
    """

    def __init__(self, n_estimators: int = 40, learning_rate: float = 0.15):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.base_pred: float = 0.0
        self.stumps: List[Tuple[int, float, float, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumPyGBMRegressor":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.base_pred = float(np.mean(y))
        pred = np.full_like(y, self.base_pred)
        self.stumps = []

        n_samples, n_features = X.shape
        for _ in range(self.n_estimators):
            residuals = y - pred
            best_loss = float("inf")
            best_stump = (0, 0.0, 0.0, 0.0)

            for f_idx in range(n_features):
                col = X[:, f_idx]
                thresholds = np.unique(np.percentile(col, np.linspace(15, 85, 7)))
                for thr in thresholds:
                    left_mask = col <= thr
                    right_mask = ~left_mask
                    if not np.any(left_mask) or not np.any(right_mask):
                        continue
                    left_val = float(np.mean(residuals[left_mask]))
                    right_val = float(np.mean(residuals[right_mask]))
                    loss = float(
                        np.sum((residuals[left_mask] - left_val) ** 2)
                        + np.sum((residuals[right_mask] - right_val) ** 2)
                    )
                    if loss < best_loss:
                        best_loss = loss
                        best_stump = (f_idx, float(thr), left_val, right_val)

            f_idx, thr, lval, rval = best_stump
            step = np.where(X[:, f_idx] <= thr, lval, rval)
            pred += self.learning_rate * step
            self.stumps.append(best_stump)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        pred = np.full(X.shape[0], self.base_pred, dtype=np.float32)
        for f_idx, thr, lval, rval in self.stumps:
            pred += self.learning_rate * np.where(X[:, f_idx] <= thr, lval, rval)
        return pred


class GradientBoostedNowcaster:
    """
    Supervised ML model predicting next-step storm evolution:
      Inputs:  [area_km2, max_intensity, mean_intensity, core_ratio,
                solidity, eccentricity, speed_kmh, growth_rate_pct_hr, intensity_trend_dbz_hr]
      Targets: (next_area_km2, next_max_intensity)
    Uses XGBoost if installed, else scikit-learn GradientBoostingRegressor, else NumPyGBMRegressor.
    """

    def __init__(self, n_estimators: int = 50, learning_rate: float = 0.12):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.area_model, self.backend_name = self._create_regressor()
        self.intensity_model, _ = self._create_regressor()
        self.is_fitted: bool = False

    def _create_regressor(self):
        try:
            import xgboost as xgb  # type: ignore

            return (
                xgb.XGBRegressor(
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    max_depth=3,
                    random_state=42,
                ),
                "xgboost",
            )
        except ImportError:
            try:
                from sklearn.ensemble import GradientBoostingRegressor  # type: ignore

                return (
                    GradientBoostingRegressor(
                        n_estimators=self.n_estimators,
                        learning_rate=self.learning_rate,
                        max_depth=3,
                        random_state=42,
                    ),
                    "sklearn_gbr",
                )
            except ImportError:
                return (
                    NumPyGBMRegressor(
                        n_estimators=self.n_estimators,
                        learning_rate=self.learning_rate,
                    ),
                    "numpy_gbm",
                )

    @staticmethod
    def track_step_to_features(track: StormTrack, step_idx: int) -> np.ndarray:
        """Converts track state at `step_idx` into a 9-element feature vector."""
        feat = track.history_features[step_idx]
        if step_idx > 0:
            prev = track.history_features[step_idx - 1]
            c_prev = track.history_centroids[step_idx - 1]
            c_curr = track.history_centroids[step_idx]
            speed_proxy = float(np.hypot(c_curr[0] - c_prev[0], c_curr[1] - c_prev[1]) * 10.0)
            growth_proxy = float((feat.area_km2 - prev.area_km2) / max(1.0, prev.area_km2) * 400.0)
            int_trend = float((feat.max_intensity - prev.max_intensity) * 4.0)
        else:
            speed_proxy = 0.0
            growth_proxy = 0.0
            int_trend = 0.0

        return np.array(
            [
                feat.area_km2,
                feat.max_intensity,
                feat.mean_intensity,
                feat.core_ratio,
                feat.solidity,
                feat.eccentricity,
                speed_proxy,
                growth_proxy,
                int_trend,
            ],
            dtype=np.float32,
        )

    def fit_from_tracks(self, tracks: List[StormTrack]) -> Dict[str, Any]:
        """Builds supervised transition pairs (t -> t+1) from storm tracks and fits models."""
        X_rows, y_area_delta, y_int_delta = [], [], []

        for tr in tracks:
            for i in range(len(tr.history_features) - 1):
                x_vec = self.track_step_to_features(tr, i)
                curr_f = tr.history_features[i]
                next_f = tr.history_features[i + 1]
                X_rows.append(x_vec)
                y_area_delta.append(next_f.area_km2 - curr_f.area_km2)
                y_int_delta.append(next_f.max_intensity - curr_f.max_intensity)

        if len(X_rows) < 2:
            raise ValueError("Need at least 2 track transition pairs to train GradientBoostedNowcaster.")

        X = np.vstack(X_rows)
        ya = np.array(y_area_delta, dtype=np.float32)
        yi = np.array(y_int_delta, dtype=np.float32)

        self.area_model.fit(X, ya)
        self.intensity_model.fit(X, yi)
        self.is_fitted = True

        pred_a = self.area_model.predict(X)
        pred_i = self.intensity_model.predict(X)
        return {
            "backend": self.backend_name,
            "samples": len(X_rows),
            "train_area_mae_km2": round(float(np.mean(np.abs(ya - pred_a))), 2),
            "train_intensity_mae_dbz": round(float(np.mean(np.abs(yi - pred_i))), 3),
        }

    def predict_next(self, track: StormTrack) -> Dict[str, float]:
        """Predicts next-frame area_km2 and max_intensity for an active track."""
        if not self.is_fitted:
            raise RuntimeError("GradientBoostedNowcaster must be fitted before calling predict_next().")

        idx = len(track.history_features) - 1
        x_vec = self.track_step_to_features(track, idx).reshape(1, -1)
        curr_f = track.history_features[idx]

        d_area = float(self.area_model.predict(x_vec)[0])
        d_int = float(self.intensity_model.predict(x_vec)[0])

        return {
            "predicted_area_km2": round(max(25.0, curr_f.area_km2 + d_area), 1),
            "predicted_max_intensity": round(float(np.clip(curr_f.max_intensity + d_int, 15.0, 75.0)), 1),
            "model_backend": self.backend_name,
        }
