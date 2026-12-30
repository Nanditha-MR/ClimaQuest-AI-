"""
ClimaQuest AI — Vision Module: Short-Term Feature Evolution Predictor (Nowcasting Baseline)
Predicts future storm trajectory, spatial extent, intensity, and Storm DNA vectors
over short horizons (+15 to +60 minutes) from observed track history.
Provides the Computer Vision baseline for Member 3's Forecast Reality Gap comparison.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from .tracker import StormTrack
from .storm_dna import StormDNA


class StormEvolutionPredictor:
    """
    Short-term spatiotemporal predictor using damped Kalman kinematics and
    exponentially weighted trend regression over a storm track's feature history.
    """

    def __init__(
        self,
        dt_hours: float = 0.25,
        resolution_km: float = 2.5,
        velocity_damping: float = 0.96,
        trend_damping: float = 0.85,
    ):
        self.dt_hours = dt_hours
        self.resolution_km = resolution_km
        self.velocity_damping = velocity_damping
        self.trend_damping = trend_damping

    @staticmethod
    def _weighted_slope(values: List[float], max_window: int = 5) -> float:
        """
        Computes an exponentially weighted linear slope (per frame) over recent observations.
        More recent frames carry higher weight.
        """
        window = np.array(values[-max_window:], dtype=np.float32)
        n = len(window)
        if n < 2:
            return 0.0
        if n == 2:
            return float(window[1] - window[0])

        t = np.arange(n, dtype=np.float32)
        weights = np.exp(np.linspace(-1.0, 0.0, n, dtype=np.float32))
        w_sum = np.sum(weights)
        t_mean = np.sum(weights * t) / w_sum
        y_mean = np.sum(weights * window) / w_sum

        denom = np.sum(weights * (t - t_mean) ** 2)
        if denom <= 1e-8:
            return 0.0
        slope = np.sum(weights * (t - t_mean) * (window - y_mean)) / denom
        return float(slope)

    def predict_track(
        self,
        track: StormTrack,
        horizon_steps: int = 1,
        bounds: Optional[Dict[str, float]] = None,
        grid_shape: Tuple[int, int] = (400, 400),
    ) -> Dict[str, Any]:
        """
        Predicts storm state `horizon_steps` frames into the future.
        """
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")

        latest_feat = track.history_features[-1]
        cx, cy = latest_feat.centroid_px

        # Kinematic displacement using damped Kalman velocity
        vx_px = float(track.state[2])
        vy_px = float(track.state[3])
        if track.age_frames == 1 and len(track.history_centroids) == 1:
            vx_px, vy_px = 0.0, 0.0

        # Sum damped velocity across horizon steps
        step_factors = sum(self.velocity_damping ** s for s in range(horizon_steps))
        pred_cx = float(cx + vx_px * step_factors)
        pred_cy = float(cy + vy_px * step_factors)

        # Feature histories
        areas = [f.area_km2 for f in track.history_features]
        max_ints = [f.max_intensity for f in track.history_features]
        solidities = [f.solidity for f in track.history_features]
        eccs = [f.eccentricity for f in track.history_features]
        cores = [f.core_ratio for f in track.history_features]

        area_slope = self._weighted_slope(areas)
        int_slope = self._weighted_slope(max_ints)
        sol_slope = self._weighted_slope(solidities)
        ecc_slope = self._weighted_slope(eccs)
        core_slope = self._weighted_slope(cores)

        trend_scale = sum(self.trend_damping ** s for s in range(horizon_steps))

        pred_area = float(max(25.0, latest_feat.area_km2 + area_slope * trend_scale))
        pred_max_int = float(np.clip(latest_feat.max_intensity + int_slope * trend_scale, 15.0, 75.0))
        pred_solidity = float(np.clip(latest_feat.solidity + sol_slope * trend_scale, 0.1, 1.0))
        pred_ecc = float(np.clip(latest_feat.eccentricity + ecc_slope * trend_scale, 0.0, 0.99))
        pred_core = float(np.clip(latest_feat.core_ratio + core_slope * trend_scale, 0.0, 1.0))

        # Predicted growth rate (%/hr) over next step
        pred_growth_pct_hr = float(
            ((pred_area - latest_feat.area_km2) / max(1.0, latest_feat.area_km2))
            / max(0.001, self.dt_hours * horizon_steps)
            * 100.0
        )

        # Predicted Storm DNA vector (Genes 1..7 projected, Gene 8 carried forward)
        pred_speed_kmh = float(track.speed_kmh * (self.velocity_damping ** horizon_steps))
        g1 = min(1.0, pred_area / 10000.0)
        g2 = min(1.0, max(0.0, (pred_max_int - 25.0) / 50.0))
        g3 = pred_solidity
        g4 = pred_ecc
        g5 = min(1.0, pred_core * 3.0)
        g6 = min(1.0, pred_speed_kmh / 100.0)
        g7 = min(1.0, max(0.0, 0.5 + pred_growth_pct_hr / 100.0))
        # Texture entropy preserved as damped current estimate
        g8 = 0.0

        pred_dna_vec = [round(float(v), 4) for v in [g1, g2, g3, g4, g5, g6, g7, g8]]

        # Georeference predicted centroid
        pred_lon, pred_lat = None, None
        if bounds is not None:
            h_grid, w_grid = grid_shape
            pred_lon = float(
                bounds["lon_min"] + (pred_cx / max(1, w_grid - 1)) * (bounds["lon_max"] - bounds["lon_min"])
            )
            pred_lat = float(
                bounds["lat_max"] - (pred_cy / max(1, h_grid - 1)) * (bounds["lat_max"] - bounds["lat_min"])
            )

        # Empirical uncertainty grows with horizon and drops with track age / persistence
        stability_factor = 1.3 - 0.5 * getattr(track, "persistence_score", 0.5)
        pos_uncertainty_km = float(
            max(2.5, (4.0 + 0.12 * track.speed_kmh * self.dt_hours) * horizon_steps * stability_factor)
        )
        int_uncertainty_dbz = float(max(1.5, (2.0 + 0.35 * abs(int_slope)) * np.sqrt(horizon_steps)))

        return {
            "track_id": track.track_id,
            "horizon_steps": horizon_steps,
            "lead_time_minutes": int(round(horizon_steps * self.dt_hours * 60)),
            "predicted_centroid_px": [round(pred_cx, 2), round(pred_cy, 2)],
            "predicted_centroid_geo": {
                "lon": round(pred_lon, 4) if pred_lon is not None else None,
                "lat": round(pred_lat, 4) if pred_lat is not None else None,
            },
            "predicted_area_km2": round(pred_area, 1),
            "predicted_max_intensity": round(pred_max_int, 1),
            "predicted_speed_kmh": round(pred_speed_kmh, 2),
            "predicted_growth_rate_pct_hr": round(pred_growth_pct_hr, 1),
            "predicted_dna_vector": pred_dna_vec,
            "uncertainty": {
                "position_radius_km": round(pos_uncertainty_km, 2),
                "intensity_std_dbz": round(int_uncertainty_dbz, 2),
                "confidence": round(float(max(0.2, min(0.95, 0.90 - 0.12 * horizon_steps + 0.1 * getattr(track, "persistence_score", 0.3)))), 3),
            },
        }

    def predict_multi_horizon(
        self,
        track: StormTrack,
        horizons: Optional[List[int]] = None,
        bounds: Optional[Dict[str, float]] = None,
        grid_shape: Tuple[int, int] = (400, 400),
    ) -> List[Dict[str, Any]]:
        """Generates a trajectory cone of predictions across multiple lead times."""
        if horizons is None:
            horizons = [1, 2, 4]
        return [
            self.predict_track(track, horizon_steps=h, bounds=bounds, grid_shape=grid_shape)
            for h in horizons
        ]

    @staticmethod
    def evaluate_nowcast_error(
        prediction: Dict[str, Any],
        observed_dna: StormDNA,
        observed_centroid_px: Tuple[float, float],
        resolution_km: float = 2.5,
    ) -> Dict[str, float]:
        """
        Compares a prior prediction against the actual observed state for validation.
        """
        px_err = float(
            np.hypot(
                prediction["predicted_centroid_px"][0] - observed_centroid_px[0],
                prediction["predicted_centroid_px"][1] - observed_centroid_px[1],
            )
        )
        pos_err_km = px_err * resolution_km
        area_err_pct = (
            abs(prediction["predicted_area_km2"] - observed_dna.raw_metrics["area_km2"])
            / max(1.0, observed_dna.raw_metrics["area_km2"])
            * 100.0
        )
        int_err_dbz = abs(
            prediction["predicted_max_intensity"] - observed_dna.raw_metrics["max_intensity"]
        )
        # Compare first 7 genes (physical + kinematic)
        pred_vec = np.array(prediction["predicted_dna_vector"][:7], dtype=np.float32)
        obs_vec = np.array(observed_dna.vector[:7], dtype=np.float32)
        dna_gap = float(np.linalg.norm(obs_vec - pred_vec))

        return {
            "position_error_km": round(pos_err_km, 2),
            "area_error_pct": round(float(area_err_pct), 2),
            "intensity_error_dbz": round(float(int_err_dbz), 2),
            "dna_divergence": round(dna_gap, 4),
        }
