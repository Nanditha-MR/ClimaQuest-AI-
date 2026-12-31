"""Member 3: Split-Conformal Uncertainty Calibrator for chronological forecast prediction intervals."""

from pathlib import Path
from typing import Any
import json

import joblib
import numpy as np

DEFAULT_ML_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models"
UNCERTAINTY_CALIBRATOR_STEM = "uncertainty_calibrator_latest"

LEAD_BUCKETS = ("0-24h", "24-48h", "48-72h", "72+h")


def lead_hours_to_bucket(lead_hours: float) -> str:
    if lead_hours <= 24.0:
        return "0-24h"
    if lead_hours <= 48.0:
        return "24-48h"
    if lead_hours <= 72.0:
        return "48-72h"
    return "72+h"


class ConformalUncertaintyCalibrator:
    """
    Split-conformal prediction interval calibrator stratified by forecast variable and lead-time bucket.

    Calibrates symmetric residual half-widths q_{alpha} on a dedicated calibration partition
    (strictly chronologically before the held-out test partition) and evaluates empirical
    coverage and mean interval width on held-out test residuals.
    """

    def __init__(self, alpha_levels: tuple[float, ...] = (0.20, 0.10)) -> None:
        self.alpha_levels = alpha_levels
        self.quantiles: dict[str, dict[str, dict[str, float]]] = {}
        self.global_quantiles: dict[str, dict[str, float]] = {}

    def fit_and_evaluate(
        self,
        records_by_var: dict[str, list[tuple[float, float]]],
    ) -> dict[str, Any]:
        """
        records_by_var[variable] = chronological list of (lead_hours, abs_error).
        Splits chronologically: earliest 70% calibration quantile estimation, final 30% held-out evaluation.
        """
        eval_report: dict[str, Any] = {}
        for var, pairs in records_by_var.items():
            if len(pairs) < 20:
                eval_report[var] = {"status": "insufficient_data", "sample_count": len(pairs)}
                continue

            split_idx = max(10, int(len(pairs) * 0.70))
            cal_pairs = pairs[:split_idx]
            test_pairs = pairs[split_idx:]
            if len(test_pairs) < 5:
                eval_report[var] = {"status": "insufficient_test_samples", "sample_count": len(pairs)}
                continue

            cal_abs = np.array([abs(err) for _, err in cal_pairs], dtype=np.float64)
            self.global_quantiles[var] = {}
            self.quantiles[var] = {}

            for alpha in self.alpha_levels:
                level_key = f"{int(round((1.0 - alpha) * 100))}%"
                n_c = len(cal_abs)
                q_level = min(1.0, ((1.0 - alpha) * (n_c + 1)) / n_c)
                self.global_quantiles[var][level_key] = round(float(np.quantile(cal_abs, q_level)), 4)

            for bucket in LEAD_BUCKETS:
                b_errs = np.array([abs(err) for lh, err in cal_pairs if lead_hours_to_bucket(lh) == bucket], dtype=np.float64)
                self.quantiles[var][bucket] = {}
                for alpha in self.alpha_levels:
                    level_key = f"{int(round((1.0 - alpha) * 100))}%"
                    if len(b_errs) >= 8:
                        n_b = len(b_errs)
                        q_level = min(1.0, ((1.0 - alpha) * (n_b + 1)) / n_b)
                        q_val = float(np.quantile(b_errs, q_level))
                    else:
                        q_val = self.global_quantiles[var][level_key]
                    self.quantiles[var][bucket][level_key] = round(q_val, 4)

            # Evaluate empirical coverage & interval width on strictly held-out test partition
            coverage_by_level: dict[str, Any] = {}
            for alpha in self.alpha_levels:
                level_key = f"{int(round((1.0 - alpha) * 100))}%"
                covered = 0
                widths: list[float] = []
                for lh, err in test_pairs:
                    hw = self.get_half_width(var, lh, level_key)
                    widths.append(2.0 * hw)
                    if abs(err) <= hw:
                        covered += 1
                coverage_by_level[level_key] = {
                    "nominal_coverage": round(1.0 - alpha, 2),
                    "empirical_coverage": round(covered / len(test_pairs), 4),
                    "mean_interval_width": round(float(np.mean(widths)), 4),
                    "half_width_global": self.global_quantiles[var][level_key],
                }

            eval_report[var] = {
                "status": "calibrated",
                "calibration_samples": len(cal_pairs),
                "held_out_test_samples": len(test_pairs),
                "coverage_metrics": coverage_by_level,
                "half_widths_by_bucket": self.quantiles[var],
            }

        return eval_report

    def get_half_width(self, variable: str, lead_hours: float, level_key: str = "90%") -> float:
        bucket = lead_hours_to_bucket(lead_hours)
        if variable in self.quantiles and bucket in self.quantiles[variable]:
            return float(self.quantiles[variable][bucket].get(level_key, 0.0))
        if variable in self.global_quantiles:
            return float(self.global_quantiles[variable].get(level_key, 0.0))
        return 0.0

    def build_interval(self, variable: str, point_forecast: float, lead_hours: float, level_key: str = "90%") -> dict[str, float] | None:
        if variable not in self.global_quantiles:
            return None
        hw = self.get_half_width(variable, lead_hours, level_key)
        return {
            "lower": round(point_forecast - hw, 3),
            "upper": round(point_forecast + hw, 3),
            "half_width": round(hw, 3),
            "interval_width": round(2.0 * hw, 3),
        }


def save_uncertainty_calibrator_artifact(
    model: ConformalUncertaintyCalibrator,
    metadata: dict[str, Any],
    artifact_dir: Path = DEFAULT_ML_ARTIFACT_DIR,
    stem: str = UNCERTAINTY_CALIBRATOR_STEM,
) -> tuple[Path, Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / f"{stem}.joblib"
    meta_path = artifact_dir / f"{stem}.meta.json"
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_uncertainty_calibrator_artifact(
    artifact_dir: Path = DEFAULT_ML_ARTIFACT_DIR,
    stem: str = UNCERTAINTY_CALIBRATOR_STEM,
) -> tuple[ConformalUncertaintyCalibrator, dict[str, Any]] | None:
    model_path = artifact_dir / f"{stem}.joblib"
    meta_path = artifact_dir / f"{stem}.meta.json"
    if not model_path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("trained", False):
        return None
    model: ConformalUncertaintyCalibrator = joblib.load(model_path)
    return model, meta
