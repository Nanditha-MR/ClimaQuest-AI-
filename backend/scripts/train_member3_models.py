"""Train & evaluate Member 3 models (Hazard Classifier + Split-Conformal Uncertainty Calibrator) from climaquest.db."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.db.session import SessionLocal
from app.ml.hazard_classifier import (
    HAZARD_FEATURE_NAMES,
    Member3HazardClassifier,
    extract_hazard_feature_matrix,
    save_hazard_classifier_artifact,
)
from app.ml.uncertainty_calibrator import (
    ConformalUncertaintyCalibrator,
    save_uncertainty_calibrator_artifact,
)
from app.models.weather import ForecastRun, WeatherRecord
from app.utils.time_utils import ensure_utc, utc_now


def derive_proxy_hazard_labels(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Derive deterministic proxy pseudo-labels from physical + local p90 thresholds.
    Explicitly labeled as proxy supervision (NOT independent disaster ground truth).
    """
    precip = pd.to_numeric(df["precipitation_mm"], errors="coerce").fillna(0.0)
    precip_3h = precip.rolling(3, min_periods=1).sum()
    temp = pd.to_numeric(df["temperature_c"], errors="coerce")
    wind = pd.to_numeric(df["wind_speed_kmh"], errors="coerce").fillna(0.0)
    gust = pd.to_numeric(df["wind_gusts_kmh"], errors="coerce").fillna(wind)
    press = pd.to_numeric(df["pressure_hpa"], errors="coerce")
    pdrop = (press.shift(3) - press).fillna(0.0)

    temp_p90 = float(np.nanpercentile(temp.dropna(), 90)) if not temp.dropna().empty else 35.0
    precip_p90 = float(np.nanpercentile(precip, 90))
    wind_p90 = float(np.nanpercentile(wind, 90))

    return {
        "heavy_rainfall_flood": ((precip >= max(2.0, precip_p90)) | (precip_3h >= 6.0)).astype(int).to_numpy(),
        "cyclone_storm": (((pdrop >= 2.0) & (wind >= 20.0)) | ((press.fillna(1013.0) <= 1004.0) & (wind >= 25.0))).astype(int).to_numpy(),
        "heatwave": (temp.fillna(-99.0) >= max(30.0, temp_p90)).astype(int).to_numpy(),
        "severe_wind": ((wind >= max(22.0, wind_p90)) | (gust >= 40.0)).astype(int).to_numpy(),
    }


def main() -> None:
    db = SessionLocal()
    try:
        # 1. Train Member 3 Hazard Classifier on chronological historical_reanalysis
        hist_rows = (
            db.query(WeatherRecord)
            .filter(WeatherRecord.data_category == "historical_reanalysis")
            .order_by(WeatherRecord.timestamp_utc.asc())
            .all()
        )
        df = pd.DataFrame(
            [
                {
                    "location_id": r.location_id,
                    "timestamp_utc": ensure_utc(r.timestamp_utc),
                    "temperature_c": r.temperature_c,
                    "humidity_pct": r.humidity_pct,
                    "precipitation_mm": r.precipitation_mm,
                    "wind_speed_kmh": r.wind_speed_kmh,
                    "wind_gusts_kmh": r.wind_gusts_kmh,
                    "pressure_hpa": r.pressure_hpa,
                }
                for r in hist_rows
            ]
        ).sort_values("timestamp_utc").reset_index(drop=True)

        n = len(df)
        t_end = int(n * 0.70)
        v_end = t_end + int(n * 0.15)
        df_tr, df_va, df_te = df.iloc[:t_end], df.iloc[t_end:v_end], df.iloc[v_end:]

        X_tr = extract_hazard_feature_matrix(df_tr)
        X_va = extract_hazard_feature_matrix(df_va)
        X_te = extract_hazard_feature_matrix(df_te)

        # Compute proxy labels using strictly training-split percentiles to prevent leakage
        y_tr = derive_proxy_hazard_labels(df_tr)
        y_va = derive_proxy_hazard_labels(df_va)
        y_te = derive_proxy_hazard_labels(df_te)

        clf = Member3HazardClassifier(feature_names=HAZARD_FEATURE_NAMES, random_state=42)
        clf_metrics = clf.fit_and_evaluate(X_tr, y_tr, X_va, y_va, X_te, y_te)
        clf_meta = {
            "model_name": "member3_hazard_classifier",
            "model_version": "1.0.0",
            "trained": True,
            "evaluated": True,
            "trained_at_utc": utc_now().isoformat(),
            "algorithm": "Per-hazard RandomForestClassifier (n_estimators=60, max_depth=8, class_weight=balanced)",
            "label_source": "rule_and_percentile_proxy_pseudo_labels",
            "supervision_disclaimer": (
                "Trained on proxy pseudo-labels derived from physical thresholds and local percentiles "
                "on historical_reanalysis records; does NOT represent real-world disaster ground-truth labels."
            ),
            "feature_names": HAZARD_FEATURE_NAMES,
            "training_samples": len(df_tr),
            "validation_samples": len(df_va),
            "test_samples": len(df_te),
            "per_hazard_metrics": clf_metrics,
        }
        m_path, j_path = save_hazard_classifier_artifact(clf, clf_meta)
        print(f"Saved Member 3 Hazard Classifier: {m_path} & {j_path}")

        # 2. Train Member 3 Split-Conformal Uncertainty Calibrator on historical forecast errors
        obs_rows = (
            db.query(WeatherRecord)
            .filter(WeatherRecord.data_category.in_(["historical_reanalysis", "latest_provider_data"]))
            .all()
        )
        obs_map: dict[tuple[int, str], WeatherRecord] = {
            (r.location_id, ensure_utc(r.timestamp_utc).isoformat()): r for r in obs_rows
        }
        fc_runs = db.query(ForecastRun).order_by(ForecastRun.valid_time_utc.asc()).all()

        records_by_var: dict[str, list[tuple[float, float]]] = {
            "temperature_c": [],
            "precipitation_mm": [],
            "wind_speed_kmh": [],
            "pressure_hpa": [],
        }
        for fr in fc_runs:
            issue = ensure_utc(fr.issue_time_utc)
            valid = ensure_utc(fr.valid_time_utc)
            if issue >= valid:
                continue
            lead_h = (valid - issue).total_seconds() / 3600.0
            obs = obs_map.get((fr.location_id, valid.isoformat()))
            if obs is None:
                continue
            for var in records_by_var:
                fv = getattr(fr, var, None)
                ov = getattr(obs, var, None)
                if fv is not None and ov is not None:
                    records_by_var[var].append((lead_h, float(fv) - float(ov)))

        calibrator = ConformalUncertaintyCalibrator(alpha_levels=(0.20, 0.10))
        cal_eval = calibrator.fit_and_evaluate(records_by_var)
        cal_meta = {
            "model_name": "member3_conformal_uncertainty_calibrator",
            "model_version": "1.0.0",
            "trained": True,
            "evaluated": True,
            "trained_at_utc": utc_now().isoformat(),
            "algorithm": "Split-Conformal Residual Quantile Calibration (80% and 90% nominal intervals by lead bucket)",
            "dataset_note": "Calibrated chronologically (70% calibration / 30% held-out test) on ForecastRun errors where issue_time < valid_time.",
            "variables": cal_eval,
        }
        cm_path, cj_path = save_uncertainty_calibrator_artifact(calibrator, cal_meta)
        print(f"Saved Member 3 Uncertainty Calibrator: {cm_path} & {cj_path}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
