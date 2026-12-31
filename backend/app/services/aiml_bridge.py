"""Clean interface bridge for Member 3 (AI/ML) feature access and model output ingestion."""

from typing import Any
import uuid

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.ml.autoencoder import DEFAULT_ARTIFACT_DIR, load_autoencoder_artifact
from app.ml.hazard_classifier import load_hazard_classifier_artifact
from app.ml.uncertainty_calibrator import load_uncertainty_calibrator_artifact
from app.models.intelligence import AnomalyEvent
from app.models.location import Location
from app.models.weather import WeatherRecord
from app.pipeline.features import engineer_time_series_features, records_to_dataframe
from app.schemas.intelligence import AIMLModelOutputIn
from app.utils.time_utils import ensure_utc


class AIMLBridgeService:
    """Decoupled contract allowing Member 3's AI/ML models to consume features and submit outputs."""

    def export_clean_features(self, db: Session, location_id: int, limit: int = 240) -> dict[str, Any]:
        """Export cleaned, engineered time-series records ready for Member 3's ML pipelines."""
        loc = db.query(Location).filter(Location.id == location_id).first()
        if loc is None:
            raise NotFoundError(f"Location {location_id} not found.")

        rows = (
            db.query(WeatherRecord)
            .filter(WeatherRecord.location_id == location_id)
            .order_by(WeatherRecord.timestamp_utc.asc())
            .limit(limit)
            .all()
        )
        raw_dicts = [
            {
                "timestamp_utc": ensure_utc(r.timestamp_utc),
                "temperature_c": r.temperature_c,
                "humidity_pct": r.humidity_pct,
                "precipitation_mm": r.precipitation_mm,
                "wind_speed_kmh": r.wind_speed_kmh,
                "wind_gusts_kmh": r.wind_gusts_kmh,
                "pressure_hpa": r.pressure_hpa,
            }
            for r in rows
        ]
        df = engineer_time_series_features(records_to_dataframe(raw_dicts))
        if not df.empty:
            df["timestamp_utc"] = df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        records_out = df.where(df.notna(), None).to_dict(orient="records") if not df.empty else []

        return {
            "location_id": location_id,
            "location_name": loc.name,
            "record_count": len(records_out),
            "feature_columns": list(df.columns) if not df.empty else [],
            "records": records_out,
        }

    def register_model_output(self, db: Session, payload: AIMLModelOutputIn) -> dict[str, Any]:
        """Accept externally computed AI/ML anomaly/uncertainty results with honest model-status flags."""
        loc = db.query(Location).filter(Location.id == payload.location_id).first()
        if loc is None:
            raise NotFoundError(f"Location {payload.location_id} not found.")

        ts = ensure_utc(payload.timestamp_utc)
        uid = f"ML-{loc.id}-{uuid.uuid4().hex[:8].upper()}"
        event = AnomalyEvent(
            event_uid=uid,
            location_id=loc.id,
            anomaly_type="external_ml_detection" if payload.is_anomaly else "external_ml_evaluation",
            start_time_utc=ts,
            end_time_utc=ts,
            intensity_score=payload.anomaly_score,
            deviation_value=payload.anomaly_score,
            variables_json=payload.variables or ["unspecified"],
            historical_context_json={
                "model_name": payload.model_name,
                "model_version": payload.model_version,
                "is_evaluated_model": payload.is_evaluated_model,
                "uncertainty_interval": payload.uncertainty_interval,
            },
            detection_method=f"aiml_bridge:{payload.model_name}@{payload.model_version}",
            confidence=payload.anomaly_score if payload.is_evaluated_model else 0.5,
            explanation=payload.explanation,
            status="active" if payload.is_anomaly else "monitored",
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        return {
            "accepted": True,
            "event_uid": event.event_uid,
            "model_name": payload.model_name,
            "is_evaluated_model": payload.is_evaluated_model,
            "integration_note": (
                "Accepted evaluated ML model output."
                if payload.is_evaluated_model
                else "Recorded with is_evaluated_model=False; model pending formal team evaluation."
            ),
        }

    def get_integration_status(self) -> dict[str, Any]:
        """Report implemented, trained, evaluated, and inference-ready ML states honestly."""
        loaded = load_autoencoder_artifact(artifact_dir=DEFAULT_ARTIFACT_DIR, stem="autoencoder_latest")
        if loaded is not None:
            _, meta = loaded
            ae_status = {
                "implemented": True,
                "trained": True,
                "evaluated": bool(meta.get("is_evaluated_on_held_out_test", False)),
                "available_for_inference": True,
                "model_name": meta.get("model_name"),
                "model_version": meta.get("model_version"),
                "trained_at_utc": meta.get("trained_at_utc"),
                "feature_names": meta.get("feature_names"),
                "training_samples": meta.get("training_samples"),
                "validation_samples": meta.get("validation_samples"),
                "test_samples": meta.get("test_samples"),
                "selected_threshold": meta.get("selected_threshold"),
                "validation_metrics": meta.get("validation_metrics"),
                "test_metrics": meta.get("test_metrics"),
            }
        else:
            ae_status = {
                "implemented": True,
                "trained": False,
                "evaluated": False,
                "available_for_inference": False,
                "reason": "No trained autoencoder artifact found; run scripts/train_autoencoder.py.",
            }

        loaded_clf = load_hazard_classifier_artifact(artifact_dir=DEFAULT_ARTIFACT_DIR)
        if loaded_clf is not None:
            _, clf_meta = loaded_clf
            clf_status = {
                "implemented": True,
                "trained": True,
                "evaluated": bool(clf_meta.get("evaluated", False)),
                "available_for_inference": True,
                "model_name": clf_meta.get("model_name"),
                "model_version": clf_meta.get("model_version"),
                "label_source": clf_meta.get("label_source"),
                "training_samples": clf_meta.get("training_samples"),
                "validation_samples": clf_meta.get("validation_samples"),
                "test_samples": clf_meta.get("test_samples"),
                "per_hazard_metrics": clf_meta.get("per_hazard_metrics"),
            }
        else:
            clf_status = {"implemented": True, "trained": False, "evaluated": False, "available_for_inference": False}

        loaded_cal = load_uncertainty_calibrator_artifact(artifact_dir=DEFAULT_ARTIFACT_DIR)
        if loaded_cal is not None:
            _, cal_meta = loaded_cal
            cal_status = {
                "implemented": True,
                "trained": True,
                "evaluated": bool(cal_meta.get("evaluated", False)),
                "available_for_inference": True,
                "model_name": cal_meta.get("model_name"),
                "model_version": cal_meta.get("model_version"),
                "variables": cal_meta.get("variables"),
            }
        else:
            cal_status = {"implemented": True, "trained": False, "evaluated": False, "available_for_inference": False}

        return {
            "backend_implemented_analytics": [
                "statistical_thresholds",
                "historical_percentile_baselines",
                "rolling_averages_and_rates_of_change",
                "scikit_learn_isolation_forest",
                "tabular_reconstruction_autoencoder",
                "member3_hazard_classifier_proxy_rf",
                "member3_split_conformal_uncertainty_calibrator",
                "forecast_autopsy_mae_rmse_bias",
            ],
            "autoencoder_model": ae_status,
            "member3_models": {
                "ml_hazard_classifier": clf_status,
                "ensemble_uncertainty_calibrator": cal_status,
            },
            "member3_external_model_hooks": {
                "ml_hazard_classifier": "trained_and_integrated" if clf_status["available_for_inference"] else "interface_ready_pending_member3_model",
                "ensemble_uncertainty_calibrator": "trained_and_integrated" if cal_status["available_for_inference"] else "interface_ready_pending_member3_model",
            },
            "endpoints": {
                "export_clean_features": "/api/v1/aiml/features/{location_id}",
                "submit_model_output": "/api/v1/aiml/outputs",
            },
        }
