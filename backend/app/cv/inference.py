"""CPU storm-region inference service integrating with CVIntegrationService and StormDNAService."""

from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import ClimaQuestError, ValidationError
from app.cv.artifacts import DEFAULT_CV_ARTIFACT_DIR, DEFAULT_CV_STEM, load_cv_artifact
from app.cv.postprocessing import extract_storm_regions
from app.cv.preprocessing import load_and_preprocess_upload
from app.schemas.intelligence import CVDetectionIn
from app.services.cv_service import CVIntegrationService
from app.utils.geo import validate_coordinates
from app.utils.time_utils import utc_now


class ModelUnavailableError(ClimaQuestError):
    """Raised when a trained CV model artifact is not present."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503, error_code="model_unavailable")


class StormCVAnalyzer:
    """Runs CPU U-Net inference on uploaded satellite frames and links georeferenced detections."""

    def __init__(
        self,
        artifact_dir: Path = DEFAULT_CV_ARTIFACT_DIR,
        stem: str = DEFAULT_CV_STEM,
        cv_integration: CVIntegrationService | None = None,
    ) -> None:
        self.artifact_dir = artifact_dir
        self.stem = stem
        self.cv_integration = cv_integration or CVIntegrationService()

    def analyze_upload(
        self,
        db: Session,
        filename: str,
        content: bytes,
        location_id: int | None = None,
        event_uid: str | None = None,
        timestamp_utc: datetime | None = None,
        geo_bounds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Validate upload, load verified CV artifact, run CPU inference, and persist if georeferenced."""
        if geo_bounds is not None:
            validate_coordinates(geo_bounds["min_lat"], geo_bounds["min_lon"])
            validate_coordinates(geo_bounds["max_lat"], geo_bounds["max_lon"])
            if geo_bounds["min_lat"] >= geo_bounds["max_lat"] or geo_bounds["min_lon"] >= geo_bounds["max_lon"]:
                raise ValidationError("Geographic bounds must satisfy min_lat < max_lat and min_lon < max_lon.")

        # 1. Validate and preprocess input first so corrupted uploads fail with 422 even before inference
        tensor, input_meta = load_and_preprocess_upload(filename, content)

        # 2. Load verified trained artifact (never substitute random weights)
        loaded = load_cv_artifact(artifact_dir=self.artifact_dir, stem=self.stem)
        if loaded is None:
            raise ModelUnavailableError(
                "No trained CV storm-region segmentation artifact is available in backend/artifacts/cv/. "
                "Train the model using notebooks/train_sevir_storm_unet_colab.ipynb and export CPU weights."
            )

        model, meta = loaded
        threshold = float(meta.get("selected_threshold", 0.5))

        # 3. Run CPU inference
        prob_mask = model.predict_proba(tensor)
        extracted = extract_storm_regions(prob_mask, threshold=threshold, geo_bounds=geo_bounds)

        ts = timestamp_utc or utc_now()
        persisted_detection_id: int | None = None
        linked_event_uid: str | None = None

        # 4. Persist to CVDetection + StormDNAProfile ONLY when valid georeferencing exists and storm detected
        if extracted["georeferenced"] and extracted["storm_detected"] and extracted["regions"]:
            primary = max(extracted["regions"], key=lambda r: r["pixel_count"])
            det = self.cv_integration.ingest_detection(
                db,
                CVDetectionIn(
                    event_uid=event_uid,
                    location_id=location_id,
                    timestamp_utc=ts,
                    latitude=primary["centroid_lat"],
                    longitude=primary["centroid_lon"],
                    region_geojson=extracted["region_geojson"],
                    area_sqkm=extracted["total_area_sqkm"],
                    intensity_estimate=primary["max_probability"],
                    confidence=primary["mean_probability"],
                    image_reference=filename,
                    source_label=f"storm_unet@{meta.get('artifact_version', '1.0.0')}",
                ),
            )
            persisted_detection_id = det.id
            linked_event_uid = det.external_event_ref

        return {
            "status": "completed",
            "inference_device": "cpu",
            "model_version": meta.get("artifact_version"),
            "threshold_used": threshold,
            "input_metadata": input_meta,
            "storm_detected": extracted["storm_detected"],
            "region_count": extracted["region_count"],
            "total_storm_pixels": extracted["total_storm_pixels"],
            "coverage_ratio": extracted["coverage_ratio"],
            "georeferenced": extracted["georeferenced"],
            "total_area_sqkm": extracted["total_area_sqkm"],
            "region_geojson": extracted["region_geojson"],
            "regions": extracted["regions"],
            "persisted_detection_id": persisted_detection_id,
            "linked_storm_dna_uid": linked_event_uid,
            "georeferencing_note": (
                "GeoJSON polygon and area_sqkm computed from supplied geographic bounds."
                if extracted["georeferenced"]
                else "No geographic bounds supplied; returning pixel-space contours only without inventing coordinates or area."
            ),
            "supervision_note": meta.get(
                "supervision_note",
                "Model trained on radar-VIL-derived proxy masks, not manual meteorological boundaries.",
            ),
        }
