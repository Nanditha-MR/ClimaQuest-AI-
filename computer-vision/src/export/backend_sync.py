"""
ClimaQuest AI — Export Module: Backend Integration Adapter (Member 2 -> Member 4)
Transforms Engine 1 tracking & GeoJSON outputs into Member 4's exact
`CVDetectionIn` contract (`POST /api/v1/cv/detections`) and chains
`external_event_ref` -> `event_uid` across consecutive frames.
"""

import json
import urllib.request
from typing import Any, Dict, List, Optional


class BackendCVSyncClient:
    """
    Serializes Engine 1 event summaries + GeoJSON Features into Member 4's
    `CVDetectionIn` payloads and optionally submits them to FastAPI (`http://127.0.0.1:8000`).
    """

    def __init__(
        self,
        backend_base_url: str = "http://127.0.0.1:8000/api/v1",
        source_label: str = "cv_storm_segmenter_v1",
        normalize_intensity: bool = True,
    ):
        self.backend_base_url = backend_base_url.rstrip("/")
        self.source_label = source_label
        self.normalize_intensity = normalize_intensity
        # Maps Engine 1 integer track_id -> Backend StormDNA event_uid (e.g. DNA-CV-...)
        self.track_to_event_uid: Dict[int, str] = {}

    def build_cv_detection_payload(
        self,
        event: Dict[str, Any],
        geojson_feature: Optional[Dict[str, Any]],
        timestamp_utc: str,
        location_id: Optional[int] = None,
        image_reference: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Builds a single payload conforming strictly to Member 4's `CVDetectionIn` Pydantic schema.
        """
        track_id = int(event["track_id"])
        geo = event.get("spatial", {}).get("centroid_geo", {})
        lat = geo.get("lat")
        lon = geo.get("lon")
        if lat is None or lon is None:
            raise ValueError(
                f"Track {track_id} is missing geographic coordinates (centroid_geo). "
                "Provide geographic `bounds` when running the CV pipeline."
            )

        area_sqkm = float(event.get("spatial", {}).get("area_km2", 0.0))
        max_dbz = float(event.get("radiometric", {}).get("max_intensity", 0.0))
        if self.normalize_intensity:
            intensity_estimate = round(max(0.0, min(1.0, max_dbz / 75.0)), 4)
        else:
            intensity_estimate = round(max(0.0, max_dbz), 2)

        persistence = float(event.get("persistence", {}).get("persistence_score", 0.75))
        confidence = round(max(0.5, min(0.99, 0.55 + 0.44 * persistence)), 4)

        region_geojson = None
        if geojson_feature is not None:
            # Member 4's _validate_geojson accepts Polygon, MultiPolygon, or Feature
            geom = geojson_feature.get("geometry")
            if geom and geom.get("type") in {"Polygon", "MultiPolygon"}:
                region_geojson = {
                    "type": geom["type"],
                    "coordinates": geom["coordinates"],
                }

        return {
            "event_uid": self.track_to_event_uid.get(track_id),
            "location_id": location_id,
            "timestamp_utc": timestamp_utc,
            "latitude": round(float(lat), 5),
            "longitude": round(float(lon), 5),
            "region_geojson": region_geojson,
            "area_sqkm": round(area_sqkm, 2),
            "intensity_estimate": intensity_estimate,
            "confidence": confidence,
            "image_reference": image_reference,
            "source_label": self.source_label,
        }

    def build_frame_payloads(
        self,
        pipeline_result: Dict[str, Any],
        location_id: Optional[int] = None,
        image_reference: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Converts all tracked storm events in a pipeline frame into `CVDetectionIn` payloads."""
        summary = pipeline_result["summary"]
        geojson_fc = pipeline_result["geojson"]
        timestamp_utc = summary["timestamp"]

        feature_by_tid: Dict[int, Dict[str, Any]] = {}
        for feat in geojson_fc.get("features", []):
            tid = feat.get("properties", {}).get("track_id")
            if tid is not None:
                feature_by_tid[int(tid)] = feat

        payloads: List[Dict[str, Any]] = []
        for ev in summary.get("events", []):
            tid = int(ev["track_id"])
            payloads.append(
                self.build_cv_detection_payload(
                    event=ev,
                    geojson_feature=feature_by_tid.get(tid),
                    timestamp_utc=timestamp_utc,
                    location_id=location_id,
                    image_reference=image_reference,
                )
            )
        return payloads

    def submit_frame(
        self,
        pipeline_result: Dict[str, Any],
        location_id: Optional[int] = None,
        image_reference: Optional[str] = None,
        timeout_sec: float = 10.0,
    ) -> List[Dict[str, Any]]:
        """
        Submits each storm detection in a frame to `POST /api/v1/cv/detections`
        and caches the returned `external_event_ref` so future frames link to the same Storm DNA.
        """
        responses: List[Dict[str, Any]] = []
        events = pipeline_result["summary"].get("events", [])
        payloads = self.build_frame_payloads(
            pipeline_result=pipeline_result,
            location_id=location_id,
            image_reference=image_reference,
        )

        url = f"{self.backend_base_url}/cv/detections"
        for ev, payload in zip(events, payloads):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                ref = body.get("external_event_ref")
                if ref:
                    self.track_to_event_uid[int(ev["track_id"])] = ref
                responses.append(body)

        return responses
