"""Priority 5 Computer Vision tests: preprocessing, U-Net CPU inference, postprocessing, API, Storm DNA, DB safety."""

import io
from pathlib import Path
import sqlite3
import struct
import zlib

import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import ValidationError
from app.cv.artifacts import get_cv_model_status, save_cv_numpy_artifact
from app.cv.dataset import derive_vil_proxy_mask, filter_aligned_sevir_events, split_sevir_events
from app.cv.evaluation import compute_segmentation_metrics
from app.cv.inference import ModelUnavailableError, StormCVAnalyzer
from app.cv.model import NumpyCompactStormUNet
from app.cv.postprocessing import extract_storm_regions
from app.cv.preprocessing import load_and_preprocess_upload, normalize_sevir_ir_pair
from app.models.intelligence import AnomalyEvent, CVDetection, StormDNAProfile
from app.models.location import Location


def _make_minimal_png_bytes(width: int = 192, height: int = 192, channels: int = 2) -> bytes:
    """Create a valid uncompressed/zlib PNG in memory using Python stdlib only."""
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0
        for x in range(width):
            for c in range(channels):
                raw_rows.append((x + y + c * 40) % 256)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw_rows)))
        + chunk(b"IEND", b"")
    )


def _build_test_unet_weights(head_bias: float = 2.5) -> dict[str, np.ndarray]:
    """Construct valid parameter tensors matching NumpyCompactStormUNet (2->16->32->64->32->16->1)."""
    rng = np.random.default_rng(42)
    weights: dict[str, np.ndarray] = {}

    def add_block(prefix: str, in_c: int, out_c: int) -> None:
        weights[f"{prefix}.c1.weight"] = (rng.normal(0, 0.05, size=(out_c, in_c, 3, 3))).astype(np.float32)
        weights[f"{prefix}.c1.bias"] = np.zeros(out_c, dtype=np.float32)
        weights[f"{prefix}.bn1.weight"] = np.ones(out_c, dtype=np.float32)
        weights[f"{prefix}.bn1.bias"] = np.zeros(out_c, dtype=np.float32)
        weights[f"{prefix}.bn1.running_mean"] = np.zeros(out_c, dtype=np.float32)
        weights[f"{prefix}.bn1.running_var"] = np.ones(out_c, dtype=np.float32)

        weights[f"{prefix}.c2.weight"] = (rng.normal(0, 0.05, size=(out_c, out_c, 3, 3))).astype(np.float32)
        weights[f"{prefix}.c2.bias"] = np.zeros(out_c, dtype=np.float32)
        weights[f"{prefix}.bn2.weight"] = np.ones(out_c, dtype=np.float32)
        weights[f"{prefix}.bn2.bias"] = np.zeros(out_c, dtype=np.float32)
        weights[f"{prefix}.bn2.running_mean"] = np.zeros(out_c, dtype=np.float32)
        weights[f"{prefix}.bn2.running_var"] = np.ones(out_c, dtype=np.float32)

    add_block("enc1", 2, 16)
    add_block("enc2", 16, 32)
    add_block("bottleneck", 32, 64)
    add_block("dec2", 96, 32)
    add_block("dec1", 48, 16)
    weights["head.weight"] = np.zeros((1, 16, 1, 1), dtype=np.float32)
    weights["head.bias"] = np.array([head_bias], dtype=np.float32)
    return weights


def test_preprocessing_npz_npy_png_and_validation() -> None:
    ir069 = np.full((192, 192), -4000, dtype=np.int16)
    ir107 = np.full((192, 192), -2500, dtype=np.int16)
    tensor = normalize_sevir_ir_pair(ir069, ir107)
    assert tensor.shape == (2, 192, 192)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor, 0.0, atol=1e-5)

    # NPZ upload
    buf = io.BytesIO()
    np.savez_compressed(buf, ir069=ir069, ir107=ir107)
    out_npz, meta_npz = load_and_preprocess_upload("sample.npz", buf.getvalue())
    assert out_npz.shape == (2, 192, 192)
    assert meta_npz["format"] == "npz"

    # NPY (192, 192, 2) upload
    buf_npy = io.BytesIO()
    np.save(buf_npy, np.zeros((192, 192, 2), dtype=np.float32))
    out_npy, meta_npy = load_and_preprocess_upload("sample.npy", buf_npy.getvalue())
    assert out_npy.shape == (2, 192, 192)
    assert meta_npy["format"] == "npy"

    # PNG upload (resized / normalized)
    png_bytes = _make_minimal_png_bytes(64, 64, channels=2)
    out_png, meta_png = load_and_preprocess_upload("sample.png", png_bytes)
    assert out_png.shape == (2, 192, 192)
    assert meta_png["format"] == "png"

    # Invalid extension / corrupted payload
    with pytest.raises(ValidationError):
        load_and_preprocess_upload("bad.txt", b"hello")
    with pytest.raises(ValidationError):
        load_and_preprocess_upload("corrupt.png", b"not-a-png")
    with pytest.raises(ValidationError):
        load_and_preprocess_upload("empty.npz", b"")


def test_unet_shapes_and_sevir_event_grouped_split() -> None:
    model = NumpyCompactStormUNet(_build_test_unet_weights(head_bias=0.0))
    inp = np.zeros((2, 192, 192), dtype=np.float32)
    probs = model.predict_proba(inp)
    assert probs.shape == (192, 192)
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0

    # SEVIR event-grouped chronological split check (no event overlap)
    rows = []
    for i in range(10):
        eid = f"S100{i}" if i < 7 else f"R200{i}"
        ts = f"2019-06-{10 + i:02d}T12:00:00Z"
        for mod in ("ir069", "ir107", "vil"):
            rows.append({"id": eid, "img_type": mod, "time_utc": ts, "file_name": f"{mod}/{i}.h5", "file_index": 0})
    df = pd.DataFrame(rows)
    aligned = filter_aligned_sevir_events(df)
    splits = split_sevir_events(aligned)
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])

    vil = np.zeros((384, 384), dtype=np.uint8)
    vil[100:110, 100:110] = 90
    proxy = derive_vil_proxy_mask(vil)
    assert proxy.shape == (192, 192)
    assert proxy.sum() > 0


def test_empty_masks_evaluation_and_postprocessing_geojson() -> None:
    empty_true = np.zeros((192, 192), dtype=np.float32)
    empty_prob = np.zeros((192, 192), dtype=np.float32)
    metrics_empty = compute_segmentation_metrics(empty_true, empty_prob, threshold=0.5)
    assert metrics_empty["dice"] == 1.0
    assert metrics_empty["iou"] == 1.0
    assert metrics_empty["note"] == "Both ground-truth proxy mask and prediction are empty."

    # Non-empty mask with contours + GeoJSON
    prob = np.zeros((192, 192), dtype=np.float32)
    prob[60:90, 70:110] = 0.85

    no_geo = extract_storm_regions(prob, threshold=0.5, geo_bounds=None)
    assert no_geo["storm_detected"] is True
    assert no_geo["region_count"] == 1
    assert no_geo["georeferenced"] is False
    assert no_geo["region_geojson"] is None
    assert no_geo["total_area_sqkm"] is None
    assert len(no_geo["regions"][0]["pixel_contour"]) >= 4

    with_geo = extract_storm_regions(
        prob,
        threshold=0.5,
        geo_bounds={"min_lat": 28.0, "min_lon": -98.0, "max_lat": 32.0, "max_lon": -94.0},
    )
    assert with_geo["georeferenced"] is True
    assert with_geo["total_area_sqkm"] is not None and with_geo["total_area_sqkm"] > 0
    geojson = with_geo["region_geojson"]
    assert geojson is not None and geojson["type"] == "Polygon"
    ring = geojson["coordinates"][0]
    assert ring[0] == ring[-1]


def test_api_cv_status_missing_artifact_and_invalid_upload(client, monkeypatch, tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_cv_artifacts"
    empty_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("app.api.routes.integrations._cv_analyzer.artifact_dir", empty_dir)
    monkeypatch.setattr(
        "app.api.routes.integrations.get_cv_model_status",
        lambda: get_cv_model_status(artifact_dir=empty_dir),
    )

    status_resp = client.get("/api/v1/cv/status")
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["model_available"] is False
    assert body["model_trained"] is False
    assert body["inference_device"] == "cpu"
    assert body["georeferencing_supported"] is True

    # Missing file upload must fail validation (422)
    missing_resp = client.post("/api/v1/cv/analyze")
    assert missing_resp.status_code == 422

    # Corrupted upload must fail validation (422)
    bad_resp = client.post(
        "/api/v1/cv/analyze",
        files={"file": ("bad.txt", b"invalid", "text/plain")},
    )
    assert bad_resp.status_code == 422

    # Valid upload without trained artifact must honestly return 503 model_unavailable
    png_bytes = _make_minimal_png_bytes(64, 64, channels=2)
    unavail_resp = client.post(
        "/api/v1/cv/analyze",
        files={"file": ("frame.png", png_bytes, "image/png")},
    )
    assert unavail_resp.status_code == 503
    assert unavail_resp.json()["error_code"] == "model_unavailable"


def test_cv_analyze_openapi_multipart_schema_and_trained_inference(client) -> None:
    schema_resp = client.get("/api/v1/openapi.json")
    assert schema_resp.status_code == 200
    openapi = schema_resp.json()
    op = openapi["paths"]["/api/v1/cv/analyze"]["post"]
    multipart_schema = op["requestBody"]["content"]["multipart/form-data"]["schema"]
    if "$ref" in multipart_schema:
        ref_name = multipart_schema["$ref"].split("/")[-1]
        multipart_schema = openapi["components"]["schemas"][ref_name]

    props = multipart_schema["properties"]
    assert "file" in props
    assert "file" in multipart_schema.get("required", [])
    for field in ("location_id", "event_uid", "timestamp_utc", "min_lat", "min_lon", "max_lat", "max_lon"):
        assert field in props

    # Confirm live CV status reports trained artifact if present on disk
    status_resp = client.get("/api/v1/cv/status")
    assert status_resp.status_code == 200
    cv_status = status_resp.json()
    if cv_status["model_available"]:
        assert cv_status["model_trained"] is True
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            ir069=np.full((192, 192), -4000, dtype=np.int16),
            ir107=np.full((192, 192), -2500, dtype=np.int16),
        )
        analyze_resp = client.post(
            "/api/v1/cv/analyze",
            files={"file": ("sevir_frame.npz", buf.getvalue(), "application/octet-stream")},
            data={
                "timestamp_utc": "2026-12-31T12:00:00Z",
                "min_lat": "28.0",
                "min_lon": "-98.0",
                "max_lat": "32.0",
                "max_lon": "-94.0",
            },
        )
        assert analyze_resp.status_code == 200
        payload = analyze_resp.json()
        assert payload["status"] == "completed"
        assert payload["inference_device"] == "cpu"
        assert payload["georeferenced"] is True


def test_analyzer_with_isolated_artifact_and_storm_dna_integration(db_session, tmp_path: Path) -> None:
    loc = Location(name="Test Gulf", latitude=30.0, longitude=-96.0, timezone="UTC", is_saved=True)
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    anm = AnomalyEvent(
        event_uid="ANM-TEST-CV01",
        location_id=loc.id,
        anomaly_type="pressure_drop",
        start_time_utc=loc.created_at_utc,
        end_time_utc=loc.created_at_utc,
        intensity_score=0.88,
        deviation_value=-12.0,
        variables_json=["pressure_hpa"],
        historical_context_json={"baseline_samples": 100},
        detection_method="statistical_zscore",
        confidence=0.81,
        explanation="Test anomaly",
        detected_at_utc=loc.created_at_utc,
    )
    db_session.add(anm)
    db_session.commit()
    db_session.refresh(anm)

    dna = StormDNAProfile(
        event_uid="DNA-TEST-CV01",
        anomaly_event_id=anm.id,
        location_id=loc.id,
        event_type="pressure_drop",
        region_label="Test Gulf",
        intensity_peak=0.88,
        duration_hours=6.0,
        trend_status="intensifying",
        variables_json=["pressure_hpa"],
        historical_context_json={"baseline_samples": 100},
        timeline_json=[],
        detection_confidence=0.81,
        summary="Initial DNA profile",
        start_time_utc=loc.created_at_utc,
        latest_time_utc=loc.created_at_utc,
    )
    db_session.add(dna)
    db_session.commit()

    # Save a temporary test artifact ONLY inside pytest tmp_path
    artifact_dir = tmp_path / "cv_art"
    save_cv_numpy_artifact(
        _build_test_unet_weights(head_bias=2.5),
        {
            "model_trained": True,
            "artifact_version": "test-1.0.0",
            "training_dataset": "unit_test_fixture",
            "selected_threshold": 0.5,
        },
        artifact_dir=artifact_dir,
    )
    status_info = get_cv_model_status(artifact_dir=artifact_dir)
    assert status_info["model_available"] is True

    analyzer = StormCVAnalyzer(artifact_dir=artifact_dir)
    buf = io.BytesIO()
    np.savez_compressed(buf, ir069=np.zeros((192, 192), dtype=np.float32), ir107=np.zeros((192, 192), dtype=np.float32))

    # 1. Without georeferencing: returns pixel-space only, does NOT persist CVDetection
    res_pixel = analyzer.analyze_upload(db_session, "frame.npz", buf.getvalue(), location_id=loc.id, event_uid=dna.event_uid)
    assert res_pixel["georeferenced"] is False
    assert res_pixel["region_geojson"] is None
    assert res_pixel["total_area_sqkm"] is None
    assert res_pixel["persisted_detection_id"] is None

    # 2. With georeferencing: persists CVDetection and updates StormDNAProfile
    res_geo = analyzer.analyze_upload(
        db_session,
        "frame.npz",
        buf.getvalue(),
        location_id=loc.id,
        event_uid=dna.event_uid,
        geo_bounds={"min_lat": 28.0, "min_lon": -98.0, "max_lat": 32.0, "max_lon": -94.0},
    )
    assert res_geo["georeferenced"] is True
    assert res_geo["persisted_detection_id"] is not None
    assert res_geo["linked_storm_dna_uid"] == dna.event_uid
    assert db_session.query(CVDetection).count() == 1

    db_session.refresh(dna)
    assert dna.affected_area_sqkm is not None and dna.affected_area_sqkm > 0
    assert len(dna.timeline_json) == 1


def test_real_sqlite_database_preserved() -> None:
    """Verify the production/local climaquest.db file still exists and was not reset."""
    db_path = Path(__file__).resolve().parents[1] / "climaquest.db"
    if not db_path.exists():
        pytest.skip("climaquest.db not present in this checkout")
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"locations", "weather_records", "anomaly_events", "storm_dna_profiles"}.issubset(tables)
    finally:
        conn.close()
