"""Comprehensive Priority 2 tests for TabularAutoencoder, chronological evaluator, and inference."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.ml.autoencoder import (
    TabularAutoencoder,
    load_autoencoder_artifact,
    save_autoencoder_artifact,
)
from app.ml.evaluator import (
    DEFAULT_FEATURES,
    chronological_split,
    evaluate_synthetic_injection,
    train_and_evaluate_autoencoder,
)
from app.models.location import Location
from app.services.aiml_bridge import AIMLBridgeService
from app.services.anomaly_service import AnomalyService


def _make_synthetic_weather_series(rows: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t = np.arange(rows, dtype=float)
    temp = 24.0 + 4.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.3, rows)
    hum = 65.0 - 10.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 1.0, rows)
    rain = np.where((np.arange(rows) % 17) == 0, 0.4, 0.0)
    wind = 12.0 + 3.0 * np.cos(2 * np.pi * t / 24.0) + rng.normal(0, 0.4, rows)
    press = 1013.0 + 1.5 * np.sin(2 * np.pi * t / 72.0) + rng.normal(0, 0.2, rows)
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(base, periods=rows, freq="1h", tz="UTC"),
            "temperature_c": temp,
            "humidity_pct": hum,
            "precipitation_mm": rain,
            "wind_speed_kmh": wind,
            "pressure_hpa": press,
        }
    )


def test_autoencoder_architecture_bottleneck_and_mse_reconstruction() -> None:
    df = _make_synthetic_weather_series(120)
    ae = TabularAutoencoder(feature_names=DEFAULT_FEATURES, hidden_dim=8, bottleneck_dim=2, random_state=42)
    assert ae.bottleneck_dim < len(DEFAULT_FEATURES)
    assert ae.hidden_layer_sizes == (8, 2, 8)

    with pytest.raises(ValueError):
        TabularAutoencoder(feature_names=DEFAULT_FEATURES, hidden_dim=8, bottleneck_dim=5)

    ae.fit(df)
    recon = ae.reconstruct(df)
    assert recon.shape == (120, len(DEFAULT_FEATURES))

    mses, sq_errs = ae.reconstruction_errors(df)
    assert mses.shape == (120,)
    assert sq_errs.shape == (120, len(DEFAULT_FEATURES))
    assert float(np.mean(mses)) >= 0.0


def test_chronological_split_70_15_15_no_overlap_and_scaler_train_only() -> None:
    df = _make_synthetic_weather_series(200)
    # Shuffle input order to prove chronological_split restores strict time order
    shuffled = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    train_df, val_df, test_df = chronological_split(shuffled, train_ratio=0.70, val_ratio=0.15)

    assert len(train_df) == 140
    assert len(val_df) == 30
    assert len(test_df) == 30

    assert train_df["timestamp_utc"].max() < val_df["timestamp_utc"].min()
    assert val_df["timestamp_utc"].max() < test_df["timestamp_utc"].min()

    # Verify scaler is fitted ONLY on train_df
    ae = TabularAutoencoder(feature_names=DEFAULT_FEATURES, hidden_dim=8, bottleneck_dim=2, random_state=42)
    ae.fit(train_df)
    expected_train_means = train_df[DEFAULT_FEATURES].mean().to_numpy()
    np.testing.assert_allclose(ae.scaler.mean_, expected_train_means, rtol=1e-6)


def test_offline_training_pipeline_validation_threshold_and_synthetic_proxy() -> None:
    df = _make_synthetic_weather_series(200)
    res = train_and_evaluate_autoencoder(df, model_version="1.0.0-test")
    assert res["status"] == "trained_and_evaluated"

    meta = res["metadata"]
    assert meta.training_samples == 140
    assert meta.validation_samples == 30
    assert meta.test_samples == 30
    assert meta.selected_threshold == meta.threshold_p99
    assert meta.threshold_p99 >= meta.threshold_p95
    assert meta.is_evaluated_on_held_out_test is True
    assert res["train_loss_mse"] >= 0.0
    assert res["val_loss_mse"] >= 0.0
    assert res["test_loss_mse"] >= 0.0

    # Controlled synthetic injection proxy test
    proxy = res["synthetic_proxy_benchmark"]
    assert proxy["evaluation_type"] == "controlled_synthetic_injection_proxy"
    assert proxy["recall"] > 0.8


def test_model_save_load_metadata_and_missing_artifact(tmp_path) -> None:
    assert load_autoencoder_artifact(artifact_dir=tmp_path, stem="missing") is None

    df = _make_synthetic_weather_series(160)
    res = train_and_evaluate_autoencoder(df, model_version="2.1.0")
    model_path, meta_path = save_autoencoder_artifact(
        res["autoencoder"], res["metadata"], artifact_dir=tmp_path, stem="ae_test"
    )
    assert model_path.exists()
    assert meta_path.exists()

    loaded = load_autoencoder_artifact(artifact_dir=tmp_path, stem="ae_test")
    assert loaded is not None
    ae_loaded, meta_loaded = loaded
    assert meta_loaded["model_version"] == "2.1.0"
    assert meta_loaded["feature_names"] == DEFAULT_FEATURES
    assert meta_loaded["is_evaluated_on_held_out_test"] is True
    mses, _ = ae_loaded.reconstruction_errors(df.tail(10))
    assert len(mses) == 10


def test_insufficient_data_and_missing_feature_handling() -> None:
    small_df = _make_synthetic_weather_series(50)
    res_small = train_and_evaluate_autoencoder(small_df)
    assert res_small["status"] == "insufficient_data"

    # Drop a feature column completely -> should still work if >= 3 valid features remain
    partial_df = _make_synthetic_weather_series(150).drop(columns=["pressure_hpa"])
    res_partial = train_and_evaluate_autoencoder(partial_df)
    assert res_partial["status"] == "trained_and_evaluated"
    assert "pressure_hpa" not in res_partial["metadata"].feature_names


def test_autoencoder_inference_integration_with_anomaly_service(db_session, tmp_path) -> None:
    loc = Location(name="AEInferenceCity", latitude=12.97, longitude=77.59, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    hist_df = _make_synthetic_weather_series(160)
    res = train_and_evaluate_autoencoder(hist_df, model_version="1.0.0-int")
    save_autoencoder_artifact(res["autoencoder"], res["metadata"], artifact_dir=tmp_path, stem="ae_int")

    # Build observed window with an extreme spike at the end (all timestamps <= ref_now)
    ref_now = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)
    recent_df = _make_synthetic_weather_series(30)
    recent_df["timestamp_utc"] = pd.date_range(ref_now - timedelta(hours=29), periods=30, freq="1h", tz="UTC")
    recent_df.loc[27:29, "temperature_c"] = 48.0
    recent_df.loc[27:29, "pressure_hpa"] = 985.0
    recent_df.loc[27:29, "wind_speed_kmh"] = 85.0

    svc = AnomalyService(artifact_dir=tmp_path, autoencoder_stem="ae_int")
    events = svc.evaluate_dataframes(db_session, loc, hist_df, recent_df, reference_time_utc=ref_now)
    ae_events = [e for e in events if e.anomaly_type == "autoencoder_reconstruction_anomaly"]
    assert len(ae_events) == 1
    ctx = ae_events[0].historical_context_json
    assert ctx["model_version"] == "1.0.0-int"
    assert ctx["reconstruction_error_mse"] > ctx["threshold_used"]
    assert len(ctx["top_contributing_features"]) == len(DEFAULT_FEATURES)
    assert len(ctx["affected_timestamps"]) >= 3


def test_aiml_bridge_status_reflects_real_artifact_state(client) -> None:
    resp = client.get("/api/v1/aiml/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "tabular_reconstruction_autoencoder" in data["backend_implemented_analytics"]
    assert data["autoencoder_model"]["implemented"] is True
    assert data["autoencoder_model"]["trained"] is True
    assert data["autoencoder_model"]["evaluated"] is True
    assert data["autoencoder_model"]["available_for_inference"] is True
