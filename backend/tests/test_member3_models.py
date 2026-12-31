"""Member 3 tests: Hazard Classifier, Split-Conformal Uncertainty Calibrator, and API integration."""

from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.hazard_classifier import (
    HAZARD_CATEGORIES,
    HAZARD_FEATURE_NAMES,
    Member3HazardClassifier,
    extract_hazard_feature_matrix,
    load_hazard_classifier_artifact,
    save_hazard_classifier_artifact,
)
from app.ml.uncertainty_calibrator import (
    ConformalUncertaintyCalibrator,
    load_uncertainty_calibrator_artifact,
    save_uncertainty_calibrator_artifact,
)


def test_member3_hazard_classifier_train_eval_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 180
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
            "temperature_c": rng.normal(28.0, 5.0, size=n),
            "humidity_pct": rng.uniform(35.0, 95.0, size=n),
            "precipitation_mm": rng.exponential(1.2, size=n),
            "wind_speed_kmh": rng.uniform(5.0, 38.0, size=n),
            "wind_gusts_kmh": rng.uniform(10.0, 55.0, size=n),
            "pressure_hpa": rng.normal(1010.0, 4.0, size=n),
        }
    )
    X = extract_hazard_feature_matrix(df)
    assert X.shape == (n, len(HAZARD_FEATURE_NAMES))

    y_all = {
        cat: (rng.uniform(size=n) > 0.80).astype(int)
        for cat in HAZARD_CATEGORIES
    }
    X_tr, X_va, X_te = X[:120], X[120:150], X[150:]
    y_tr = {k: v[:120] for k, v in y_all.items()}
    y_va = {k: v[120:150] for k, v in y_all.items()}
    y_te = {k: v[150:] for k, v in y_all.items()}

    clf = Member3HazardClassifier()
    metrics = clf.fit_and_evaluate(X_tr, y_tr, X_va, y_va, X_te, y_te)
    for cat in HAZARD_CATEGORIES:
        assert "held_out_test_proxy" in metrics[cat]
        assert "confusion_matrix" in metrics[cat]["held_out_test_proxy"]

    save_hazard_classifier_artifact(clf, {"trained": True, "model_version": "test-1.0"}, artifact_dir=tmp_path)
    loaded = load_hazard_classifier_artifact(artifact_dir=tmp_path)
    assert loaded is not None
    loaded_clf, _ = loaded
    preds = loaded_clf.predict_frame(df.tail(6))
    assert set(preds.keys()) == set(HAZARD_CATEGORIES)
    for cat in HAZARD_CATEGORIES:
        assert 0.0 <= preds[cat]["elevated_risk_probability"] <= 1.0


def test_member3_conformal_uncertainty_calibrator_coverage_and_intervals(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    pairs = [(float((i % 72) + 1), float(rng.normal(0.0, 1.2))) for i in range(120)]
    cal = ConformalUncertaintyCalibrator(alpha_levels=(0.20, 0.10))
    report = cal.fit_and_evaluate({"temperature_c": pairs})

    assert report["temperature_c"]["status"] == "calibrated"
    cov90 = report["temperature_c"]["coverage_metrics"]["90%"]["empirical_coverage"]
    assert 0.70 <= cov90 <= 1.0
    interval = cal.build_interval("temperature_c", 25.0, 24.0, "90%")
    assert interval is not None
    assert interval["lower"] < 25.0 < interval["upper"]

    save_uncertainty_calibrator_artifact(cal, {"trained": True, "model_version": "test-1.0"}, artifact_dir=tmp_path)
    loaded = load_uncertainty_calibrator_artifact(artifact_dir=tmp_path)
    assert loaded is not None


def test_aiml_status_exposes_trained_member3_models(client) -> None:
    resp = client.get("/api/v1/aiml/status")
    assert resp.status_code == 200
    body = resp.json()
    assert "member3_models" in body
    assert body["member3_models"]["ml_hazard_classifier"]["available_for_inference"] is True
    assert body["member3_models"]["ensemble_uncertainty_calibrator"]["available_for_inference"] is True
