"""Offline CLI script to train and evaluate the ClimaQuest AI Tabular Autoencoder."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.db.session import SessionLocal  # noqa: E402
from app.ml.autoencoder import DEFAULT_ARTIFACT_DIR, save_autoencoder_artifact  # noqa: E402
from app.ml.evaluator import DEFAULT_FEATURES, train_and_evaluate_autoencoder  # noqa: E402
from app.models.weather import WeatherRecord  # noqa: E402
from app.utils.time_utils import ensure_utc  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & evaluate TabularAutoencoder on historical DB records.")
    parser.add_argument("--location-id", type=int, default=2, help="Location ID in climaquest.db (default: 2).")
    parser.add_argument("--version", type=str, default="1.0.0", help="Model version tag.")
    parser.add_argument("--stem", type=str, default="autoencoder_latest", help="Artifact file stem.")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        rows = (
            db.query(WeatherRecord)
            .filter(
                WeatherRecord.location_id == args.location_id,
                WeatherRecord.data_category == "historical_reanalysis",
            )
            .order_by(WeatherRecord.timestamp_utc.asc())
            .all()
        )
    finally:
        db.close()

    if not rows:
        print(json.dumps({"status": "insufficient_data", "reason": "No historical_reanalysis records found."}, indent=2))
        return 1

    records = [
        {
            "timestamp_utc": ensure_utc(r.timestamp_utc),
            **{col: getattr(r, col) for col in DEFAULT_FEATURES},
        }
        for r in rows
    ]
    df = pd.DataFrame(records)
    result = train_and_evaluate_autoencoder(df, model_version=args.version)

    if result["status"] != "trained_and_evaluated":
        print(json.dumps(result, indent=2))
        return 1

    model_path, meta_path = save_autoencoder_artifact(
        result["autoencoder"],
        result["metadata"],
        artifact_dir=DEFAULT_ARTIFACT_DIR,
        stem=args.stem,
    )

    summary = {
        "status": result["status"],
        "location_id": args.location_id,
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
        "feature_names": result["metadata"].feature_names,
        "hidden_layer_sizes": result["metadata"].hidden_layer_sizes,
        "training_samples": result["metadata"].training_samples,
        "validation_samples": result["metadata"].validation_samples,
        "test_samples": result["metadata"].test_samples,
        "train_time_start_utc": result["metadata"].train_time_start_utc,
        "train_time_end_utc": result["metadata"].train_time_end_utc,
        "train_loss_mse": result["train_loss_mse"],
        "val_loss_mse": result["val_loss_mse"],
        "test_loss_mse": result["test_loss_mse"],
        "threshold_p95": result["metadata"].threshold_p95,
        "threshold_p99": result["metadata"].threshold_p99,
        "selected_threshold": result["metadata"].selected_threshold,
        "val_metrics": result["val_metrics"],
        "test_metrics": result["test_metrics"],
        "synthetic_proxy_benchmark": result["synthetic_proxy_benchmark"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
