"""Member 3: Supervised Hazard Classifier trained on chronological reanalysis proxy pseudo-labels."""

from pathlib import Path
from typing import Any
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

DEFAULT_ML_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "models"
HAZARD_CLASSIFIER_STEM = "hazard_classifier_latest"

HAZARD_FEATURE_NAMES = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_kmh",
    "wind_gusts_kmh",
    "pressure_hpa",
    "precip_3h_mm",
    "pressure_drop_3h_hpa",
]

HAZARD_CATEGORIES = (
    "heavy_rainfall_flood",
    "cyclone_storm",
    "heatwave",
    "severe_wind",
)


def extract_hazard_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build deterministic feature matrix without fabricating missing measurements (median-imputed only at train/infer)."""
    work = df.sort_values("timestamp_utc").copy()
    work["precip_3h_mm"] = work["precipitation_mm"].fillna(0.0).rolling(3, min_periods=1).sum()
    work["pressure_drop_3h_hpa"] = (work["pressure_hpa"].shift(3) - work["pressure_hpa"]).fillna(0.0)
    cols = []
    for col in HAZARD_FEATURE_NAMES:
        s = pd.to_numeric(work[col], errors="coerce") if col in work.columns else pd.Series(np.nan, index=work.index)
        cols.append(s.to_numpy(dtype=np.float64))
    return np.column_stack(cols)


class Member3HazardClassifier:
    """
    Lightweight per-hazard RandomForest ensemble trained on proxy pseudo-labels.

    Explicitly tracks train-only medians, class-imbalance weighting (balanced),
    and proxy-supervision caveats.
    """

    def __init__(self, feature_names: list[str] | None = None, random_state: int = 42) -> None:
        self.feature_names = list(feature_names or HAZARD_FEATURE_NAMES)
        self.random_state = random_state
        self.medians: np.ndarray | None = None
        self.models: dict[str, RandomForestClassifier] = {}

    def _impute(self, X: np.ndarray) -> np.ndarray:
        assert self.medians is not None
        out = X.copy()
        for j in range(out.shape[1]):
            mask = ~np.isfinite(out[:, j])
            if mask.any():
                out[mask, j] = self.medians[j]
        return out

    def fit_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train_dict: dict[str, np.ndarray],
        X_val: np.ndarray,
        y_val_dict: dict[str, np.ndarray],
        X_test: np.ndarray,
        y_test_dict: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        self.medians = np.nanmedian(X_train, axis=0)
        self.medians = np.where(np.isfinite(self.medians), self.medians, 0.0)

        X_tr = self._impute(X_train)
        X_va = self._impute(X_val)
        X_te = self._impute(X_test)

        per_hazard_metrics: dict[str, Any] = {}
        for cat in HAZARD_CATEGORIES:
            y_tr = y_train_dict[cat].astype(int)
            y_va = y_val_dict[cat].astype(int)
            y_te = y_test_dict[cat].astype(int)

            clf = RandomForestClassifier(
                n_estimators=60,
                max_depth=8,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=1,
            )
            clf.fit(X_tr, y_tr)
            self.models[cat] = clf

            val_pred = clf.predict(X_va)
            test_pred = clf.predict(X_te)

            p_va, r_va, f1_va, _ = precision_recall_fscore_support(y_va, val_pred, average="binary", zero_division=0)
            p_te, r_te, f1_te, _ = precision_recall_fscore_support(y_te, test_pred, average="binary", zero_division=0)
            cm_te = confusion_matrix(y_te, test_pred, labels=[0, 1]).tolist()
            report_te = classification_report(y_te, test_pred, labels=[0, 1], target_names=["low", "elevated"], output_dict=True, zero_division=0)

            per_hazard_metrics[cat] = {
                "train_positive_count": int(y_tr.sum()),
                "val_positive_count": int(y_va.sum()),
                "test_positive_count": int(y_te.sum()),
                "validation_proxy": {
                    "precision": round(float(p_va), 4),
                    "recall": round(float(r_va), 4),
                    "f1": round(float(f1_va), 4),
                },
                "held_out_test_proxy": {
                    "precision": round(float(p_te), 4),
                    "recall": round(float(r_te), 4),
                    "f1": round(float(f1_te), 4),
                    "confusion_matrix": {"labels": ["low", "elevated"], "matrix": cm_te},
                    "per_class": {
                        k: {
                            "precision": round(float(v["precision"]), 4),
                            "recall": round(float(v["recall"]), 4),
                            "f1": round(float(v["f1-score"]), 4),
                            "support": int(v["support"]),
                        }
                        for k, v in report_te.items()
                        if k in ("low", "elevated")
                    },
                },
            }

        return per_hazard_metrics

    def predict_frame(self, df: pd.DataFrame) -> dict[str, Any]:
        """Predict elevated-risk probabilities for the latest weather state in df."""
        X = extract_hazard_feature_matrix(df)
        X_imp = self._impute(X)
        latest = X_imp[-1:]
        predictions: dict[str, Any] = {}
        for cat, clf in self.models.items():
            proba_arr = clf.predict_proba(latest)[0]
            classes = list(clf.classes_)
            elevated_prob = float(proba_arr[classes.index(1)]) if 1 in classes else 0.0
            predictions[cat] = {
                "elevated_risk_probability": round(elevated_prob, 4),
                "predicted_class": "elevated" if elevated_prob >= 0.5 else "low",
            }
        return predictions


def save_hazard_classifier_artifact(
    model: Member3HazardClassifier,
    metadata: dict[str, Any],
    artifact_dir: Path = DEFAULT_ML_ARTIFACT_DIR,
    stem: str = HAZARD_CLASSIFIER_STEM,
) -> tuple[Path, Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / f"{stem}.joblib"
    meta_path = artifact_dir / f"{stem}.meta.json"
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_hazard_classifier_artifact(
    artifact_dir: Path = DEFAULT_ML_ARTIFACT_DIR,
    stem: str = HAZARD_CLASSIFIER_STEM,
) -> tuple[Member3HazardClassifier, dict[str, Any]] | None:
    model_path = artifact_dir / f"{stem}.joblib"
    meta_path = artifact_dir / f"{stem}.meta.json"
    if not model_path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("trained", False):
        return None
    model: Member3HazardClassifier = joblib.load(model_path)
    return model, meta
