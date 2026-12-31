"""Safe CV model artifact persistence, loading, and honest status reporting."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.cv.model import NumpyCompactStormUNet

DEFAULT_CV_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "cv"
DEFAULT_CV_STEM = "storm_unet_cpu"


def _safe_path(base_dir: Path, filename: str) -> Path:
    safe_dir = base_dir.resolve()
    candidate = (safe_dir / filename).resolve()
    if safe_dir not in candidate.parents and candidate != safe_dir:
        raise ValueError("Unsafe CV artifact path outside designated directory.")
    return candidate


def save_cv_numpy_artifact(
    weights: dict[str, np.ndarray],
    metadata: dict[str, Any],
    artifact_dir: Path = DEFAULT_CV_ARTIFACT_DIR,
    stem: str = DEFAULT_CV_STEM,
) -> tuple[Path, Path]:
    """Save exported CPU NumPy weights (.npz) and JSON metadata sidecar."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    weights_path = _safe_path(artifact_dir, f"{stem}.npz")
    meta_path = _safe_path(artifact_dir, f"{stem}.meta.json")
    np.savez_compressed(weights_path, **weights)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return weights_path, meta_path


def load_cv_artifact(
    artifact_dir: Path = DEFAULT_CV_ARTIFACT_DIR,
    stem: str = DEFAULT_CV_STEM,
) -> tuple[NumpyCompactStormUNet, dict[str, Any]] | None:
    """Load verified CPU CV weights and metadata if both exist; otherwise return None."""
    candidates = [
        (_safe_path(artifact_dir, f"{stem}.npz"), _safe_path(artifact_dir, f"{stem}.meta.json")),
        (_safe_path(artifact_dir, "sevir_storm_unet.npz"), _safe_path(artifact_dir, "sevir_storm_unet.json")),
    ]
    weights_path = meta_path = None
    for w_cand, m_cand in candidates:
        if w_cand.exists() and m_cand.exists():
            weights_path, meta_path = w_cand, m_cand
            break
    if weights_path is None or meta_path is None:
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("model_trained", False):
        return None
    with np.load(weights_path, allow_pickle=False) as archive:
        weights = {k: archive[k] for k in archive.files}
    return NumpyCompactStormUNet(weights), meta


def get_cv_model_status(
    artifact_dir: Path = DEFAULT_CV_ARTIFACT_DIR,
    stem: str = DEFAULT_CV_STEM,
) -> dict[str, Any]:
    """Report honest CV model availability, training status, and evaluation metrics."""
    loaded = load_cv_artifact(artifact_dir=artifact_dir, stem=stem)
    if loaded is None:
        return {
            "model_available": False,
            "model_trained": False,
            "artifact_version": None,
            "training_dataset": "SEVIR (curated ir069 + ir107 + vil proxy masks) — not yet supplied",
            "input_channels": ["ir069", "ir107"],
            "input_dimensions": [192, 192, 2],
            "evaluation_metrics": None,
            "inference_device": "cpu",
            "georeferencing_supported": True,
            "status_note": (
                "No trained CV artifact found in backend/artifacts/cv/. "
                "Train via notebooks/train_sevir_storm_unet_colab.ipynb on Google Colab GPU and export CPU weights."
            ),
        }

    _, meta = loaded
    return {
        "model_available": True,
        "model_trained": bool(meta.get("model_trained", False)),
        "artifact_version": meta.get("artifact_version"),
        "training_dataset": meta.get("training_dataset"),
        "input_channels": meta.get("input_channels", ["ir069", "ir107"]),
        "input_dimensions": meta.get("input_dimensions", [192, 192, 2]),
        "selected_threshold": meta.get("selected_threshold"),
        "evaluation_metrics": meta.get("evaluation_metrics"),
        "inference_device": "cpu",
        "georeferencing_supported": True,
        "supervision_note": meta.get(
            "supervision_note",
            "Trained on radar-VIL-derived proxy masks (not human-annotated storm boundaries).",
        ),
    }
