"""SEVIR catalog parsing, event-grouped chronological splitting, HDF5 reading, and VIL proxy masks."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEVIR_CITATION = (
    "Veillette, M., Samsi, S., & Mattioli, C. (2020). SEVIR: A Storm Event Imagery Dataset for "
    "Deep Learning Applications in Radar and Satellite Meteorology. NeurIPS 2020."
)
SEVIR_CATALOG_URL = "https://sevir.s3.amazonaws.com/CATALOG.csv"
SEVIR_S3_BUCKET = "s3://sevir"

# SEVIR VIL is stored as uint8 [0..255]; 74 corresponds to NWS VIP level 3 (~3.5 kg/m^2)
DEFAULT_VIL_PROXY_THRESHOLD = 74


def filter_aligned_sevir_events(
    catalog_df: pd.DataFrame,
    required_modalities: tuple[str, ...] = ("ir069", "ir107", "vil"),
) -> pd.DataFrame:
    """Return event metadata rows for events having all required SEVIR modalities."""
    if catalog_df.empty:
        return pd.DataFrame()
    has_mods = catalog_df[catalog_df["img_type"].isin(required_modalities)]
    counts = has_mods.groupby("id")["img_type"].nunique()
    valid_ids = counts[counts == len(required_modalities)].index
    filtered = has_mods[has_mods["id"].isin(valid_ids)].copy()
    filtered["time_utc"] = pd.to_datetime(filtered["time_utc"], utc=True)
    return filtered


def split_sevir_events(
    events_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, list[str]]:
    """
    Chronological, event-grouped 70/15/15 split stratified by S (storm) and R (random) events.

    Every frame belonging to one event_id stays in exactly one split (zero adjacent-frame leakage).
    """
    unique_events = (
        events_df.sort_values("time_utc")
        .drop_duplicates(subset=["id"])[["id", "time_utc"]]
        .reset_index(drop=True)
    )
    if unique_events.empty:
        return {"train": [], "val": [], "test": []}

    unique_events["event_class"] = unique_events["id"].astype(str).str[0]
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    for _, grp in unique_events.groupby("event_class", sort=True):
        grp_sorted = grp.sort_values("time_utc").reset_index(drop=True)
        n = len(grp_sorted)
        t_end = int(n * train_ratio)
        v_end = t_end + int(n * val_ratio)
        splits["train"].extend(grp_sorted.iloc[:t_end]["id"].astype(str).tolist())
        splits["val"].extend(grp_sorted.iloc[t_end:v_end]["id"].astype(str).tolist())
        splits["test"].extend(grp_sorted.iloc[v_end:]["id"].astype(str).tolist())

    return splits


def derive_vil_proxy_mask(
    vil_frame: np.ndarray,
    threshold: int = DEFAULT_VIL_PROXY_THRESHOLD,
    target_shape: tuple[int, int] = (192, 192),
) -> np.ndarray:
    """
    Derive a binary storm-region proxy mask from SEVIR NEXRAD VIL (384x384 -> 192x192).

    Note: SEVIR does not ship human-drawn storm boundaries; this is a radar-derived proxy mask.
    """
    vil = np.asarray(vil_frame, dtype=np.float32)
    if vil.shape == (384, 384) and target_shape == (192, 192):
        # 2x2 block max-pooling preserves peak convective cores when downsampling 1km -> 2km
        vil = vil.reshape(192, 2, 192, 2).max(axis=(1, 3))
    elif vil.shape != target_shape:
        raise ValueError(f"Unsupported VIL shape {vil.shape}; expected (384, 384) or {target_shape}.")
    return (vil >= float(threshold)).astype(np.float32)


def read_sevir_event_h5(
    file_path: Path,
    dataset_key: str,
    file_index: int,
) -> np.ndarray:
    """Read a single (H, W, T) SEVIR event tensor from an HDF5 file (requires h5py)."""
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise RuntimeError("h5py is required to read raw SEVIR HDF5 files.") from exc

    with h5py.File(file_path, "r") as hf:
        return np.asarray(hf[dataset_key][file_index])
