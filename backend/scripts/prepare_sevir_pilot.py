"""Prepare a curated, event-grouped SEVIR pilot dataset (never downloads the full 1 TB archive).

Official Dataset:
    Veillette, M., Samsi, S., & Mattioli, C. (2020). SEVIR: A Storm Event Imagery Dataset for
    Deep Learning Applications in Radar and Satellite Meteorology. NeurIPS 2020.

Supervision Note:
    SEVIR does not ship human-drawn storm segmentation boundaries. This script derives
    explicitly labelled radar-VIL proxy masks (VIP Level 3 threshold >= 74, downsampled 384->192).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.cv.dataset import (
    DEFAULT_VIL_PROXY_THRESHOLD,
    SEVIR_CATALOG_URL,
    SEVIR_CITATION,
    derive_vil_proxy_mask,
    filter_aligned_sevir_events,
    read_sevir_event_h5,
    split_sevir_events,
)
from app.cv.preprocessing import normalize_sevir_ir_pair

SEVIR_HTTPS_BASE = "https://sevir.s3.amazonaws.com/data"


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def select_curated_events(
    aligned_df: pd.DataFrame,
    max_storm_events: int = 20,
    max_random_events: int = 10,
) -> pd.DataFrame:
    """Select a bounded pilot subset of S (storm) and R (random) events sorted chronologically."""
    unique = (
        aligned_df.sort_values("time_utc")
        .drop_duplicates(subset=["id"])[["id", "time_utc"]]
        .copy()
    )
    unique["event_class"] = unique["id"].astype(str).str[0]
    storm_ids = unique[unique["event_class"] == "S"].head(max_storm_events)["id"].tolist()
    random_ids = unique[unique["event_class"] == "R"].head(max_random_events)["id"].tolist()
    selected_ids = set(storm_ids + random_ids)
    return aligned_df[aligned_df["id"].isin(selected_ids)].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare curated SEVIR pilot metadata and splits.")
    parser.add_argument("--output-dir", type=Path, default=BACKEND_ROOT / "data" / "sevir_pilot")
    parser.add_argument("--catalog", type=Path, default=None, help="Optional local CATALOG.csv path.")
    parser.add_argument("--max-storm-events", type=int, default=20)
    parser.add_argument("--max-random-events", type=int, default=10)
    parser.add_argument("--vil-threshold", type=int, default=DEFAULT_VIL_PROXY_THRESHOLD)
    parser.add_argument("--frame-stride", type=int, default=6, help="Subsample frames per event (49 total).")
    parser.add_argument("--download-h5", action="store_true", help="Download selected HDF5 files and extract NPZ.")
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog_path = args.catalog or (output_dir / "CATALOG.csv")
    if not catalog_path.exists():
        download_file(SEVIR_CATALOG_URL, catalog_path)

    catalog_df = pd.read_csv(catalog_path, low_memory=False)
    aligned_df = filter_aligned_sevir_events(catalog_df, required_modalities=("ir069", "ir107", "vil"))
    curated_df = select_curated_events(
        aligned_df,
        max_storm_events=args.max_storm_events,
        max_random_events=args.max_random_events,
    )
    splits = split_sevir_events(curated_df, train_ratio=0.70, val_ratio=0.15)

    splits_payload = {
        "dataset": "SEVIR Pilot Subset",
        "citation": SEVIR_CITATION,
        "catalog_url": SEVIR_CATALOG_URL,
        "supervision_type": "radar_vil_proxy_mask",
        "supervision_disclaimer": (
            "SEVIR does not provide human-drawn storm boundaries. Masks are derived from "
            f"NEXRAD VIL >= {args.vil_threshold} (VIP level 3 proxy), not manual ground truth."
        ),
        "split_policy": "chronological_event_grouped_70_15_15_stratified_by_S_and_R",
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    splits_path = output_dir / "splits.json"
    splits_path.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
    curated_df.to_csv(output_dir / "curated_catalog.csv", index=False)
    print(f"Saved event-grouped splits to {splits_path}: {splits_payload['counts']}")

    if not args.download_h5:
        print("Metadata and splits prepared. Pass --download-h5 to fetch selected HDF5 files and extract NPZ.")
        return

    raw_dir = output_dir / "raw"
    proc_dir = output_dir / "processed"
    id_to_split = {eid: split_name for split_name, ids in splits.items() for eid in ids}

    for eid, grp in curated_df.groupby("id"):
        split_name = id_to_split[str(eid)]
        rows = {row["img_type"]: row for _, row in grp.iterrows()}
        if not {"ir069", "ir107", "vil"}.issubset(rows):
            continue
        paths: dict[str, Path] = {}
        for mod in ("ir069", "ir107", "vil"):
            rel_file = str(rows[mod]["file_name"]).lstrip("/")
            paths[mod] = download_file(f"{SEVIR_HTTPS_BASE}/{rel_file}", raw_dir / rel_file)

        ir069_seq = read_sevir_event_h5(paths["ir069"], "ir069", int(rows["ir069"]["file_index"]))
        ir107_seq = read_sevir_event_h5(paths["ir107"], "ir107", int(rows["ir107"]["file_index"]))
        vil_seq = read_sevir_event_h5(paths["vil"], "vil", int(rows["vil"]["file_index"]))

        split_out = proc_dir / split_name
        split_out.mkdir(parents=True, exist_ok=True)
        for t in range(0, min(ir069_seq.shape[-1], ir107_seq.shape[-1], vil_seq.shape[-1]), args.frame_stride):
            x = normalize_sevir_ir_pair(ir069_seq[:, :, t], ir107_seq[:, :, t])
            y = derive_vil_proxy_mask(vil_seq[:, :, t], threshold=args.vil_threshold)
            np.savez_compressed(split_out / f"{eid}_f{t:02d}.npz", x=x, y=y)
    print(f"Extracted curated pilot NPZ frames to {proc_dir}")


if __name__ == "__main__":
    main()
