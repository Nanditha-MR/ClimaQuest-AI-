"""Time-series feature engineering, rolling statistics, and historical baselines."""

from typing import Any

import numpy as np
import pandas as pd


CORE_VARIABLES = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_kmh",
    "wind_gusts_kmh",
    "pressure_hpa",
]


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert normalized weather dicts into a chronologically sorted Pandas DataFrame."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"]).reset_index(drop=True)
    for col in CORE_VARIABLES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def compute_variable_stats(series: pd.Series) -> dict[str, float | int | None]:
    """Compute descriptive statistics and percentiles while preserving missing awareness."""
    valid = series.dropna()
    if valid.empty:
        return {
            "count": 0,
            "missing": int(len(series)),
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "median": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": int(len(valid)),
        "missing": int(series.isna().sum()),
        "mean": round(float(valid.mean()), 3),
        "std": round(float(valid.std(ddof=0)), 3),
        "min": round(float(valid.min()), 3),
        "p10": round(float(np.percentile(valid, 10)), 3),
        "median": round(float(np.percentile(valid, 50)), 3),
        "p90": round(float(np.percentile(valid, 90)), 3),
        "p95": round(float(np.percentile(valid, 95)), 3),
        "p99": round(float(np.percentile(valid, 99)), 3),
        "max": round(float(valid.max()), 3),
    }


def engineer_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling averages, cumulative rainfall, and hourly rates of change."""
    if df.empty:
        return df
    out = df.copy()

    if "temperature_c" in out.columns:
        out["temp_roll_24h_mean"] = out["temperature_c"].rolling(window=24, min_periods=1).mean()
        out["temp_rate_1h"] = out["temperature_c"].diff()

    if "precipitation_mm" in out.columns:
        out["precip_roll_3h_sum"] = out["precipitation_mm"].rolling(window=3, min_periods=1).sum()
        out["precip_roll_24h_sum"] = out["precipitation_mm"].rolling(window=24, min_periods=1).sum()

    if "pressure_hpa" in out.columns:
        out["pressure_drop_3h"] = out["pressure_hpa"].shift(3) - out["pressure_hpa"]
        out["pressure_rate_1h"] = out["pressure_hpa"].diff()

    if "wind_speed_kmh" in out.columns:
        out["wind_roll_6h_mean"] = out["wind_speed_kmh"].rolling(window=6, min_periods=1).mean()

    return out


def compute_seasonal_patterns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate monthly/seasonal climatological statistics from historical records."""
    if df.empty:
        return []
    work = df.copy()
    work["month"] = work["timestamp_utc"].dt.month
    patterns = []
    for month, grp in work.groupby("month"):
        patterns.append(
            {
                "month": int(month),
                "sample_count": int(len(grp)),
                "temperature_c": compute_variable_stats(grp["temperature_c"])
                if "temperature_c" in grp
                else None,
                "precipitation_mm": compute_variable_stats(grp["precipitation_mm"])
                if "precipitation_mm" in grp
                else None,
                "wind_speed_kmh": compute_variable_stats(grp["wind_speed_kmh"])
                if "wind_speed_kmh" in grp
                else None,
                "total_precipitation_mm": round(float(grp["precipitation_mm"].dropna().sum()), 3)
                if "precipitation_mm" in grp
                else None,
            }
        )
    return patterns
