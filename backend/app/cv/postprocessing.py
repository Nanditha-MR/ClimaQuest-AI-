"""Mask thresholding, connected-region extraction, contours, and optional GeoJSON conversion."""

from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, label

from app.utils.geo import haversine_km


def extract_storm_regions(
    prob_mask: np.ndarray,
    threshold: float = 0.5,
    min_region_pixels: int = 9,
    geo_bounds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Threshold probability mask, extract connected regions and boundary contours,
    and convert to GeoJSON Polygon(s) ONLY when valid geographic bounds are provided.
    """
    probs = np.asarray(prob_mask, dtype=np.float32)
    h, w = probs.shape
    binary = probs >= float(threshold)
    labeled, num_features = label(binary)

    regions: list[dict[str, Any]] = []
    geojson_polygons: list[list[list[list[float]]]] = []

    has_geo = geo_bounds is not None and all(
        k in geo_bounds for k in ("min_lat", "min_lon", "max_lat", "max_lon")
    )

    sqkm_per_pixel: float | None = None
    if has_geo:
        assert geo_bounds is not None
        lat_mid = (geo_bounds["min_lat"] + geo_bounds["max_lat"]) / 2.0
        lon_mid = (geo_bounds["min_lon"] + geo_bounds["max_lon"]) / 2.0
        height_km = haversine_km(geo_bounds["min_lat"], lon_mid, geo_bounds["max_lat"], lon_mid)
        width_km = haversine_km(lat_mid, geo_bounds["min_lon"], lat_mid, geo_bounds["max_lon"])
        sqkm_per_pixel = (height_km * width_km) / float(h * w)

    for region_id in range(1, num_features + 1):
        mask = labeled == region_id
        pixel_count = int(np.sum(mask))
        if pixel_count < min_region_pixels:
            continue

        ys, xs = np.where(mask)
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
        mean_prob = float(np.mean(probs[mask]))
        max_prob = float(np.max(probs[mask]))

        # Extract ordered boundary contour points via morphological perimeter + angle sort around centroid
        eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
        boundary = mask & (~eroded)
        by, bx = np.where(boundary)
        if len(by) >= 3:
            angles = np.arctan2(by - cy, bx - cx)
            order = np.argsort(angles)
            step = max(1, len(order) // 48)
            sel = order[::step]
            pixel_contour = [[int(bx[i]), int(by[i])] for i in sel]
            pixel_contour.append(pixel_contour[0])
        else:
            min_y, max_y, min_x, max_x = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            pixel_contour = [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y], [min_x, min_y]]

        region_entry: dict[str, Any] = {
            "region_id": region_id,
            "pixel_count": pixel_count,
            "centroid_px": [round(cx, 2), round(cy, 2)],
            "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "mean_probability": round(mean_prob, 4),
            "max_probability": round(max_prob, 4),
            "pixel_contour": pixel_contour,
        }

        if has_geo and geo_bounds is not None and sqkm_per_pixel is not None:
            lat_span = geo_bounds["max_lat"] - geo_bounds["min_lat"]
            lon_span = geo_bounds["max_lon"] - geo_bounds["min_lon"]
            c_lat = geo_bounds["max_lat"] - (cy / float(h)) * lat_span
            c_lon = geo_bounds["min_lon"] + (cx / float(w)) * lon_span
            geo_ring = [
                [
                    round(geo_bounds["min_lon"] + (px / float(w)) * lon_span, 5),
                    round(geo_bounds["max_lat"] - (py / float(h)) * lat_span, 5),
                ]
                for px, py in pixel_contour
            ]
            geojson_polygons.append([geo_ring])
            region_entry["centroid_lat"] = round(c_lat, 5)
            region_entry["centroid_lon"] = round(c_lon, 5)
            region_entry["area_sqkm"] = round(pixel_count * sqkm_per_pixel, 2)

        regions.append(region_entry)

    geojson: dict[str, Any] | None = None
    if has_geo and geojson_polygons:
        if len(geojson_polygons) == 1:
            geojson = {"type": "Polygon", "coordinates": geojson_polygons[0]}
        else:
            geojson = {"type": "MultiPolygon", "coordinates": geojson_polygons}

    total_storm_pixels = sum(r["pixel_count"] for r in regions)
    total_area_sqkm = (
        round(sum(r.get("area_sqkm", 0.0) for r in regions), 2) if (has_geo and regions) else None
    )

    return {
        "storm_detected": len(regions) > 0,
        "region_count": len(regions),
        "total_storm_pixels": total_storm_pixels,
        "coverage_ratio": round(total_storm_pixels / float(h * w), 4),
        "georeferenced": has_geo,
        "total_area_sqkm": total_area_sqkm,
        "region_geojson": geojson,
        "regions": regions,
    }
