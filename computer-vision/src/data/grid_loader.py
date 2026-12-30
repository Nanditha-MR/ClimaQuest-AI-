"""
ClimaQuest AI — Data Module: Grid & Satellite Loader
Standardizes reading and calibration of weather radar, precipitation (GPM IMERG),
NetCDF, GeoTIFF, and satellite IR fields into uniform float32 physical arrays.
"""

import os
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import cv2


class MeteorologicalGridLoader:
    """
    Loads and calibrates meteorological 2D raster grids from numpy files,
    8-bit/16-bit images, NetCDF files, or GeoTIFF rasters.
    Converts raw radiometric pixels into physical units (dBZ, mm/h, or Kelvin).
    """

    @staticmethod
    def load_numpy(filepath: str) -> np.ndarray:
        """Loads a 2D numpy array (.npy) containing calibrated physical values."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        data = np.load(filepath)
        if data.ndim == 3:
            data = data[0]  # Take first channel/time slice
        return np.nan_to_num(data, nan=0.0).astype(np.float32)

    @staticmethod
    def load_image_as_grid(
        image_path: str,
        val_min: float = 0.0,
        val_max: float = 75.0,
        invert: bool = False,
    ) -> np.ndarray:
        """
        Loads an 8-bit or 16-bit satellite/radar image and scales it linearly
        into physical units [val_min, val_max].

        For Satellite IR (e.g. Brightness Temperature):
        Cold cloud tops have low digital counts in raw IR or inverted scales.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to decode image: {image_path}")

        # Convert multi-channel images (RGB / RGBA) to single grayscale band
        if img.ndim == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if img.dtype == np.uint16:
            scale_max = 65535.0
        elif img.dtype == np.uint8:
            scale_max = 255.0
        else:
            max_val = float(np.max(img))
            scale_max = max_val if max_val > 0 else 1.0

        norm = np.clip(img.astype(np.float32) / scale_max, 0.0, 1.0)
        if invert:
            norm = 1.0 - norm

        physical_grid = val_min + norm * (val_max - val_min)
        return physical_grid.astype(np.float32)

    @staticmethod
    def load_netcdf(
        filepath: str,
        variable_name: Optional[str] = None,
        time_index: int = 0,
    ) -> Dict[str, Any]:
        """
        Loads a 2D meteorological field and bounding coordinates from a NetCDF file.
        Uses xarray if available, falling back to scipy.io.netcdf_file for NetCDF-3.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"NetCDF file not found: {filepath}")

        try:
            import xarray as xr  # type: ignore

            with xr.open_dataset(filepath) as ds:
                var = variable_name
                if var is None:
                    candidates = [
                        v for v in ds.data_vars if ds[v].ndim >= 2
                    ]
                    if not candidates:
                        raise ValueError(f"No 2D/3D data variables found in {filepath}")
                    var = candidates[0]

                da = ds[var]
                if da.ndim >= 3:
                    da = da.isel({da.dims[0]: time_index})

                grid = np.nan_to_num(da.values, nan=0.0).astype(np.float32)
                bounds = MeteorologicalGridLoader._extract_bounds_from_coords(ds.coords)
                unit = str(da.attrs.get("units", "unknown"))
                return {
                    "grid": grid,
                    "bounds": bounds,
                    "unit": unit,
                    "variable": var,
                }
        except ImportError:
            from scipy.io import netcdf_file

            with netcdf_file(filepath, "r", mmap=False) as nc:
                var = variable_name
                if var is None:
                    candidates = [
                        name for name, v in nc.variables.items()
                        if len(v.dimensions) >= 2 and name not in ("lat", "latitude", "lon", "longitude")
                    ]
                    if not candidates:
                        raise ValueError(f"No 2D/3D data variables found in {filepath}")
                    var = candidates[0]

                raw_var = nc.variables[var]
                arr = np.array(raw_var[:], dtype=np.float32)
                if arr.ndim >= 3:
                    arr = arr[time_index]
                grid = np.nan_to_num(arr, nan=0.0).astype(np.float32)

                bounds = None
                lat_key = next((k for k in ("lat", "latitude") if k in nc.variables), None)
                lon_key = next((k for k in ("lon", "longitude") if k in nc.variables), None)
                if lat_key and lon_key:
                    lats = np.array(nc.variables[lat_key][:], dtype=np.float32)
                    lons = np.array(nc.variables[lon_key][:], dtype=np.float32)
                    bounds = {
                        "lon_min": float(np.min(lons)),
                        "lon_max": float(np.max(lons)),
                        "lat_min": float(np.min(lats)),
                        "lat_max": float(np.max(lats)),
                    }

                unit_raw = getattr(raw_var, "units", b"unknown")
                unit = unit_raw.decode("utf-8", errors="ignore") if isinstance(unit_raw, bytes) else str(unit_raw)
                return {
                    "grid": grid,
                    "bounds": bounds,
                    "unit": unit,
                    "variable": var,
                }

    @staticmethod
    def load_netcdf_sequence(
        filepath: str,
        precip_var: str = "precipitation_rate",
        ir_var: Optional[str] = "ir_brightness_temp",
        convert_mmhr_to_dbz: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Loads a full multi-timestep NetCDF sequence (e.g., precipitation + satellite IR)
        formatted directly for `VisualWeatherIntelligencePipeline.process_sequence()`.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"NetCDF file not found: {filepath}")

        from scipy.io import netcdf_file

        with netcdf_file(filepath, "r", mmap=False) as nc:
            if precip_var not in nc.variables:
                candidates = [
                    name for name, v in nc.variables.items()
                    if len(v.dimensions) >= 2 and name not in ("time", "lat", "latitude", "lon", "longitude")
                ]
                if not candidates:
                    raise ValueError(f"No gridded variable found in {filepath}")
                precip_var = candidates[0]

            precip_arr = np.nan_to_num(np.array(nc.variables[precip_var][:], dtype=np.float32), nan=0.0)
            if precip_arr.ndim == 2:
                precip_arr = precip_arr[np.newaxis, ...]

            ir_arr = None
            if ir_var and ir_var in nc.variables:
                ir_arr = np.nan_to_num(np.array(nc.variables[ir_var][:], dtype=np.float32), nan=295.0)
                if ir_arr.ndim == 2:
                    ir_arr = ir_arr[np.newaxis, ...]

            bounds = None
            lat_key = next((k for k in ("lat", "latitude") if k in nc.variables), None)
            lon_key = next((k for k in ("lon", "longitude") if k in nc.variables), None)
            if lat_key and lon_key:
                lats = np.array(nc.variables[lat_key][:], dtype=np.float32)
                lons = np.array(nc.variables[lon_key][:], dtype=np.float32)
                bounds = {
                    "lon_min": float(np.min(lons)),
                    "lon_max": float(np.max(lons)),
                    "lat_min": float(np.min(lats)),
                    "lat_max": float(np.max(lats)),
                }

            times = np.array(nc.variables["time"][:], dtype=np.float32) if "time" in nc.variables else np.arange(precip_arr.shape[0])

        frames: List[Dict[str, Any]] = []
        for idx in range(precip_arr.shape[0]):
            raw_rain = precip_arr[idx]
            if convert_mmhr_to_dbz:
                # Marshall-Palmer Z = 200 * R^1.6 => dBZ = 10 * log10(Z)
                z_val = 200.0 * np.power(np.maximum(raw_rain, 1e-4), 1.6)
                grid_dbz = np.where(raw_rain > 0.05, 10.0 * np.log10(z_val), 0.0)
                grid = np.clip(grid_dbz, 0.0, 75.0).astype(np.float32)
            else:
                grid = raw_rain

            frames.append({
                "frame_idx": idx,
                "timestamp": f"T+{float(times[idx]):.1f}h",
                "grid": grid,
                "ir_grid": ir_arr[idx] if ir_arr is not None else None,
                "precip_mmhr": raw_rain,
                "bounds": bounds,
                "unit": "dBZ" if convert_mmhr_to_dbz else "mm/hr",
            })

        return frames

    @staticmethod
    def load_geotiff(
        filepath: str,
        band: int = 1,
        val_min: float = 0.0,
        val_max: float = 75.0,
    ) -> Dict[str, Any]:
        """
        Loads a GeoTIFF raster using rasterio if installed, extracting geographic bounds.
        Falls back to standard image scaling if rasterio is unavailable.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"GeoTIFF file not found: {filepath}")

        try:
            import rasterio  # type: ignore

            with rasterio.open(filepath) as src:
                arr = src.read(band).astype(np.float32)
                if src.nodata is not None:
                    arr = np.where(arr == src.nodata, 0.0, arr)
                arr = np.nan_to_num(arr, nan=0.0).astype(np.float32)
                b = src.bounds
                bounds = {
                    "lon_min": float(b.left),
                    "lon_max": float(b.right),
                    "lat_min": float(b.bottom),
                    "lat_max": float(b.top),
                }
                return {
                    "grid": arr,
                    "bounds": bounds,
                    "unit": "calibrated",
                    "crs": str(src.crs),
                }
        except ImportError:
            grid = MeteorologicalGridLoader.load_image_as_grid(
                filepath, val_min=val_min, val_max=val_max
            )
            return {
                "grid": grid,
                "bounds": None,
                "unit": "scaled",
                "crs": None,
            }

    @staticmethod
    def load_auto(filepath: str) -> Dict[str, Any]:
        """Automatically selects the appropriate loader from file extension."""
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".npy":
            return {"grid": MeteorologicalGridLoader.load_numpy(filepath), "bounds": None, "unit": "native"}
        if ext in (".nc", ".nc4"):
            return MeteorologicalGridLoader.load_netcdf(filepath)
        if ext in (".tif", ".tiff"):
            return MeteorologicalGridLoader.load_geotiff(filepath)
        return {
            "grid": MeteorologicalGridLoader.load_image_as_grid(filepath, val_min=0.0, val_max=75.0),
            "bounds": None,
            "unit": "dBZ_scaled",
        }

    @staticmethod
    def _extract_bounds_from_coords(coords: Any) -> Optional[Dict[str, float]]:
        """Helper to extract lon/lat bounds from xarray coordinates."""
        lat_key = next((k for k in ("lat", "latitude") if k in coords), None)
        lon_key = next((k for k in ("lon", "longitude") if k in coords), None)
        if lat_key and lon_key:
            lats = np.asarray(coords[lat_key].values, dtype=np.float32)
            lons = np.asarray(coords[lon_key].values, dtype=np.float32)
            return {
                "lon_min": float(np.min(lons)),
                "lon_max": float(np.max(lons)),
                "lat_min": float(np.min(lats)),
                "lat_max": float(np.max(lats)),
            }
        return None

    @staticmethod
    def pixel_to_latlon(
        px: float, py: float, height: int, width: int, bounds: Dict[str, float]
    ) -> Tuple[float, float]:
        """
        Transforms pixel space (x, y) into geographic longitude and latitude.
        Assumes standard equirectangular projection over regional bounding box.
        """
        lon = bounds["lon_min"] + (px / max(1, width - 1)) * (bounds["lon_max"] - bounds["lon_min"])
        # Pixel y=0 is typically top (lat_max), y=height-1 is bottom (lat_min)
        lat = bounds["lat_max"] - (py / max(1, height - 1)) * (bounds["lat_max"] - bounds["lat_min"])
        return lon, lat
