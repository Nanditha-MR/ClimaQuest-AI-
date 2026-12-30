"""
ClimaQuest AI — Data Module: Real-Format NetCDF Dataset Builder & Online Fetcher
Creates CF-compliant multi-variable NetCDF-3 datasets (precipitation + satellite IR)
and provides utilities to fetch public gridded meteorological data when online.
"""

import os
import json
import urllib.request
from typing import Dict, Any, Optional, List
import numpy as np
import cv2
from scipy.io import netcdf_file

from .cyclone_michaung import CycloneMichaungCaseStudy


class MultiSensorNetCDFBuilder:
    """
    Generates CF-compliant multi-variable NetCDF-3 files containing:
      - precipitation_rate (mm/hr)
      - ir_brightness_temp (Kelvin, e.g., simulated INSAT-3D TIR-1)
      - non-precipitating warm cirrus decoy clouds (to test cloud-vs-storm rejection)
    """

    @staticmethod
    def build_bay_of_bengal_sample(output_path: str, num_frames: int = 6) -> str:
        """
        Builds a multi-timestep NetCDF-3 file in `output_path` and returns the path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sim = CycloneMichaungCaseStudy(height=400, width=400, seed=2024)
        raw_frames = sim.generate_sequence(num_frames=num_frames)

        # Convert dBZ reflectivity Z to Marshall-Palmer rain rate R (mm/hr):
        # Z = 200 * R^1.6 => R = (10^(dBZ/10) / 200)^(1/1.6)
        precip_stack = np.zeros((num_frames, 160, 160), dtype=np.float32)
        ir_stack = np.zeros((num_frames, 160, 160), dtype=np.float32)

        y_coords = np.arange(160)
        x_coords = np.arange(160)
        X, Y = np.meshgrid(x_coords, y_coords)

        for t, frame in enumerate(raw_frames):
            # Downsample full 400x400 cyclone domain to 160x160 so eyewall stays in bounds
            dbz = cv2.resize(frame["grid"], (160, 160), interpolation=cv2.INTER_AREA)
            # Convert dBZ -> mm/hr capped at realistic extreme tropical rainfall (0 - 120 mm/hr)
            z_lin = np.power(10.0, np.clip(dbz, 0.0, 75.0) / 10.0)
            rain_mmhr = np.power(z_lin / 200.0, 1.0 / 1.6)
            rain_mmhr = np.where(dbz < 15.0, 0.0, np.clip(rain_mmhr, 0.0, 120.0))

            # Inject a non-severe warm low-cloud / passive moisture patch in the NW corner
            # (moderate light drizzle ~6 mm/hr, warm IR top ~268 K) to test cloud filtering
            decoy = 6.5 * np.exp(-0.5 * (((X - (28 + t * 2)) / 12.0) ** 2 + ((Y - 28) / 10.0) ** 2))
            rain_mmhr = np.maximum(rain_mmhr, decoy.astype(np.float32))

            # Synthesize IR brightness temperature (K): clear ocean ~295 K, deep convective tops ~200 K
            ir_k = 295.0 - 1.45 * np.clip(dbz, 0.0, 65.0)
            # Keep decoy patch warm (>260 K)
            decoy_mask = decoy > 3.0
            ir_k = np.where(decoy_mask & (dbz < 20.0), 268.0, ir_k)
            ir_k = np.clip(ir_k, 190.0, 305.0).astype(np.float32)

            precip_stack[t] = rain_mmhr.astype(np.float32)
            ir_stack[t] = ir_k

        lats = np.linspace(sim.lat_max, sim.lat_min, 160, dtype=np.float32)
        lons = np.linspace(sim.lon_min, sim.lon_max, 160, dtype=np.float32)
        times = np.arange(num_frames, dtype=np.float32) * 3.0  # hours since start

        with netcdf_file(output_path, "w") as nc:
            nc.title = "ClimaQuest AI Bay of Bengal Multi-Sensor Sample (Precip + IR)"
            nc.institution = "ClimaQuest AI"
            nc.source = "Calibrated Cyclone Michaung Rain-Rate & TIR-1 Brightness Temp"

            nc.createDimension("time", num_frames)
            nc.createDimension("lat", 160)
            nc.createDimension("lon", 160)

            v_time = nc.createVariable("time", "f", ("time",))
            v_time.units = "hours since 2023-12-03T18:00:00Z"
            v_time[:] = times

            v_lat = nc.createVariable("lat", "f", ("lat",))
            v_lat.units = "degrees_north"
            v_lat[:] = lats

            v_lon = nc.createVariable("lon", "f", ("lon",))
            v_lon.units = "degrees_east"
            v_lon[:] = lons

            v_precip = nc.createVariable("precipitation_rate", "f", ("time", "lat", "lon"))
            v_precip.units = "mm/hr"
            v_precip.long_name = "Surface Precipitation Rate"
            v_precip[:] = precip_stack

            v_ir = nc.createVariable("ir_brightness_temp", "f", ("time", "lat", "lon"))
            v_ir.units = "K"
            v_ir.long_name = "Infrared Brightness Temperature (TIR-1)"
            v_ir[:] = ir_stack

        return output_path


class PublicWeatherDataFetcher:
    """
    Helper to fetch live gridded precipitation / forecast slices from public APIs
    (e.g., Open-Meteo gridded points) when internet connectivity is available.
    """

    @staticmethod
    def build_open_meteo_grid_url(
        lat: float, lon: float, hourly_var: str = "precipitation"
    ) -> str:
        return (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat:.3f}&longitude={lon:.3f}&hourly={hourly_var}&forecast_days=1"
        )

    @staticmethod
    def fetch_point_forecast(lat: float, lon: float, timeout_sec: float = 10.0) -> Dict[str, Any]:
        """Fetches hourly precipitation & cloud cover JSON from Open-Meteo."""
        url = PublicWeatherDataFetcher.build_open_meteo_grid_url(
            lat, lon, hourly_var="precipitation,cloud_cover,wind_speed_10m"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "ClimaQuest-AI/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
