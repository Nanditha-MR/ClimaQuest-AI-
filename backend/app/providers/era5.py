"""Copernicus ERA5 CDS reanalysis readiness and request-specification adapter."""

from datetime import date
from typing import Any

from app.core.config import settings


class ERA5Provider:
    """Adapter for Copernicus Climate Data Store (CDS) ERA5 reanalysis."""

    provider_key = "era5-cds"

    def get_status(self) -> dict[str, Any]:
        """Report whether Copernicus CDS credentials are configured."""
        configured = bool(settings.CDSAPI_URL and settings.CDSAPI_KEY)
        return {
            "provider": self.provider_key,
            "available": configured,
            "required_env_vars": ["CDSAPI_URL", "CDSAPI_KEY"],
            "note": (
                "Copernicus CDS credentials configured. Note: ERA5 global reanalysis is also "
                "accessible via Open-Meteo Historical Archive API without CDS credentials."
                if configured
                else "Direct Copernicus CDS NetCDF/GRIB retrieval requires CDSAPI_URL and CDSAPI_KEY in .env. "
                "Open-Meteo Historical Archive provides ERA5-backed series without credentials."
            ),
        }

    def build_cds_request_spec(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
    ) -> dict[str, Any]:
        """Build a valid CDS API request specification for a bounding box around the point."""
        return {
            "available": bool(settings.CDSAPI_URL and settings.CDSAPI_KEY),
            "dataset": "reanalysis-era5-single-levels",
            "request_payload": {
                "product_type": ["reanalysis"],
                "variable": [
                    "2m_temperature",
                    "total_precipitation",
                    "10m_u_component_of_wind",
                    "10m_v_component_of_wind",
                    "mean_sea_level_pressure",
                ],
                "date": f"{start_date.isoformat()}/{end_date.isoformat()}",
                "area": [
                    round(latitude + 0.25, 2),
                    round(longitude - 0.25, 2),
                    round(latitude - 0.25, 2),
                    round(longitude + 0.25, 2),
                ],
                "data_format": "netcdf",
            },
            "status": self.get_status(),
        }
