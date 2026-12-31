"""Environment-based configuration for ClimaQuest AI backend."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    APP_NAME: str = "ClimaQuest AI Backend"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    DATABASE_URL: str = "sqlite:///./climaquest.db"

    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "https://clima-quest-ai-eb6l.vercel.app",
    ]

    HTTP_TIMEOUT_SECONDS: float = 15.0
    HTTP_MAX_RETRIES: int = 2
    CACHE_TTL_SECONDS: int = 900
    RATE_LIMIT_PER_MINUTE: int = 120
    MAX_REQUEST_SIZE_BYTES: int = 2 * 1024 * 1024
    DATA_RETENTION_DAYS: int = 365

    # Optional provider credentials
    NOAA_CDO_TOKEN: str = ""
    NASA_EARTHDATA_TOKEN: str = ""
    CDSAPI_URL: str = ""
    CDSAPI_KEY: str = ""

    # Configurable analytical alert thresholds
    ALERT_TEMP_HIGH_C: float = 38.0
    ALERT_PRECIP_HEAVY_MM_H: float = 25.0
    ALERT_WIND_SEVERE_KMH: float = 65.0
    ALERT_ANOMALY_SCORE_THRESHOLD: float = 0.75

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
