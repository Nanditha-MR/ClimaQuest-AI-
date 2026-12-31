"""Shared HTTP client with retries, timeouts, DB caching, and provider health tracking."""

from datetime import timedelta
import hashlib
import json
import logging
import time
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import ProviderUnavailableError
from app.models.provider import ProviderStatus
from app.models.weather import ApiCache
from app.utils.time_utils import ensure_utc, utc_now

logger = logging.getLogger("climaquest.providers")


class BaseWeatherProvider:
    """Base HTTP client providing retries, caching, and provider status updates."""

    provider_key: str = "base"

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._external_client = http_client

    def _build_cache_key(self, url: str, params: dict[str, Any] | None) -> str:
        raw = json.dumps({"url": url, "params": params or {}}, sort_keys=True, default=str)
        return f"{self.provider_key}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"

    def _record_status(
        self,
        db: Session | None,
        ok: bool,
        error_msg: str | None = None,
    ) -> None:
        if db is None:
            return
        record = (
            db.query(ProviderStatus)
            .filter(ProviderStatus.provider_key == self.provider_key)
            .first()
        )
        if record is None:
            return
        now = utc_now()
        record.last_checked_at_utc = now
        if ok:
            record.status = "online"
            record.last_success_at_utc = now
            record.last_error = None
        else:
            record.status = "degraded"
            record.last_error = error_msg
        db.commit()

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        db: Session | None = None,
        use_cache: bool = True,
        cache_ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Perform HTTP GET with DB caching, retries, and structured error handling."""
        cache_key = self._build_cache_key(url, params)
        now = utc_now()
        stale_cache = None

        if use_cache and db is not None:
            cached = db.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
            if cached is not None:
                expires = ensure_utc(cached.expires_at_utc)
                if expires > now:
                    return cached.payload_json
                stale_cache = cached.payload_json

        attempts = settings.HTTP_MAX_RETRIES + 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                if self._external_client is not None:
                    response = self._external_client.get(
                        url,
                        params=params,
                        headers=headers,
                        timeout=settings.HTTP_TIMEOUT_SECONDS,
                    )
                else:
                    with httpx.Client(timeout=settings.HTTP_TIMEOUT_SECONDS) as client:
                        response = client.get(url, params=params, headers=headers)

                if response.status_code in {429, 500, 502, 503, 504} and attempt < attempts - 1:
                    time.sleep(0.4 * (attempt + 1))
                    continue

                response.raise_for_status()
                payload = response.json()
                self._record_status(db, ok=True)

                if use_cache and db is not None:
                    ttl = cache_ttl_seconds or settings.CACHE_TTL_SECONDS
                    db.merge(
                        ApiCache(
                            cache_key=cache_key,
                            payload_json=payload,
                            created_at_utc=now,
                            expires_at_utc=now + timedelta(seconds=ttl),
                        )
                    )
                    db.commit()

                return payload

            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                logger.warning(
                    "Provider '%s' request attempt %d/%d failed: %s",
                    self.provider_key,
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt < attempts - 1:
                    time.sleep(0.4 * (attempt + 1))

        error_text = str(last_exc) if last_exc else "Unknown network error"
        self._record_status(db, ok=False, error_msg=error_text)

        if stale_cache is not None:
            logger.warning(
                "Provider '%s' unavailable; serving stale cached response.",
                self.provider_key,
            )
            return stale_cache

        raise ProviderUnavailableError(self.provider_key, error_text)