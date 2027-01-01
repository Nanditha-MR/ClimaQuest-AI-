"""Shared HTTP client with retries, timeouts, DB caching, and provider health tracking."""

from datetime import datetime, timedelta
import hashlib
import json
import logging
import threading
import time
from typing import Any

import httpx
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import ProviderUnavailableError
from app.models.provider import ProviderStatus
from app.models.weather import ApiCache
from app.utils.time_utils import ensure_utc, utc_now

logger = logging.getLogger("climaquest.providers")

_state_lock = threading.Lock()
_provider_cooldowns: dict[str, datetime] = {}
_inflight_locks: dict[str, threading.Lock] = {}


def clear_provider_cooldowns(provider_key: str | None = None) -> None:
    """Clear active provider rate-limit cooldowns (used by tests and manual resets)."""
    with _state_lock:
        if provider_key is None:
            _provider_cooldowns.clear()
        else:
            _provider_cooldowns.pop(provider_key, None)


def _get_inflight_lock(cache_key: str) -> threading.Lock:
    with _state_lock:
        lock = _inflight_locks.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _inflight_locks[cache_key] = lock
        return lock


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
        if seconds <= 0:
            return None
        return min(120.0, max(0.5, seconds))
    except (TypeError, ValueError):
        return None


def _annotate_stale_cache(payload: dict[str, Any], cached_at: datetime | None, reason: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return payload
    return {
        **payload,
        "_cache_meta": {
            "is_stale": True,
            "cached_at_utc": ensure_utc(cached_at).isoformat() if cached_at else None,
            "fallback_reason": reason,
        },
    }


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
        """Perform HTTP GET with DB caching, deduplication, cooldowns, and stale-cache fallback."""
        cache_key = self._build_cache_key(url, params)
        now = utc_now()
        cached: ApiCache | None = None
        stale_cache: dict[str, Any] | None = None

        if use_cache and db is not None:
            cached = db.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
            if cached is not None:
                expires = ensure_utc(cached.expires_at_utc)
                if expires > now:
                    return cached.payload_json
                stale_cache = cached.payload_json

        inflight_lock = _get_inflight_lock(cache_key)
        with inflight_lock:
            now = utc_now()
            if use_cache and db is not None:
                cached = db.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
                if cached is not None:
                    expires = ensure_utc(cached.expires_at_utc)
                    if expires > now:
                        return cached.payload_json
                    stale_cache = cached.payload_json

            with _state_lock:
                cooldown_until = _provider_cooldowns.get(self.provider_key)

            if cooldown_until is not None and cooldown_until > now:
                cooldown_msg = (
                    f"Provider '{self.provider_key}' is in rate-limit cooldown until {cooldown_until.isoformat()}."
                )
                self._record_status(db, ok=False, error_msg=cooldown_msg)
                if stale_cache is not None:
                    logger.warning("Provider '%s' in cooldown; serving stale cached response.", self.provider_key)
                    return _annotate_stale_cache(
                        stale_cache,
                        cached.created_at_utc if cached is not None else None,
                        cooldown_msg,
                    )
                raise ProviderUnavailableError(self.provider_key, cooldown_msg)

            attempts = settings.HTTP_MAX_RETRIES + 1
            last_exc: Exception | None = None
            rate_limit_cooldown_seconds: float | None = None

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

                    if response.status_code in {429, 500, 502, 503, 504}:
                        retry_after = (
                            _parse_retry_after(response.headers.get("Retry-After"))
                            if response.status_code == 429
                            else None
                        )
                        if response.status_code == 429:
                            rate_limit_cooldown_seconds = retry_after or 30.0
                        if attempt < attempts - 1:
                            backoff = min(6.0, 0.6 * (2**attempt))
                            if retry_after is not None and retry_after <= 6.0:
                                backoff = max(backoff, retry_after)
                            time.sleep(backoff)
                            continue

                    response.raise_for_status()
                    payload = response.json()

                    with _state_lock:
                        _provider_cooldowns.pop(self.provider_key, None)

                    self._record_status(db, ok=True)

                    if use_cache and db is not None:
                        ttl = cache_ttl_seconds or settings.CACHE_TTL_SECONDS
                        try:
                            existing_cache = (
                                db.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
                            )
                            if existing_cache is None:
                                db.add(
                                    ApiCache(
                                        cache_key=cache_key,
                                        payload_json=payload,
                                        created_at_utc=now,
                                        expires_at_utc=now + timedelta(seconds=ttl),
                                    )
                                )
                            else:
                                existing_cache.payload_json = payload
                                existing_cache.created_at_utc = now
                                existing_cache.expires_at_utc = now + timedelta(seconds=ttl)
                            db.commit()
                        except IntegrityError:
                            db.rollback()
                            logger.warning("Cache upsert conflict for key '%s'; continuing without failing request.", cache_key)

                    return payload

                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                        retry_after = _parse_retry_after(exc.response.headers.get("Retry-After"))
                        rate_limit_cooldown_seconds = retry_after or 30.0
                    logger.warning(
                        "Provider '%s' request attempt %d/%d failed: %s",
                        self.provider_key,
                        attempt + 1,
                        attempts,
                        exc,
                    )
                    if attempt < attempts - 1:
                        time.sleep(min(6.0, 0.6 * (2**attempt)))

            if rate_limit_cooldown_seconds is not None:
                with _state_lock:
                    _provider_cooldowns[self.provider_key] = utc_now() + timedelta(
                        seconds=rate_limit_cooldown_seconds
                    )

            error_text = str(last_exc) if last_exc else "Unknown network error"
            self._record_status(db, ok=False, error_msg=error_text)

            if stale_cache is not None:
                logger.warning(
                    "Provider '%s' unavailable (%s); serving stale cached response.",
                    self.provider_key,
                    error_text,
                )
                return _annotate_stale_cache(
                    stale_cache,
                    cached.created_at_utc if cached is not None else None,
                    error_text,
                )

            raise ProviderUnavailableError(self.provider_key, error_text)