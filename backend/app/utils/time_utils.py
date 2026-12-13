"""UTC timestamp parsing and timezone normalization utilities."""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from app.core.exceptions import ValidationError


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime, source_tz: str = "UTC") -> datetime:
    """Convert a naive or aware datetime into timezone-aware UTC."""
    if dt.tzinfo is None:
        try:
            tz = ZoneInfo(source_tz)
        except Exception:
            tz = timezone.utc
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(timezone.utc)


def parse_iso_utc(value: str, source_tz: str = "UTC") -> datetime:
    """Parse an ISO-8601 date/datetime string into timezone-aware UTC."""
    try:
        cleaned = value.strip().replace("Z", "+00:00")
        if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
            parsed = datetime.fromisoformat(f"{cleaned}T00:00:00")
        else:
            parsed = datetime.fromisoformat(cleaned)
        return ensure_utc(parsed, source_tz=source_tz)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid ISO timestamp '{value}'. Expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ.",
            details={"timestamp": value},
        ) from exc


def validate_date_range(start_date: date, end_date: date, max_days: int = 366) -> None:
    """Validate chronological order and reasonable query window size."""
    if start_date > end_date:
        raise ValidationError(
            "start_date must be earlier than or equal to end_date.",
            details={"start_date": str(start_date), "end_date": str(end_date)},
        )
    if (end_date - start_date).days > max_days:
        raise ValidationError(
            f"Date range exceeds maximum allowed window of {max_days} days.",
            details={"days": (end_date - start_date).days, "max_days": max_days},
        )
