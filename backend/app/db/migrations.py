"""Non-destructive schema migration helpers supporting SQLite and PostgreSQL."""

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

logger = logging.getLogger("climaquest.migrations")


def run_non_destructive_migrations(engine: Engine) -> list[str]:
    """
    Ensure required indexes and optional additive columns exist without ever
    dropping, recreating, or modifying existing rows.
    """
    applied: list[str] = []
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    with engine.begin() as conn:
        if "storm_dna_profiles" in tables:
            existing_idx = {idx["name"] for idx in inspector.get_indexes("storm_dna_profiles")}
            if "ix_storm_dna_anomaly_event_id" not in existing_idx:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_storm_dna_anomaly_event_id "
                        "ON storm_dna_profiles (anomaly_event_id)"
                    )
                )
                applied.append("created index ix_storm_dna_anomaly_event_id")

        if "anomaly_events" in tables:
            existing_idx = {idx["name"] for idx in inspector.get_indexes("anomaly_events")}
            if "ix_anomaly_loc_type_time" not in existing_idx:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_anomaly_loc_type_time "
                        "ON anomaly_events (location_id, anomaly_type, start_time_utc)"
                    )
                )
                applied.append("created index ix_anomaly_loc_type_time")

        if "hazard_assessments" in tables:
            existing_idx = {idx["name"] for idx in inspector.get_indexes("hazard_assessments")}
            if "ix_hazard_loc_cat_time" not in existing_idx:
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_hazard_loc_cat_time "
                        "ON hazard_assessments (location_id, category, assessed_at_utc)"
                    )
                )
                applied.append("created index ix_hazard_loc_cat_time")

    if applied:
        logger.info("Applied non-destructive migrations: %s", ", ".join(applied))
    return applied
