"""Canonical metadata envelope shared by rsk's actuarial output tables."""

from __future__ import annotations

import hashlib
import uuid

import pandas as pd
from pyspark.sql.types import (
    StringType,
    StructField,
    TimestampType,
)

_CANONICAL_CRS = "EPSG:4326"

#: The 7-field metadata envelope appended to every rsk actuarial table.
RSK_METADATA_FIELDS: list[StructField] = [
    StructField("canonical_crs", StringType(), nullable=False),
    StructField("source", StringType(), nullable=False),
    StructField("quality_flag", StringType(), nullable=False),
    StructField("model_version", StringType(), nullable=False),
    StructField("config_version", StringType(), nullable=False),
    StructField("run_id", StringType(), nullable=False),
    StructField("processing_timestamp", TimestampType(), nullable=False),
]


def config_version(config) -> str:
    """Stable short hash of a pydantic config (for provenance)."""
    payload = config.model_dump_json() if hasattr(config, "model_dump_json") else str(config)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def stamp_envelope(
    df: pd.DataFrame,
    *,
    source: str,
    model_version: str,
    config,
    run_id: str | None = None,
) -> pd.DataFrame:
    """Attach the canonical envelope columns to an rsk output frame."""
    out = df.copy()
    out["canonical_crs"] = _CANONICAL_CRS
    out["source"] = source
    out["quality_flag"] = "ok"
    out["model_version"] = model_version
    out["config_version"] = config_version(config)
    out["run_id"] = run_id or uuid.uuid4().hex
    out["processing_timestamp"] = pd.Timestamp.now("UTC")
    return out
