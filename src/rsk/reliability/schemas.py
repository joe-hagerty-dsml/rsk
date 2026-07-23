"""StructTypes for ``reliability.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from rsk.schemas import RSK_METADATA_FIELDS

DAILY_SCHEMA = StructType(
    [
        StructField("date", DateType(), nullable=False),
        StructField("hazard", StringType(), nullable=True),
        StructField("load_not_served_mw", DoubleType(), nullable=False),
        StructField("unserved_mwh", DoubleType(), nullable=False),
        StructField("cost_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

SUMMARY_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("value", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "daily": DAILY_SCHEMA,
    "summary": SUMMARY_SCHEMA,
}
