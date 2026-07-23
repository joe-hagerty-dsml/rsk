"""StructType for the ``capital.summary`` table."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from rsk.schemas import RSK_METADATA_FIELDS

SUMMARY_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("value_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {"summary": SUMMARY_SCHEMA}
