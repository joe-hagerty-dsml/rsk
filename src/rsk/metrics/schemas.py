"""StructTypes for ``metrics.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from rsk.schemas import RSK_METADATA_FIELDS

EP_CURVE_SCHEMA = StructType(
    [
        StructField("loss_usd", DoubleType(), nullable=False),
        StructField("exceedance_prob", DoubleType(), nullable=False),
        StructField("return_period", DoubleType(), nullable=True),
    ]
    + RSK_METADATA_FIELDS
)

SUMMARY_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("value_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "ep_curve": EP_CURVE_SCHEMA,
    "summary": SUMMARY_SCHEMA,
}
