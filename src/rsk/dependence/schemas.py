"""StructTypes for ``dependence.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from rsk.schemas import RSK_METADATA_FIELDS

CORRELATED_LOSS_SCHEMA = StructType(
    [
        StructField("sim_id", LongType(), nullable=False),
        StructField("annual_loss_usd", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

# Independent vs. correlated tail comparison (one row per metric).
TAIL_COMPARISON_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("independent_usd", DoubleType(), nullable=False),
        StructField("correlated_usd", DoubleType(), nullable=False),
        StructField("uplift_ratio", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "correlated_portfolio_loss": CORRELATED_LOSS_SCHEMA,
    "tail_comparison": TAIL_COMPARISON_SCHEMA,
}
