"""StructTypes for ``uq.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from rsk.schemas import RSK_METADATA_FIELDS

CONVERGENCE_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("point_usd", DoubleType(), nullable=False),
        StructField("ci_low_usd", DoubleType(), nullable=False),
        StructField("ci_high_usd", DoubleType(), nullable=False),
        StructField("std_error_usd", DoubleType(), nullable=True),
    ]
    + RSK_METADATA_FIELDS
)

# Tornado one-at-a-time sensitivity.
SENSITIVITY_SCHEMA = StructType(
    [
        StructField("parameter", StringType(), nullable=False),
        StructField("low_metric_usd", DoubleType(), nullable=False),
        StructField("high_metric_usd", DoubleType(), nullable=False),
        StructField("swing_usd", DoubleType(), nullable=False),
        StructField("swing_pct", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

# Variance-based (Sobol) global sensitivity.
SOBOL_SCHEMA = StructType(
    [
        StructField("parameter", StringType(), nullable=False),
        StructField("first_order", DoubleType(), nullable=False),
        StructField("total_order", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "convergence": CONVERGENCE_SCHEMA,
    "sensitivity": SENSITIVITY_SCHEMA,
    "sobol": SOBOL_SCHEMA,
}
