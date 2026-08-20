"""StructTypes for ``calibration.*`` tables."""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    StringType,
    StructField,
    StructType,
)

from rsk.schemas import RSK_METADATA_FIELDS

PARAMETERS_SCHEMA = StructType(
    [
        StructField("parameter", StringType(), nullable=False),
        StructField("prior_value", DoubleType(), nullable=True),
        StructField("fitted_value", DoubleType(), nullable=False),
        StructField("method", StringType(), nullable=False),
        StructField("n_events", DoubleType(), nullable=True),
    ]
    + RSK_METADATA_FIELDS
)

FIT_REPORT_SCHEMA = StructType(
    [
        StructField("metric", StringType(), nullable=False),
        StructField("observed", DoubleType(), nullable=False),
        StructField("modeled", DoubleType(), nullable=False),
        StructField("relative_error", DoubleType(), nullable=False),
    ]
    + RSK_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "parameters": PARAMETERS_SCHEMA,
    "fit_report": FIT_REPORT_SCHEMA,
}
