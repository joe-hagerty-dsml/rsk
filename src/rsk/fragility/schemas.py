"""StructType for the ``impact.asset_impact`` table.

One row per ``(asset_id, date, hazard)``: the inherited hazard index and the
fragility-derived impact (outage probability, capacity derate, flow reduction)
plus a confidence carried through from coverage.
"""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

IMPACT_METADATA_FIELDS: list[StructField] = [
    StructField("canonical_crs", StringType(), nullable=False),
    StructField("source", StringType(), nullable=False),
    StructField("quality_flag", StringType(), nullable=False),
    StructField("model_version", StringType(), nullable=False),
    StructField("config_version", StringType(), nullable=False),
    StructField("run_id", StringType(), nullable=False),
    StructField("processing_timestamp", TimestampType(), nullable=False),
]

ASSET_IMPACT_SCHEMA = StructType(
    [
        StructField("asset_id", StringType(), nullable=False),
        StructField("date", DateType(), nullable=False),
        StructField("hazard", StringType(), nullable=False),
        StructField("asset_hazard_index", DoubleType(), nullable=True),
        StructField("outage_probability", DoubleType(), nullable=False),
        StructField("derate_fraction", DoubleType(), nullable=False),
        StructField("flow_reduction", DoubleType(), nullable=False),
        StructField("coverage", DoubleType(), nullable=True),
        StructField("impact_confidence", DoubleType(), nullable=True),
    ]
    + IMPACT_METADATA_FIELDS
)

TABLE_SCHEMAS: dict[str, StructType] = {
    "asset_impact": ASSET_IMPACT_SCHEMA,
}
